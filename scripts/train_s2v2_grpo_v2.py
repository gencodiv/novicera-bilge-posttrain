#!/usr/bin/env python3
"""Phase 2 + Phase 3 on top of ALREADY-SAVED Stage 1 (no 3-hour S1 retrain!):
  Load base bf16 + Stage 1 (adapter + lm_head_eos_row.pt) -> Merge into bf16
  Stage 2 v2 (4,750 rows x 1.0 ep, 34 families + 42% math replay, r=32) -> SAVE + tar -> EVAL -> Merge
  Stage 3 GRPO v2 (G=8, max_new=320, lr=8e-6, beta=0.04, strong EOS penalty) -> SAVE + tar -> EVAL

Also supports ROCm-safe --optim (adamw_torch / adamw_torch_fused) with zero bitsandbytes dependency!
"""
import argparse, gc, hashlib, json, math, random, re, shutil, sys, tarfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_s1s2 import run_full_eval, score_gsm, score_vg


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def encode_ids(tok, msgs) -> list[int]:
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        return list(out["input_ids"])
    return list(out)


def pack_dir(src_dir: Path, arc_name: str, tar_path: Path):
    tmp = tar_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(src_dir, arcname=arc_name)
    tmp.replace(tar_path)
    print(f"[pack] {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB) sha256={sha256_file(tar_path)}", flush=True)


def pack_receipts(out_root: Path, tar_path: Path):
    tmp = tar_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in [
            "eval", "reload_manifest_v2.json",
            "stage2_v2/train_receipt.json", "stage2_v2/adapter_config.json", "stage2_v2/generation_config.json", "stage2_v2/lm_head_eos_row.pt",
            "stage3_grpo_v2/grpo_receipt.json", "stage3_grpo_v2/adapter_config.json", "stage3_grpo_v2/generation_config.json", "stage3_grpo_v2/lm_head_eos_row.pt",
        ]:
            p = out_root / rel
            if p.exists():
                tf.add(p, arcname=rel)
    tmp.replace(tar_path)
    print(f"[pack] {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB) sha256={sha256_file(tar_path)}", flush=True)


def resolve_optim(requested: str, total_vram_gb: float, torch_mod) -> str:
    if requested != "auto":
        return requested
    is_rocm = getattr(torch_mod.version, "hip", None) is not None
    if is_rocm or total_vram_gb >= 60.0:
        return "adamw_torch_fused"
    try:
        import bitsandbytes  # noqa: F401
        return "adamw_bnb_8bit"
    except Exception:
        return "adamw_torch_fused"


def extract_answer_and_think_reward(text: str, require_think: bool) -> tuple[str, float, bool]:
    """Separate <think>...</think> reasoning from final answer so numeric/VG scoring never
    credits intermediate scratchpad values. Returns (answer_text, think_bonus_or_penalty, think_ok)."""
    if not require_think:
        return text, 0.0, True
    opens = len(re.findall(r"<think>", text))
    closes = len(re.findall(r"</think>", text))
    m = re.match(r"^\s*<think>([\s\S]*?)</think>\s*([\s\S]+)$", text)
    if opens == 1 and closes == 1 and m:
        thought = m.group(1).strip()
        final_ans = m.group(2).strip()
        if len(thought) >= 16 and len(final_ans) >= 2:
            return final_ans, 0.10, True
    # Malformed or unclosed <think>: penalize and avoid scoring inside unclosed scratchpad
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), -0.25, False
    return "", -0.25, False


def completion_logprob_sum(model, seq_ids, comp_start: int):
    import torch.nn.functional as F
    out = model(input_ids=seq_ids.unsqueeze(0)).logits[0]
    sl = out[comp_start - 1 : -1, :].float()
    sy = seq_ids[comp_start:]
    return -F.cross_entropy(sl, sy, reduction="none")


def run_stage2_v2(model, tok, train_rows, val_rows, out_dir: Path, epochs: float, lr: float, r: int, alpha: int,
                  eos_weight: float, batch: int, grad_accum: int, max_length: int, seed: int,
                  train_sha: str, val_sha: str, optim_name: str, max_steps: int = -1):
    import torch, torch.nn.functional as F
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    eos_id = tok.eos_token_id
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_full_lm_head = total_vram_gb >= 35.0

    def to_msgs(row):
        return {"messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]]}

    tr_ex, tr_over = [], 0
    for row in train_rows:
        ex = to_msgs(row)
        if len(encode_ids(tok, ex["messages"])) <= max_length:
            tr_ex.append(ex)
        else:
            tr_over += 1
    va_ex = [to_msgs(row) for row in val_rows if len(encode_ids(tok, to_msgs(row)["messages"])) <= max_length]
    print(f"[stage2_v2] DATA train={len(tr_ex)} (drop={tr_over}), val={len(va_ex)}, optim={optim_name}", flush=True)

    peft_kwargs = dict(
        r=r, lora_alpha=alpha, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM", bias="none",
    )
    if use_full_lm_head:
        peft_kwargs["modules_to_save"] = ["lm_head"]
    peft_cfg = LoraConfig(**peft_kwargs)

    total_steps = max(1, math.ceil(len(tr_ex) / (batch * grad_accum)) * math.ceil(epochs))
    warmup_steps = max(2, int(0.05 * total_steps))
    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        assistant_only_loss=True,
        max_length=max_length,
        seed=seed,
        dataloader_num_workers=2,
        logging_steps=15,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        optim=optim_name,
    )

    class MaskedEOSTrainer(SFTTrainer):
        def compute_loss(self, m, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            outputs = m(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"))
            logits = outputs.logits
            shift_labels = labels[:, 1:]
            b_idx, t_idx = (shift_labels != -100).nonzero(as_tuple=True)
            if b_idx.numel() == 0:
                loss = logits.sum() * 0.0
                return (loss, outputs) if return_outputs else loss
            sel_logits = logits[b_idx, t_idx, :].float()
            sel_labels = shift_labels[b_idx, t_idx]
            per_tok = F.cross_entropy(sel_logits, sel_labels, reduction="none")
            if m.training and eos_weight != 1.0:
                w = torch.where(sel_labels == eos_id, torch.full_like(per_tok, eos_weight), torch.ones_like(per_tok))
                loss = (per_tok * w).sum() / w.sum().clamp_min(1.0)
            else:
                loss = per_tok.mean()
            if m.training and getattr(self, "model_accepts_loss_kwargs", False) and self.args.gradient_accumulation_steps > 1:
                loss = loss / self.args.gradient_accumulation_steps
            return (loss, outputs) if return_outputs else loss

        def create_optimizer(self):
            if self.optimizer is not None:
                return super().create_optimizer()
            opt = super().create_optimizer()
            lm_ids = {id(p) for n, p in self.model.named_parameters() if p.requires_grad and "lm_head" in n}
            if lm_ids:
                moved = []
                for g in opt.param_groups:
                    keep = []
                    for p in g["params"]:
                        if id(p) in lm_ids: moved.append(p)
                        else: keep.append(p)
                    g["params"] = keep
                opt.param_groups = [g for g in opt.param_groups if g["params"]]
                eff_lm_lr = 2e-5 if use_full_lm_head else 1e-3
                opt.add_param_group({"params": moved, "lr": eff_lm_lr, "weight_decay": 0.0})
                print(f"[stage2_v2] OPTIM_GROUP lm_head/eos params={len(moved)} lr={eff_lm_lr}", flush=True)
            return opt

    trainer = MaskedEOSTrainer(
        model=model, args=sft_cfg,
        train_dataset=Dataset.from_list(tr_ex),
        eval_dataset=Dataset.from_list(va_ex),
        peft_config=peft_cfg, processing_class=tok,
    )

    eos_delta_param, eos_hook_handle = None, None
    lm_head_mod = trainer.model.get_output_embeddings()
    if not use_full_lm_head and lm_head_mod is not None and not hasattr(lm_head_mod, "modules_to_save"):
        w = lm_head_mod.weight
        w.requires_grad_(False)
        eos_delta_param = torch.nn.Parameter(torch.zeros(w.shape[1], device=w.device, dtype=torch.float32))
        lm_head_mod.register_parameter("bilge_eos_delta", eos_delta_param)
        def _eos_hook(mod, inputs, output):
            dl = torch.matmul(inputs[0].float(), mod.bilge_eos_delta)
            out = output.clone()
            out[..., eos_id] = (out[..., eos_id].float() + dl).to(out.dtype)
            return out
        eos_hook_handle = lm_head_mod.register_forward_hook(_eos_hook)

    torch.cuda.reset_peak_memory_stats()
    tr_res = trainer.train()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    delta_norm = None
    if eos_hook_handle is not None: eos_hook_handle.remove()
    if eos_delta_param is not None:
        with torch.no_grad():
            new_row = (lm_head_mod.weight[eos_id].float() + eos_delta_param.detach().float()).to(lm_head_mod.weight.dtype)
            lm_head_mod.weight[eos_id].copy_(new_row)
            delta_norm = float(eos_delta_param.detach().float().norm().item())
        delattr(lm_head_mod, "bilge_eos_delta")
        torch.save({"eos_id": eos_id, "weight": new_row.detach().cpu(), "delta_norm": delta_norm}, str(out_dir / "lm_head_eos_row.pt"))
        print(f"[stage2_v2] BAKED fp32 EOS delta norm={delta_norm:.4f}", flush=True)

    trainer.model.generation_config.repetition_penalty = 1.0
    trainer.model.generation_config.eos_token_id = eos_id
    trainer.model.generation_config.pad_token_id = tok.pad_token_id
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    trainer.model.generation_config.save_pretrained(str(out_dir))

    receipt = {
        "stage": "stage2_v2_34fam_replay",
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(peak_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "eos_delta_norm": round(delta_norm, 4) if delta_norm is not None else None,
        "train_rows": len(tr_ex), "val_rows": len(va_ex),
        "train_sha256": train_sha, "val_sha256": val_sha,
        "epochs": epochs, "lr": lr, "r": r, "alpha": alpha, "optim": optim_name,
        "global_step": tr_res.global_step,
        "train_loss": round(float(tr_res.training_loss), 4),
        "log_history": trainer.state.log_history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[stage2_v2] DONE peak={peak_gb:.2f}GB loss={receipt['train_loss']} steps={receipt['global_step']} elapsed={receipt['elapsed_sec']}s", flush=True)

    m = trainer.model
    trainer.optimizer = None; trainer.lr_scheduler = None
    del trainer; gc.collect(); torch.cuda.empty_cache()
    m = m.merge_and_unload()
    m.generation_config.repetition_penalty = 1.0
    m.generation_config.eos_token_id = eos_id
    m.generation_config.pad_token_id = tok.pad_token_id
    gc.collect(); torch.cuda.empty_cache()
    return m


def run_grpo_v2(base_model, tok, prompts_path: Path, out_dir: Path, s2_eos_pt: Path | None,
                target_updates: int, max_prompts: int, group_size: int, max_new_tokens: int,
                lr: float, beta: float, max_wall_sec: int, optim_name: str, seed: int = 20261225,
                r: int = 32, alpha: int = 64, temperature: float = 0.8, require_think: bool = False):
    import torch
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    eos_id = tok.eos_token_id
    tok.padding_side = "left"

    base_model.cuda()
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM", bias="none",
    )
    model = get_peft_model(base_model, peft_cfg)
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.eos_token_id = eos_id
    model.generation_config.pad_token_id = tok.pad_token_id

    trainable = [p for p in model.parameters() if p.requires_grad]
    if "bnb" in optim_name:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(trainable, lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    pool = load_jsonl(prompts_path)
    prompts_sha = sha256_file(prompts_path)
    rng.shuffle(pool)
    print(f"[grpo_v2] G={group_size} r={r} target_upd={target_updates} max_prompts={max_prompts} max_new={max_new_tokens} temp={temperature} lr={lr} beta={beta} optim={optim_name} require_think={require_think}", flush=True)

    history, updates, seen, skipped = [], 0, 0, 0
    sum_r = sum_kl = sum_eos = sum_vg_num = sum_gsm_ok = sum_think_ok = sum_loop = 0.0
    cnt_vg_num = cnt_gsm = 0
    torch.cuda.reset_peak_memory_stats()

    def _save():
        model.config.use_cache = True
        model.generation_config.repetition_penalty = 1.0
        model.generation_config.eos_token_id = eos_id
        model.generation_config.pad_token_id = tok.pad_token_id
        model.save_pretrained(str(out_dir))
        tok.save_pretrained(str(out_dir))
        model.generation_config.save_pretrained(str(out_dir))
        if s2_eos_pt is not None and s2_eos_pt.exists():
            shutil.copy2(str(s2_eos_pt), str(out_dir / "lm_head_eos_row.pt"))

    stop_reason = "completed"
    for item in pool:
        if updates >= target_updates:
            stop_reason = "target_updates_reached"; break
        if seen >= max_prompts:
            stop_reason = "max_prompts_reached"; break
        if (time.time() - t0) >= max_wall_sec:
            stop_reason = "max_wall_sec_reached"; break
        seen += 1
        p_txt = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt", add_special_tokens=False).to("cuda")
        p_len = p_ids["input_ids"].shape[1]

        model.eval(); model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(
                **p_ids, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_p=0.95, repetition_penalty=1.0,
                num_return_sequences=group_size, eos_token_id=eos_id, pad_token_id=tok.pad_token_id,
            )

        seqs, rewards = [], []
        for i in range(group_size):
            g = gen[i, p_len:]
            hits = (g == eos_id).nonzero(as_tuple=True)[0]
            stopped = len(hits) > 0
            eff_len = max(1, int(hits[0].item()) + 1 if stopped else int(g.numel()))
            text = tok.decode(g[:eff_len], skip_special_tokens=True).strip()
            is_loop = len(text) >= 80 and bool(re.search(r"(.{8,48})\1{2,}", text))
            ans_text, think_delta, think_ok = extract_answer_and_think_reward(text, require_think)
            if item["kind"] == "vg":
                sc = score_vg(item, ans_text, stopped)
                # Stronger non-EOS & repetition-loop penalties kill long-context runaways
                r_val = sc["reward"] + think_delta - (0.5 if not stopped else 0.0) - (0.5 if is_loop else 0.0)
                if item["state"] not in ("missing", "conflict"):
                    sum_vg_num += sc["r_num"]; cnt_vg_num += 1
            else:
                ok = 1.0 if (ans_text and score_gsm(ans_text, item["gold_answer"])) else 0.0
                r_val = 0.85 * ok + 0.15 * float(stopped) + think_delta - (0.5 if not stopped else 0.0) - (0.5 if is_loop else 0.0)
                sum_gsm_ok += ok; cnt_gsm += 1
            sum_r += r_val; sum_eos += float(stopped); sum_think_ok += float(think_ok); sum_loop += float(is_loop)
            rewards.append(r_val)
            seqs.append(gen[i, : p_len + eff_len].detach())

        r_t = torch.tensor(rewards, dtype=torch.float32)
        std_r = float(r_t.std(unbiased=False).item())
        if std_r < 1e-4:
            skipped += 1
            continue
        adv = (r_t - r_t.mean()) / (std_r + 1e-6)

        model.config.use_cache = False
        ref_lps = []
        with model.disable_adapter(), torch.no_grad():
            for seq in seqs:
                ref_lps.append(completion_logprob_sum(model, seq, p_len).detach())

        model.train(); opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for seq, ref_lp, a_i in zip(seqs, ref_lps, adv):
            pol_lp = completion_logprob_sum(model, seq, p_len)
            diff = (ref_lp - pol_lp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(diff) - diff - 1.0
            loss = (-(float(a_i.item()) * pol_lp).mean() + beta * kl_tok.mean()) / group_size
            loss.backward()
            step_kl += float(kl_tok.mean().item()) / group_size
        del ref_lps
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        updates += 1; sum_kl += step_kl

        if updates % 10 == 0 or updates == 1:
            rec = {
                "upd": updates, "seen": seen, "kl": round(step_kl, 4), "gnorm": round(gnorm, 3),
                "avg_r": round(sum_r / (seen * group_size), 4),
                "eos": round(sum_eos / (seen * group_size), 4),
                "think_ok": round(sum_think_ok / (seen * group_size), 4),
                "loop": round(sum_loop / (seen * group_size), 4),
                "vg_num": round(sum_vg_num / max(cnt_vg_num, 1), 4),
                "gsm_ok": round(sum_gsm_ok / max(cnt_gsm, 1), 4),
                "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[grpo_v2] {json.dumps(rec)}", flush=True)
        if updates % 50 == 0:
            _save(); print(f"[grpo_v2] saved upd={updates}", flush=True)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    _save()
    receipt = {
        "stage": "stage3_grpo_v2", "stop_reason": stop_reason,
        "peak_vram_gb": round(peak_gb, 2), "prompts_sha256": prompts_sha,
        "updates": updates, "prompts_seen": seen, "skipped_zero_var": skipped,
        "group_size": group_size, "max_new_tokens": max_new_tokens,
        "r": r, "alpha": alpha, "temperature": temperature, "require_think": require_think,
        "lr": lr, "beta": beta, "optim": optim_name,
        "mean_reward_all": round(sum_r / max(seen * group_size, 1), 4),
        "mean_kl_updates": round(sum_kl / max(updates, 1), 4),
        "eos_rate_rollouts": round(sum_eos / max(seen * group_size, 1), 4),
        "think_ok_rollouts": round(sum_think_ok / max(seen * group_size, 1), 4),
        "loop_rate_rollouts": round(sum_loop / max(seen * group_size, 1), 4),
        "vg_numeric_rollouts": round(sum_vg_num / max(cnt_vg_num, 1), 4),
        "gsm_exact_rollouts": round(sum_gsm_ok / max(cnt_gsm, 1), 4),
        "history": history, "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "grpo_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[grpo_v2] DONE stop={stop_reason} peak={peak_gb:.2f}GB upd={updates} seen={seen} mean_r={receipt['mean_reward_all']} kl={receipt['mean_kl_updates']} elapsed={receipt['elapsed_sec']}s", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-adapter", required=True)
    ap.add_argument("--s2-train", required=True)
    ap.add_argument("--s2-val", required=True)
    ap.add_argument("--rlvr-prompts", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--content-dir", default="/content")
    ap.add_argument("--eval-zonay", required=True)
    ap.add_argument("--eval-gsm", required=True)
    ap.add_argument("--eval-textile", required=True)
    ap.add_argument("--eval-vg-id", required=True)
    ap.add_argument("--eval-vg-ood", required=True)
    ap.add_argument("--base", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--revision", default="80a1afcddd45b33cebad7924d3233316d33dde88")
    ap.add_argument("--optim", default="auto", choices=["auto", "adamw_bnb_8bit", "adamw_torch", "adamw_torch_fused"])
    ap.add_argument("--s2-epochs", type=float, default=1.0)
    ap.add_argument("--s2-max-length", type=int, default=1536)
    ap.add_argument("--s2-r", type=int, default=32)
    ap.add_argument("--s2-lr", type=float, default=8e-5)
    ap.add_argument("--grpo-group-size", type=int, default=8)
    ap.add_argument("--grpo-r", type=int, default=32)
    ap.add_argument("--grpo-temperature", type=float, default=0.8)
    ap.add_argument("--grpo-target-updates", type=int, default=200)
    ap.add_argument("--grpo-max-prompts", type=int, default=550)
    ap.add_argument("--grpo-max-new-tokens", type=int, default=320)
    ap.add_argument("--grpo-lr", type=float, default=8e-6)
    ap.add_argument("--grpo-beta", type=float, default=0.04)
    ap.add_argument("--grpo-max-wall-sec", type=int, default=6000)
    ap.add_argument("--require-think", action="store_true", help="Enforce <think>...</think> format bonus & post-</think> answer scoring in GRPO")
    ap.add_argument("--smoke", action="store_true", help="Fast Day-1 ROCm/H100 smoke run (5 SFT steps + 2 GRPO updates, mini eval)")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_root = Path(a.out_root); eval_dir = out_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    content_dir = Path(a.content_dir)

    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision, trust_remote_code=True)
    tok.chat_template = Path(a.template).read_text(encoding="utf-8")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    is_rocm = getattr(torch.version, "hip", None) is not None
    optim_name = resolve_optim(a.optim, vram_gb, torch)
    batch, grad_accum = (4, 8) if vram_gb >= 60.0 else ((2, 16) if vram_gb >= 35.0 else (1, 32))
    print(f"GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB, rocm={is_rocm}) optim={optim_name} batch={batch}x{grad_accum} max_len={a.s2_max_length} smoke={a.smoke}", flush=True)

    # Load base + SAVED Stage 1 + baked lm_head_eos_row.pt -> merge into bf16!
    base_m = AutoModelForCausalLM.from_pretrained(a.base, revision=a.revision, dtype=torch.bfloat16, trust_remote_code=True)
    s1_dir = Path(a.s1_adapter)
    s1_eos = s1_dir / "lm_head_eos_row.pt"
    if s1_eos.exists():
        blob = torch.load(str(s1_eos), map_location="cpu")
        with torch.no_grad():
            base_m.get_output_embeddings().weight[int(blob["eos_id"])].copy_(blob["weight"].to(base_m.get_output_embeddings().weight.dtype))
        print(f"[init] Loaded Stage 1 lm_head_eos_row.pt (eos_id={blob['eos_id']})", flush=True)
    model = PeftModel.from_pretrained(base_m, str(s1_dir)).merge_and_unload()
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    print("[init] Merged saved Stage 1 into bf16 base cleanly!", flush=True)

    # Stage 2 SFT (supports long-context <think> and --smoke)
    s2_max_steps = 5 if a.smoke else -1
    eval_gsm_lim = 5 if a.smoke else 100
    eval_vg_lim = 5 if a.smoke else 60
    model = run_stage2_v2(
        model, tok, load_jsonl(Path(a.s2_train)), load_jsonl(Path(a.s2_val)), out_root / "stage2_v2",
        epochs=a.s2_epochs, lr=a.s2_lr, r=a.s2_r, alpha=a.s2_r * 2, eos_weight=5.0,
        batch=batch, grad_accum=grad_accum, max_length=a.s2_max_length, seed=1223,
        train_sha=sha256_file(Path(a.s2_train)), val_sha=sha256_file(Path(a.s2_val)),
        optim_name=optim_name, max_steps=s2_max_steps,
    )
    pack_dir(out_root / "stage2_v2", "stage2_v2", content_dir / "bilge_s2v2_adapter.tar.gz")
    model.cuda()
    run_full_eval(
        model, tok, eval_dir, "stage2_v2",
        zonay_path=Path(a.eval_zonay), gsm_path=Path(a.eval_gsm),
        textile_path=Path(a.eval_textile), vg_id_path=Path(a.eval_vg_id),
        vg_ood_path=Path(a.eval_vg_ood), gsm_limit=eval_gsm_lim, vg_limit=eval_vg_lim,
    )
    pack_receipts(out_root, content_dir / "bilge_s2v2_grpo_v2_receipts.tar.gz")
    gc.collect(); torch.cuda.empty_cache()

    # Stage 3 GRPO (inline on merged S1 + S2, supports long <think> + anti-loop + --smoke!)
    s2_eos = out_root / "stage2_v2" / "lm_head_eos_row.pt"
    grpo_upd = 2 if a.smoke else a.grpo_target_updates
    grpo_prompts = 6 if a.smoke else a.grpo_max_prompts
    grpo_g = min(4, a.grpo_group_size) if a.smoke else a.grpo_group_size
    model = run_grpo_v2(
        model, tok, Path(a.rlvr_prompts), out_root / "stage3_grpo_v2",
        s2_eos_pt=s2_eos if s2_eos.exists() else None,
        target_updates=grpo_upd, max_prompts=grpo_prompts,
        group_size=grpo_g, max_new_tokens=a.grpo_max_new_tokens,
        lr=a.grpo_lr, beta=a.grpo_beta, max_wall_sec=a.grpo_max_wall_sec,
        optim_name=optim_name, r=a.grpo_r, alpha=a.grpo_r * 2,
        temperature=a.grpo_temperature, require_think=a.require_think,
    )
    pack_dir(out_root / "stage3_grpo_v2", "stage3_grpo_v2", content_dir / "bilge_s3_grpo_v2_adapter.tar.gz")
    run_full_eval(
        model, tok, eval_dir, "stage3_grpo_v2",
        zonay_path=Path(a.eval_zonay), gsm_path=Path(a.eval_gsm),
        textile_path=Path(a.eval_textile), vg_id_path=Path(a.eval_vg_id),
        vg_ood_path=Path(a.eval_vg_ood), gsm_limit=eval_gsm_lim, vg_limit=eval_vg_lim,
    )
    manifest = {
        "base_model": a.base, "base_revision": a.revision,
        "s1_adapter_source": "runs/bilge-full-s1s2-grpo-l4/stage1/",
        "s1_adapter_sha256": sha256_file(s1_dir / "adapter_model.safetensors"),
        "optim": optim_name, "repetition_penalty": 1.0,
        "artifacts": {
            n: {
                "adapter_sha256": sha256_file(out_root / n / "adapter_model.safetensors"),
                "has_lm_head_eos_row": (out_root / n / "lm_head_eos_row.pt").exists(),
            }
            for n in ("stage2_v2", "stage3_grpo_v2")
        },
    }
    (out_root / "reload_manifest_v2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pack_receipts(out_root, content_dir / "bilge_s2v2_grpo_v2_receipts.tar.gz")
    print("S2V2_GRPO_V2_PIPELINE_DONE", flush=True)


if __name__ == "__main__":
    main()
