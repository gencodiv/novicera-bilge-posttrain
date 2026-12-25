#!/usr/bin/env python3
"""Full Bilge-9B-base 3-stage pipeline in ONE session with EVERY stage saved cleanly:
  Stage 1 (14.5K, 1 ep, r=64)  -> SAVE out/stage1/ + tar -> EVAL -> Merge into bf16
  Stage 2 (3.8K x 2 ep, r=32)  -> SAVE out/stage2/ + tar -> EVAL -> Merge into bf16
  Stage 3 (GRPO G=8 inline)    -> SAVE out/stage3_grpo/ + tar -> EVAL

Key guarantees:
  - Both Stage 1 and Stage 2 adapters (plus lm_head_eos_row.pt on L4, or full lm_head on A100)
    are saved BEFORE merge_and_unload(), eliminating the non-standalone Stage 2 gap.
  - Inline Stage 3 GRPO attaches a fresh r=32 LoRA on top of the merged S1+S2 policy and uses
    model.disable_adapter() as the EXACT S1+S2 reference (zero duplicate 9B model!).
  - repetition_penalty=1.0 is enforced at every stage (save, eval, GRPO rollouts).
  - Intermediate tarballs are written to /content/ right after each stage finishes.
"""
import argparse, gc, hashlib, json, math, random, shutil, sys, tarfile, time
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
    sz_mb = tar_path.stat().st_size / 1e6
    print(f"[pack] {tar_path} ({sz_mb:.1f} MB) sha256={sha256_file(tar_path)}", flush=True)


def pack_receipts(out_root: Path, tar_path: Path):
    tmp = tar_path.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in [
            "eval",
            "reload_manifest.json",
            "stage1/train_receipt.json", "stage1/adapter_config.json", "stage1/generation_config.json", "stage1/lm_head_eos_row.pt",
            "stage2/train_receipt.json", "stage2/adapter_config.json", "stage2/generation_config.json", "stage2/lm_head_eos_row.pt",
            "stage3_grpo/grpo_receipt.json", "stage3_grpo/adapter_config.json", "stage3_grpo/generation_config.json", "stage3_grpo/lm_head_eos_row.pt",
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


def run_sft_stage(
    stage_name: str,
    model,
    tok,
    train_rows: list[dict],
    val_rows: list[dict],
    out_dir: Path,
    epochs: float,
    lr: float,
    lm_head_lr: float,
    r: int,
    alpha: int,
    eos_weight: float,
    batch: int,
    grad_accum: int,
    max_length: int,
    seed: int,
    train_sha: str,
    val_sha: str,
    merge_after: bool,
    save_adapter: bool,
    optim_name: str = "auto",
):
    import torch
    import torch.nn.functional as F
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
    va_ex, va_over = [], 0
    for row in val_rows:
        ex = to_msgs(row)
        if len(encode_ids(tok, ex["messages"])) <= max_length:
            va_ex.append(ex)
        else:
            va_over += 1
    print(f"[{stage_name}] DATA kept train={len(tr_ex)} (dropped_over={tr_over}), val={len(va_ex)} (dropped_over={va_over})", flush=True)

    peft_kwargs = dict(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        bias="none",
        use_rslora=False,
    )
    if use_full_lm_head:
        peft_kwargs["modules_to_save"] = ["lm_head"]
        print(f"[{stage_name}] LM_HEAD_MODE: full modules_to_save=['lm_head']", flush=True)
    else:
        print(f"[{stage_name}] LM_HEAD_MODE: fp32 bilge_eos_delta (16 KB, L4-safe)", flush=True)
    peft_cfg = LoraConfig(**peft_kwargs)

    total_steps = max(1, math.ceil(len(tr_ex) / (batch * grad_accum)) * math.ceil(epochs))
    warmup_steps = max(2, int(0.05 * total_steps))
    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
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
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        optim=resolve_optim(optim_name, total_vram_gb, torch),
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
                        if id(p) in lm_ids:
                            moved.append(p)
                        else:
                            keep.append(p)
                    g["params"] = keep
                opt.param_groups = [g for g in opt.param_groups if g["params"]]
                eff_lm_lr = lm_head_lr if use_full_lm_head else 1e-3
                opt.add_param_group({"params": moved, "lr": eff_lm_lr, "weight_decay": 0.0})
                print(f"[{stage_name}] OPTIM_GROUP lm_head/eos params={len(moved)} lr={eff_lm_lr} wd=0.0", flush=True)
            return opt

    trainer = MaskedEOSTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=Dataset.from_list(tr_ex),
        eval_dataset=Dataset.from_list(va_ex),
        peft_config=peft_cfg,
        processing_class=tok,
    )

    eos_delta_param = None
    eos_hook_handle = None
    lm_head_mod = trainer.model.get_output_embeddings()
    if not use_full_lm_head and lm_head_mod is not None and not hasattr(lm_head_mod, "modules_to_save"):
        w = lm_head_mod.weight
        w.requires_grad_(False)
        eos_delta_param = torch.nn.Parameter(torch.zeros(w.shape[1], device=w.device, dtype=torch.float32))
        lm_head_mod.register_parameter("bilge_eos_delta", eos_delta_param)

        def _eos_delta_hook_fp32(mod, inputs, output):
            h = inputs[0].float()
            delta_logit = torch.matmul(h, mod.bilge_eos_delta)
            out = output.clone()
            out[..., eos_id] = (out[..., eos_id].float() + delta_logit).to(out.dtype)
            return out

        eos_hook_handle = lm_head_mod.register_forward_hook(_eos_delta_hook_fp32)
        print(f"[{stage_name}] FP32 EOS delta hook active on lm_head[{eos_id}]", flush=True)

    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"[{stage_name}] TRAINABLE_PARAMS={n_train:,} batch={batch} grad_accum={grad_accum} epochs={epochs}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    tr_res = trainer.train()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    delta_norm = None
    if eos_hook_handle is not None:
        eos_hook_handle.remove()
    if eos_delta_param is not None:
        with torch.no_grad():
            new_row = (lm_head_mod.weight[eos_id].float() + eos_delta_param.detach().float()).to(lm_head_mod.weight.dtype)
            lm_head_mod.weight[eos_id].copy_(new_row)
            delta_norm = float(eos_delta_param.detach().float().norm().item())
        delattr(lm_head_mod, "bilge_eos_delta")
        print(f"[{stage_name}] BAKED fp32 EOS delta (norm={delta_norm:.4f}) directly into lm_head[{eos_id}]", flush=True)
        if save_adapter:
            torch.save({"eos_id": eos_id, "weight": new_row.detach().cpu(), "delta_norm": delta_norm}, str(out_dir / "lm_head_eos_row.pt"))

    if save_adapter:
        trainer.model.generation_config.repetition_penalty = 1.0
        trainer.model.generation_config.eos_token_id = eos_id
        trainer.model.generation_config.pad_token_id = tok.pad_token_id
        assert trainer.model.generation_config.repetition_penalty == 1.0
        trainer.save_model(str(out_dir))
        tok.save_pretrained(str(out_dir))
        trainer.model.generation_config.save_pretrained(str(out_dir))

    receipt = {
        "stage": stage_name,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(peak_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "use_full_lm_head": use_full_lm_head,
        "eos_delta_norm": round(delta_norm, 4) if delta_norm is not None else None,
        "trainable_params": n_train,
        "train_rows": len(tr_ex),
        "dropped_over_cap": tr_over,
        "val_rows": len(va_ex),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "hyperparams": {
            "r": r, "alpha": alpha, "lr": lr, "lm_head_lr": lm_head_lr,
            "eos_weight": eos_weight, "epochs": epochs, "batch": batch,
            "grad_accum": grad_accum, "max_length": max_length, "seed": seed,
            "optim": sft_cfg.optim, "repetition_penalty": 1.0,
        },
        "global_step": tr_res.global_step,
        "train_loss": round(float(tr_res.training_loss), 4),
        "log_history": trainer.state.log_history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{stage_name}] DONE peak={peak_gb:.2f}/{total_vram_gb:.2f}GB loss={receipt['train_loss']} steps={receipt['global_step']} elapsed={receipt['elapsed_sec']}s", flush=True)

    trained_model = trainer.model
    trainer.optimizer = None
    trainer.lr_scheduler = None
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    if merge_after:
        print(f"[{stage_name}] Merging LoRA (+ lm_head if full) into base bf16 weights...", flush=True)
        trained_model = trained_model.merge_and_unload()
        trained_model.generation_config.repetition_penalty = 1.0
        trained_model.generation_config.eos_token_id = eos_id
        trained_model.generation_config.pad_token_id = tok.pad_token_id
        gc.collect()
        torch.cuda.empty_cache()
    return trained_model


def completion_logprob_sum(model, seq_ids, comp_start: int):
    import torch.nn.functional as F
    out = model(input_ids=seq_ids.unsqueeze(0)).logits[0]  # (S, V)
    sl = out[comp_start - 1 : -1, :].float()  # (C, V)
    sy = seq_ids[comp_start:]                  # (C,)
    return -F.cross_entropy(sl, sy, reduction="none")


def run_inline_grpo(
    base_s1s2_model,
    tok,
    prompts_path: Path,
    out_dir: Path,
    s2_eos_row_pt: Path | None,
    target_updates: int,
    max_prompts: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    lr: float,
    beta: float,
    r: int,
    alpha: int,
    max_wall_sec: int,
    seed: int,
    save_every: int = 50,
    optim_name: str = "auto",
):
    """Pure-PyTorch GRPO/RLVR inline on merged S1+S2 bf16 policy.

    disable_adapter() IS the exact merged S1+S2 reference policy (zero extra 9B model!).
    """
    import torch
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    eos_id = tok.eos_token_id
    tok.padding_side = "left"

    base_s1s2_model.cuda()
    base_s1s2_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_s1s2_model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(base_s1s2_model, peft_cfg)
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.eos_token_id = eos_id
    model.generation_config.pad_token_id = tok.pad_token_id

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[grpo] Inline on merged S1+S2! trainable={n_train:,} G={group_size} target_upd={target_updates} max_prompts={max_prompts} lr={lr} beta={beta} max_new={max_new_tokens}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    eff_optim = resolve_optim(optim_name, total_vram_gb, torch)
    if "bnb" in eff_optim:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(trainable, lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    print(f"[grpo] optim={eff_optim}", flush=True)

    prompts_pool = load_jsonl(prompts_path)
    prompts_sha = sha256_file(prompts_path)
    rng.shuffle(prompts_pool)

    history = []
    updates = 0
    seen = 0
    skipped_zero_var = 0
    sum_r, sum_kl, sum_eos = 0.0, 0.0, 0.0
    sum_vg_num, cnt_vg_num, sum_gsm_ok, cnt_gsm = 0.0, 0, 0.0, 0
    torch.cuda.reset_peak_memory_stats()

    def _save_snapshot():
        model.config.use_cache = True
        model.generation_config.repetition_penalty = 1.0
        model.generation_config.eos_token_id = eos_id
        model.generation_config.pad_token_id = tok.pad_token_id
        model.save_pretrained(str(out_dir))
        tok.save_pretrained(str(out_dir))
        model.generation_config.save_pretrained(str(out_dir))
        if s2_eos_row_pt is not None and s2_eos_row_pt.exists():
            shutil.copy2(str(s2_eos_row_pt), str(out_dir / "lm_head_eos_row.pt"))

    stop_reason = "completed"
    for item in prompts_pool:
        if updates >= target_updates:
            stop_reason = "target_updates_reached"
            break
        if seen >= max_prompts:
            stop_reason = "max_prompts_reached"
            break
        if (time.time() - t0) >= max_wall_sec:
            stop_reason = "max_wall_sec_reached"
            break
        seen += 1
        p_txt = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt", add_special_tokens=False).to("cuda")
        p_len = p_ids["input_ids"].shape[1]

        # 1. Generate G rollouts with repetition_penalty=1.0
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(
                **p_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                repetition_penalty=1.0,
                num_return_sequences=group_size,
                eos_token_id=eos_id,
                pad_token_id=tok.pad_token_id,
            )

        # 2. Score each rollout with exact verifier
        seqs, rewards = [], []
        for i in range(group_size):
            g = gen[i, p_len:]
            hits = (g == eos_id).nonzero(as_tuple=True)[0]
            stopped = len(hits) > 0
            eff_len = int(hits[0].item()) + 1 if stopped else int(g.numel())
            if eff_len == 0:
                eff_len = 1
            text = tok.decode(g[:eff_len], skip_special_tokens=True).strip()
            if item["kind"] == "vg":
                sc = score_vg(item, text, stopped)
                r_val = sc["reward"]
                if item["state"] not in ("missing", "conflict"):
                    sum_vg_num += sc["r_num"]
                    cnt_vg_num += 1
            else:
                ok = 1.0 if score_gsm(text, item["gold_answer"]) else 0.0
                r_val = 0.85 * ok + 0.15 * float(stopped) - (0.3 if not stopped else 0.0)
                sum_gsm_ok += ok
                cnt_gsm += 1
            sum_r += r_val
            sum_eos += float(stopped)
            rewards.append(r_val)
            seqs.append(gen[i, : p_len + eff_len].detach())

        r_t = torch.tensor(rewards, dtype=torch.float32)
        std_r = float(r_t.std(unbiased=False).item())
        if std_r < 1e-4:
            skipped_zero_var += 1
            if seen % 20 == 0:
                print(f"[grpo] skip seen={seen} upd={updates}/{target_updates} mean_r={r_t.mean():.3f} (0-var)", flush=True)
            continue

        adv = (r_t - r_t.mean()) / (std_r + 1e-6)

        # 3. Exact reference logprobs from merged S1+S2 via disable_adapter()
        model.config.use_cache = False
        ref_lps = []
        with model.disable_adapter(), torch.no_grad():
            for seq in seqs:
                ref_lps.append(completion_logprob_sum(model, seq, p_len).detach())

        # 4. Policy gradient + Schulman k3 KL update accumulated over G rollouts
        model.train()
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for seq, ref_lp, a_i in zip(seqs, ref_lps, adv):
            pol_lp = completion_logprob_sum(model, seq, p_len)
            diff = (ref_lp - pol_lp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(diff) - diff - 1.0
            pg_loss = -(float(a_i.item()) * pol_lp).mean()
            kl_loss = beta * kl_tok.mean()
            loss = (pg_loss + kl_loss) / group_size
            loss.backward()
            step_kl += float(kl_tok.mean().item()) / group_size

        del ref_lps
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        updates += 1
        sum_kl += step_kl

        if updates % 5 == 0 or updates == 1:
            rec = {
                "upd": updates, "seen": seen,
                "batch_r": round(float(r_t.mean().item()), 3),
                "std_r": round(std_r, 3),
                "kl": round(step_kl, 4),
                "gnorm": round(grad_norm, 3),
                "avg_r": round(sum_r / (seen * group_size), 4),
                "eos": round(sum_eos / (seen * group_size), 4),
                "vg_num": round(sum_vg_num / max(cnt_vg_num, 1), 4),
                "gsm_ok": round(sum_gsm_ok / max(cnt_gsm, 1), 4),
                "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[grpo] {json.dumps(rec)}", flush=True)

        if save_every > 0 and updates % save_every == 0:
            _save_snapshot()
            print(f"[grpo] Checkpoint saved at upd={updates}", flush=True)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    _save_snapshot()

    receipt = {
        "stage": "stage3_grpo_rlvr_inline",
        "stop_reason": stop_reason,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(peak_gb, 2),
        "prompts_sha256": prompts_sha,
        "updates": updates,
        "prompts_seen": seen,
        "skipped_zero_var": skipped_zero_var,
        "group_size": group_size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "lr": lr,
        "beta": beta,
        "r": r,
        "alpha": alpha,
        "mean_reward_all": round(sum_r / max(seen * group_size, 1), 4),
        "mean_kl_updates": round(sum_kl / max(updates, 1), 4),
        "eos_rate_rollouts": round(sum_eos / max(seen * group_size, 1), 4),
        "vg_numeric_rollouts": round(sum_vg_num / max(cnt_vg_num, 1), 4),
        "gsm_exact_rollouts": round(sum_gsm_ok / max(cnt_gsm, 1), 4),
        "history": history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "grpo_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[grpo] DONE stop={stop_reason} peak={peak_gb:.2f}GB upd={updates} seen={seen} mean_r={receipt['mean_reward_all']} kl={receipt['mean_kl_updates']} elapsed={receipt['elapsed_sec']}s", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-train", required=True)
    ap.add_argument("--s1-val", required=True)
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
    ap.add_argument("--s2-epochs", type=float, default=2.0)
    ap.add_argument("--optim", default="auto", choices=["auto", "adamw_bnb_8bit", "adamw_torch", "adamw_torch_fused"])
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--grpo-group-size", type=int, default=8)
    ap.add_argument("--grpo-target-updates", type=int, default=200)
    ap.add_argument("--grpo-max-prompts", type=int, default=450)
    ap.add_argument("--grpo-max-new-tokens", type=int, default=256)
    ap.add_argument("--grpo-lr", type=float, default=1e-5)
    ap.add_argument("--grpo-beta", type=float, default=0.03)
    ap.add_argument("--grpo-max-wall-sec", type=int, default=7200)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_root = Path(a.out_root)
    eval_dir = out_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    content_dir = Path(a.content_dir)
    content_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision, trust_remote_code=True)
    tok.chat_template = Path(a.template).read_text(encoding="utf-8")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_vram_gb >= 60.0:
        batch_s1, accum_s1, batch_s2, accum_s2 = 4, 8, 4, 8
    elif total_vram_gb >= 35.0:
        batch_s1, accum_s1, batch_s2, accum_s2 = 2, 16, 2, 16
    elif total_vram_gb >= 20.0:
        batch_s1, accum_s1, batch_s2, accum_s2 = 1, 32, 1, 32
    else:
        raise RuntimeError(f"Expected L4/A100 (>=20GB VRAM), got {total_vram_gb:.1f}GB")
    print(f"GPU={torch.cuda.get_device_name(0)} ({total_vram_gb:.1f}GB) -> S1 {batch_s1}x{accum_s1}, S2 {batch_s2}x{accum_s2}, GRPO G={a.grpo_group_size}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        a.base, revision=a.revision, dtype=torch.bfloat16, trust_remote_code=True
    )
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id

    # ---------------- STAGE 1 (save adapter BEFORE merge!) ----------------
    s1_train = load_jsonl(Path(a.s1_train))
    s1_val = load_jsonl(Path(a.s1_val))
    model = run_sft_stage(
        "stage1_tr_math", model, tok, s1_train, s1_val, out_root / "stage1",
        epochs=1.0, lr=2e-4, lm_head_lr=5e-5, r=64, alpha=128, eos_weight=5.0,
        batch=batch_s1, grad_accum=accum_s1, max_length=a.max_length, seed=1212,
        train_sha=sha256_file(Path(a.s1_train)), val_sha=sha256_file(Path(a.s1_val)),
        merge_after=True, save_adapter=True, optim_name=a.optim,
    )
    pack_dir(out_root / "stage1", "stage1", content_dir / "bilge_s1_adapter.tar.gz")
    model.cuda()
    run_full_eval(
        model, tok, eval_dir, "stage1",
        zonay_path=Path(a.eval_zonay), gsm_path=Path(a.eval_gsm),
        textile_path=Path(a.eval_textile), vg_id_path=Path(a.eval_vg_id),
        vg_ood_path=Path(a.eval_vg_ood), gsm_limit=100, vg_limit=60,
    )
    pack_receipts(out_root, content_dir / "bilge_s1s2_grpo_receipts.tar.gz")
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 2 (save adapter BEFORE merge!) ----------------
    s2_train = load_jsonl(Path(a.s2_train))
    s2_val = load_jsonl(Path(a.s2_val))
    model = run_sft_stage(
        "stage2_textile_verified", model, tok, s2_train, s2_val, out_root / "stage2",
        epochs=a.s2_epochs, lr=1e-4, lm_head_lr=2e-5, r=32, alpha=64, eos_weight=5.0,
        batch=batch_s2, grad_accum=accum_s2, max_length=a.max_length, seed=1213,
        train_sha=sha256_file(Path(a.s2_train)), val_sha=sha256_file(Path(a.s2_val)),
        merge_after=True, save_adapter=True, optim_name=a.optim,
    )
    pack_dir(out_root / "stage2", "stage2", content_dir / "bilge_s2_adapter.tar.gz")
    model.cuda()
    run_full_eval(
        model, tok, eval_dir, "stage2",
        zonay_path=Path(a.eval_zonay), gsm_path=Path(a.eval_gsm),
        textile_path=Path(a.eval_textile), vg_id_path=Path(a.eval_vg_id),
        vg_ood_path=Path(a.eval_vg_ood), gsm_limit=100, vg_limit=60,
    )
    pack_receipts(out_root, content_dir / "bilge_s1s2_grpo_receipts.tar.gz")
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 3 GRPO (inline on merged S1+S2!) ----------------
    s2_eos_pt = out_root / "stage2" / "lm_head_eos_row.pt"
    model = run_inline_grpo(
        model, tok, Path(a.rlvr_prompts), out_root / "stage3_grpo",
        s2_eos_row_pt=s2_eos_pt if s2_eos_pt.exists() else None,
        target_updates=a.grpo_target_updates,
        max_prompts=a.grpo_max_prompts,
        group_size=a.grpo_group_size,
        max_new_tokens=a.grpo_max_new_tokens,
        temperature=0.8,
        lr=a.grpo_lr,
        beta=a.grpo_beta,
        r=32,
        alpha=64,
        max_wall_sec=a.grpo_max_wall_sec,
        seed=20261224,
        save_every=50,
        optim_name=a.optim,
    )
    pack_dir(out_root / "stage3_grpo", "stage3_grpo", content_dir / "bilge_s3_grpo_adapter.tar.gz")
    run_full_eval(
        model, tok, eval_dir, "stage3_grpo",
        zonay_path=Path(a.eval_zonay), gsm_path=Path(a.eval_gsm),
        textile_path=Path(a.eval_textile), vg_id_path=Path(a.eval_vg_id),
        vg_ood_path=Path(a.eval_vg_ood), gsm_limit=100, vg_limit=60,
    )

    manifest = {
        "base_model": a.base,
        "base_revision": a.revision,
        "gpu": torch.cuda.get_device_name(0),
        "use_full_lm_head": total_vram_gb >= 35.0,
        "repetition_penalty": 1.0,
        "reload_order": [
            "1. Load base bf16 BILGEM-AI/Bilge-9B-base@80a1afcddd45b33cebad7924d3233316d33dde88",
            "2. PeftModel.from_pretrained(m, 'stage1').merge_and_unload(); if stage1/lm_head_eos_row.pt exists, copy row into lm_head.weight[eos_id]",
            "3. PeftModel.from_pretrained(m, 'stage2').merge_and_unload(); if stage2/lm_head_eos_row.pt exists, copy row into lm_head.weight[eos_id]",
            "4. PeftModel.from_pretrained(m, 'stage3_grpo') (optional merge_and_unload()); enforce repetition_penalty=1.0",
        ],
        "artifacts": {
            name: {
                "adapter_sha256": sha256_file(out_root / name / "adapter_model.safetensors"),
                "adapter_bytes": (out_root / name / "adapter_model.safetensors").stat().st_size,
                "has_lm_head_eos_row": (out_root / name / "lm_head_eos_row.pt").exists(),
            }
            for name in ("stage1", "stage2", "stage3_grpo")
        },
    }
    (out_root / "reload_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pack_receipts(out_root, content_dir / "bilge_s1s2_grpo_receipts.tar.gz")
    print("S1S2_GRPO_PIPELINE_DONE", flush=True)


if __name__ == "__main__":
    main()
