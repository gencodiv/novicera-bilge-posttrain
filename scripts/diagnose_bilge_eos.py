#!/usr/bin/env python3
"""Diagnostic script for BILGEM-AI/Bilge-9B-base config, tokenizer, and EOS logit scale.

Default mode requires NO GPU (downloads only tiny JSON/tokenizer metadata) and checks:
  1. Untied output head (`tie_word_embeddings == False`), `hidden_size == 4096`.
  2. Special token IDs (`<|im_start|>`, `<|im_end|>` = 1, `<|endoftext|>` / pad = 2, `<think>`, `<tool_call>`).
  3. Default `generation_config.json` `repetition_penalty` trap (1.1 vs 1.0).

Pass `--with-model` on a BF16 GPU (>=22 GB VRAM) to measure actual pre-EOS logit magnitudes
(~216–228) and the exact logit drop caused by `repetition_penalty=1.1` (~19.6–20.7 points).
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--revision", default="80a1afcddd45b33cebad7924d3233316d33dde88")
    ap.add_argument("--template", default="templates/bilge_chat_template.jinja")
    ap.add_argument("--with-model", action="store_true", help="Load BF16 weights on GPU and measure raw EOS logit drop")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    cfg = AutoConfig.from_pretrained(a.model, revision=a.revision, trust_remote_code=True)
    gen_cfg = GenerationConfig.from_pretrained(a.model, revision=a.revision)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision, trust_remote_code=True)

    special_probe = {}
    for sym in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"):
        ids = tok.encode(sym, add_special_tokens=False)
        special_probe[sym] = ids

    rep_pen = getattr(gen_cfg, "repetition_penalty", 1.0)
    report = {
        "model": a.model,
        "revision": a.revision,
        "architecture": getattr(cfg, "architectures", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
        "vocab_size": len(tok),
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "has_default_chat_template": bool(tok.chat_template),
        "default_generation_config": {
            "repetition_penalty": rep_pen,
            "eos_token_id": getattr(gen_cfg, "eos_token_id", None),
            "pad_token_id": getattr(gen_cfg, "pad_token_id", None),
        },
        "special_tokens": special_probe,
        "findings": {
            "untied_lm_head_requires_eos_adaptation": (getattr(cfg, "tie_word_embeddings", True) is False),
            "repetition_penalty_gt_1_suppresses_im_end": (rep_pen is not None and float(rep_pen) > 1.0),
            "missing_chat_template_in_base_repo": not bool(tok.chat_template),
        },
    }

    if a.with_model:
        import torch
        from transformers import AutoModelForCausalLM

        tpl = Path(a.template)
        if tpl.exists():
            tok.chat_template = tpl.read_text(encoding="utf-8")
        m = AutoModelForCausalLM.from_pretrained(
            a.model, revision=a.revision, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        ).eval()
        prompt = (
            "<|im_start|>user\n12 ile 15'in çarpımı kaçtır?<|im_end|>\n"
            "<|im_start|>assistant\n12 x 15 = 180."
        )
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(m.device)
        with torch.no_grad():
            logits = m(**ids).logits[0, -1].float()
        eos_id = tok.eos_token_id
        raw_eos = float(logits[eos_id].item())
        penalized_eos = raw_eos / 1.1 if raw_eos > 0 else raw_eos * 1.1
        top_val, top_idx = torch.topk(logits, k=5)
        report["bf16_logit_probe"] = {
            "eos_id": eos_id,
            "raw_eos_logit": round(raw_eos, 3),
            "penalized_eos_logit_at_rp11": round(penalized_eos, 3),
            "logit_drop_points_at_rp11": round(raw_eos - penalized_eos, 3),
            "top5_raw_tokens": [
                {"id": int(i.item()), "tok": tok.decode([int(i.item())]), "logit": round(float(v.item()), 3)}
                for v, i in zip(top_val, top_idx)
            ],
        }

    out_txt = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(out_txt, encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()
