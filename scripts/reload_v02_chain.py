#!/usr/bin/env python3
"""Load the full 3-stage chain cleanly to reproduce novicera-tr-reasoning-bilge9b-lora-v0.2:
  1. BILGEM-AI/Bilge-9B-base@80a1afcddd45b33cebad7924d3233316d33dde88
  2. GencoDiv/novicera-tr-math-bilge9b-lora-v0.1 (+ lm_head_eos_row.pt) -> merge
  3. stage2_v2 (+ lm_head_eos_row.pt) -> merge
  4. stage3_grpo_v2 (optional merge) -> generate with repetition_penalty=1.0
"""
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_ID = "BILGEM-AI/Bilge-9B-base"
BASE_REV = "80a1afcddd45b33cebad7924d3233316d33dde88"
S1_ID = "GencoDiv/novicera-tr-math-bilge9b-lora-v0.1"
V02_ID = "GencoDiv/novicera-tr-reasoning-bilge9b-lora-v0.2"


def apply_eos_row(model, eos_pt_path: str):
    blob = torch.load(eos_pt_path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        w = model.get_output_embeddings().weight
        w[int(blob["eos_id"])].copy_(blob["weight"].to(device=w.device, dtype=w.dtype))


def main():
    s1_dir = snapshot_download(S1_ID)
    v02_dir = snapshot_download(V02_ID)

    tok = AutoTokenizer.from_pretrained(S1_ID, trust_remote_code=True)
    tok.chat_template = Path(s1_dir, "chat_template.jinja").read_text(encoding="utf-8")

    # Merge Stage 1 on CPU/bf16 first to keep VRAM low
    m = AutoModelForCausalLM.from_pretrained(
        BASE_ID, revision=BASE_REV, dtype=torch.bfloat16, trust_remote_code=True
    )
    apply_eos_row(m, str(Path(s1_dir, "lm_head_eos_row.pt")))
    m = PeftModel.from_pretrained(m, s1_dir).merge_and_unload()

    # Merge Stage 2 v2
    apply_eos_row(m, str(Path(v02_dir, "stage2_v2", "lm_head_eos_row.pt")))
    m = PeftModel.from_pretrained(m, str(Path(v02_dir, "stage2_v2"))).merge_and_unload()

    # Apply Stage 3 GRPO v2
    m = PeftModel.from_pretrained(m, str(Path(v02_dir, "stage3_grpo_v2"))).merge_and_unload()
    m = m.cuda().eval()
    m.generation_config.repetition_penalty = 1.0
    m.generation_config.eos_token_id = tok.eos_token_id
    m.generation_config.pad_token_id = tok.pad_token_id

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Bir atölyede günde 120 ürün dikiliyor. 6 iş gününde toplam kaç ürün çıkar?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = m.generate(
            **inputs, max_new_tokens=192, do_sample=False,
            repetition_penalty=1.0, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        )
    print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
