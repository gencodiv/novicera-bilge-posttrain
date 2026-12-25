#!/usr/bin/env python3
"""Load BILGEM-AI/Bilge-9B-base + novicera-tr-math-bilge9b-lora-v0.1 cleanly.

Important:
  1. Applies lm_head_eos_row.pt to the untied output head (<|im_end|>, id=1).
  2. Sets repetition_penalty=1.0 (base generation_config defaults to 1.1).
"""
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_ID = "BILGEM-AI/Bilge-9B-base"
BASE_REV = "80a1afcddd45b33cebad7924d3233316d33dde88"
ADAPTER_ID = "GencoDiv/novicera-tr-math-bilge9b-lora-v0.1"


def main():
    tok = AutoTokenizer.from_pretrained(ADAPTER_ID, trust_remote_code=True)
    tok.chat_template = Path(
        hf_hub_download(ADAPTER_ID, "chat_template.jinja")
    ).read_text(encoding="utf-8")

    base = AutoModelForCausalLM.from_pretrained(
        BASE_ID, revision=BASE_REV, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    eos_pt = hf_hub_download(ADAPTER_ID, "lm_head_eos_row.pt")
    blob = torch.load(eos_pt, map_location="cpu", weights_only=True)
    with torch.no_grad():
        head_w = base.get_output_embeddings().weight
        head_w[int(blob["eos_id"])].copy_(blob["weight"].to(device=head_w.device, dtype=head_w.dtype))

    model = PeftModel.from_pretrained(base, ADAPTER_ID)
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.eval()

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Bir kumaşın metresi 180 TL'dir. 4,5 metre kumaş alınca toplam kaç TL ödenir?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=192,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
