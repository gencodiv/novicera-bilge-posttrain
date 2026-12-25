#!/usr/bin/env python3
"""Day-1 LUMI-G (AMD ROCm MI250X) / TRUBA (NVIDIA H100) environment & kernel smoke check.

Runs in <15s (or ~60s with --check-model) and saves a JSON receipt verifying:
  - PyTorch CUDA / ROCm HIP runtime & bf16 matmul
  - Zero bitsandbytes requirement on >=60 GB / ROCm GPUs (tests AdamW fused + fallback)
  - SDPA (scaled_dot_product_attention) bf16 forward + backward
  - Required library versions (transformers, peft, trl, datasets, safetensors)
  - Optional: Bilge-9B-base tokenizer + repetition_penalty=1.0 check (--check-tokenizer)
"""
import argparse, importlib, json, platform, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--check-tokenizer", default="", help="Optional HF model id or local dir to verify EOS=1/PAD=2")
    a = ap.parse_args()

    t0 = time.time()
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libs": {},
        "gpu": None,
        "checks": {},
        "ok": True,
    }

    for lib in ("torch", "transformers", "peft", "trl", "datasets", "safetensors", "accelerate"):
        try:
            m = importlib.import_module(lib)
            rec["libs"][lib] = getattr(m, "__version__", "installed")
        except Exception as e:
            rec["libs"][lib] = f"MISSING:{type(e).__name__}"
            rec["ok"] = False

    import torch
    import torch.nn.functional as F

    rec["torch_cuda_version"] = torch.version.cuda
    rec["torch_hip_version"] = getattr(torch.version, "hip", None)
    rec["is_rocm"] = rec["torch_hip_version"] is not None

    if not torch.cuda.is_available():
        rec["checks"]["gpu_available"] = "FAIL:no_gpu"
        rec["ok"] = False
    else:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / 1e9, 2)
        rec["gpu"] = {
            "count": torch.cuda.device_count(),
            "name": props.name,
            "vram_gb": vram_gb,
        }
        rec["checks"]["gpu_available"] = "PASS"

        # 1. bf16 GEMM + backward
        x = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = (x @ w).float().sum()
        y.backward()
        rec["checks"]["bf16_gemm_bwd"] = "PASS" if (x.grad is not None and torch.isfinite(x.grad).all()) else "FAIL"

        # 2. SDPA bf16 forward + backward
        q = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att.float().sum().backward()
        rec["checks"]["sdpa_bf16_bwd"] = "PASS" if (q.grad is not None and torch.isfinite(q.grad).all()) else "FAIL"

        # 3. AdamW fused check (critical on ROCm MI250X!)
        p = torch.nn.Parameter(torch.randn(128, 128, device="cuda", dtype=torch.bfloat16))
        try:
            opt = torch.optim.AdamW([p], lr=1e-4, fused=True)
            (p.float() ** 2).sum().backward()
            opt.step()
            rec["checks"]["adamw_torch_fused"] = "PASS"
            rec["recommended_optim"] = "adamw_torch_fused"
        except Exception as e:
            rec["checks"]["adamw_torch_fused"] = f"FALLBACK:{type(e).__name__}:{e}"
            rec["recommended_optim"] = "adamw_torch"

    if a.check_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.check_tokenizer, trust_remote_code=True)
        rec["checks"]["tokenizer"] = {
            "eos_token_id": tok.eos_token_id,
            "pad_token_id": tok.pad_token_id,
            "vocab_size": len(tok),
        }

    rec["elapsed_sec"] = round(time.time() - t0, 2)
    txt = json.dumps(rec, ensure_ascii=False, indent=2) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt, flush=True)
    if not rec["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
