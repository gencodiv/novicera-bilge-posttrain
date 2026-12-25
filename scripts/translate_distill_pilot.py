#!/usr/bin/env python3
"""Safe EN -> TR distillation-translation pilot pipeline (mask -> translate -> unmask -> verify).

Supports:
  - Protected span masking for LaTeX ($...$, $$...$$), JSON tool-call blocks, and numbers/units.
  - Pluggable backends: `mock` (local round-trip test), `openai-compat` (vLLM/SGLang endpoint),
    and `hf-bilge-translate` (BILGEM-AI/Bilge-gemma3-27B-translate).
  - Strict verification: exact placeholder survival, JSON validity, Decimal numeric check.
  - Note: Check Gemma Terms of Use + bilge-community-1.0 before redistributing translated corpora.
"""
import argparse, json, re, time, urllib.request
from decimal import Decimal
from pathlib import Path

SPAN_RE = re.compile(
    r"(<\/?think>|\$\$.*?\$\$|\$[^$\n]+\$|```json[\s\S]*?```|\{[^{}]*\"[a-zA-Z0-9_]+\"\s*:[^{}]*\}|±?(?:\b|\B(?<=±))\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[ \t]*(?:g/m²|m²|CO₂e|cm|mm|kg|kWh|TL|EUR|USD|tex|Ne|denye|kat|g|m|L)(?![a-zA-Z0-9_])|%)?|±?\b\d+(?:[.,]\d+)?(?:[ \t]*(?:g/m²|m²|CO₂e|cm|mm|kg|kWh|TL|EUR|USD|tex|Ne|denye|kat|g|m|L)(?![a-zA-Z0-9_])|%)?)",
    re.S,
)


def mask_spans(text: str) -> tuple[str, dict[str, str]]:
    mapping: dict[str, str] = {}

    def _repl(m: re.Match) -> str:
        tok = f"__P{len(mapping)}__"
        mapping[tok] = m.group(0)
        return tok

    return SPAN_RE.sub(_repl, text), mapping


def unmask_and_check(translated: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    errors = []
    out = translated
    for tok, orig in mapping.items():
        if out.count(tok) != 1:
            errors.append(f"placeholder_count:{tok}={out.count(tok)}")
            continue
        out = out.replace(tok, orig)
    # Catch any hallucinated leftover placeholder token
    stray = re.findall(r"__P\d+__", out)
    if stray:
        errors.append(f"stray_placeholder:{stray[:3]}")
    return out, errors


def check_json_blocks(text: str) -> list[str]:
    errs = []
    for m in re.finditer(r"```json\s*([\s\S]*?)```", text):
        try:
            json.loads(m.group(1))
        except Exception as e:
            errs.append(f"invalid_json:{type(e).__name__}")
    return errs


def check_gold_decimal(text: str, gold: str | None) -> list[str]:
    if not gold:
        return []
    g = Decimal(str(gold).replace(",", ""))
    cands = re.findall(
        r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:[.,]\d+)?",
        text,
    )
    for c in cands:
        if "," in c and "." in c:
            norm = c.replace(",", "") if c.rfind(".") > c.rfind(",") else c.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", c):
            norm = c.replace(",", "")
        elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", c):
            norm = c.replace(".", "")
        else:
            norm = c.replace(",", ".")
        try:
            if abs(Decimal(norm) - g) <= Decimal("1e-3"):
                return []
        except Exception:
            pass
    return [f"decimal_mismatch:expected={gold}"]


def call_openai_compat(endpoint: str, model: str, masked_en: str) -> str:
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Translate English to natural technical Turkish. "
                    "Preserve every __P0__, __P1__, ... placeholder EXACTLY once without editing, deleting, or spacing."
                ),
            },
            {"role": "user", "content": masked_en},
        ],
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"]


def run_pilot(rows: list[dict], backend: str, endpoint: str, model: str) -> tuple[list[dict], dict]:
    kept, dropped = [], []
    reasons: dict[str, int] = {}
    for row in rows:
        en = row["en_text"]
        masked, mp = mask_spans(en)
        if backend == "mock":
            tr_masked = masked
        elif backend == "openai-compat":
            tr_masked = call_openai_compat(endpoint, model, masked)
        else:
            raise NotImplementedError(f"Use vLLM/SGLang openai-compat for {backend} (e.g. Bilge-gemma3-27B-translate)")
        tr_text, errs = unmask_and_check(tr_masked, mp)
        errs.extend(check_json_blocks(tr_text))
        errs.extend(check_gold_decimal(tr_text, row.get("gold_answer")))
        if errs:
            for e in errs:
                k = e.split(":")[0]
                reasons[k] = reasons.get(k, 0) + 1
            dropped.append({"id": row["id"], "errors": errs})
        else:
            kept.append({**row, "tr_text": tr_text, "protected_spans": len(mp)})
    summary = {
        "backend": backend,
        "total": len(rows),
        "kept": len(kept),
        "dropped": len(dropped),
        "pass_rate": round(len(kept) / max(len(rows), 1), 4),
        "drop_reasons": reasons,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return kept, summary


def selftest():
    sample = [
        {
            "id": "math-latex-1",
            "en_text": "Compute $\\frac{18}{2} = 9$ and verify shrinkage $L_{cut} = 100 / 0.9 = 111.11$ cm. Final answer: 111.11",
            "gold_answer": "111.11",
        },
        {
            "id": "erp-tool-1",
            "en_text": "Call the inventory lookup tool with:\n```json\n{\"tool\": \"lookup_stock\", \"sku\": \"KUM-420\", \"qty_m\": 250}\n```\nThen compare against 200 m safety stock.",
            "gold_answer": "250",
        },
    ]
    kept, summary = run_pilot(sample, "mock", "", "")
    assert summary["pass_rate"] == 1.0 and len(kept) == 2, summary
    # Intentional corruption canary (dropped placeholder!)
    masked, mp = mask_spans(sample[0]["en_text"])
    _, errs = unmask_and_check(masked.replace("__P0__", ""), mp)
    assert errs and errs[0].startswith("placeholder_count:"), errs
    print("SELFTEST_PASS", json.dumps(summary, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input", default="")
    ap.add_argument("--out-dir", default="results/translate_pilot")
    ap.add_argument("--backend", default="mock", choices=["mock", "openai-compat", "hf-bilge-translate"])
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="BILGEM-AI/Bilge-gemma3-27b-translate")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    rows = [json.loads(l) for l in Path(a.input).open(encoding="utf-8") if l.strip()]
    kept, summary = run_pilot(rows, a.backend, a.endpoint, a.model)
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "translated_kept.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    (od / "pilot_receipt.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
