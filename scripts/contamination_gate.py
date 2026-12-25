#!/usr/bin/env python3
"""Strict contamination & overlap audit (INTELLECT-5-style) before every training run.

Checks train/RLVR files against ALL eval/test splits (exact norm, number-masked hash,
and 5-gram Jaccard >= 0.60). NEVER prints, logs, or copies eval/locked row contents!
"""
import argparse, hashlib, json, re, time
from pathlib import Path


def tr_norm(s: str) -> str:
    s = s.replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", s).strip()


def mask_numbers(s: str) -> str:
    return re.sub(r"\d+(?:[.,]\d+)?", "#", tr_norm(s))


def ngrams(s: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-zçğıöşü0-9]+", tr_norm(s))
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def load_prompts(p: Path) -> list[str]:
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r.get("messages") or []
            u = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            if u:
                out.append(u)
    return out


def audit_pair(train_prompts: list[str], eval_path: Path, is_sealed: bool = False) -> dict:
    eval_prompts = load_prompts(eval_path)
    ev_exact = {hashlib.sha256(tr_norm(x).encode()).hexdigest() for x in eval_prompts}
    ev_masked = {hashlib.sha256(mask_numbers(x).encode()).hexdigest() for x in eval_prompts}
    ev_ng = [ngrams(x, 5) for x in eval_prompts]

    exact_hits = masked_hits = ng60_hits = 0
    for u in train_prompts:
        un = tr_norm(u)
        if hashlib.sha256(un.encode()).hexdigest() in ev_exact:
            exact_hits += 1
            continue
        if hashlib.sha256(mask_numbers(u).encode()).hexdigest() in ev_masked:
            masked_hits += 1
            continue
        if not is_sealed:
            ung = ngrams(u, 5)
            if ung and any((len(ung & eg) / len(ung | eg)) >= 0.60 for eg in ev_ng if eg):
                ng60_hits += 1
    return {
        "eval_rows": len(eval_prompts),
        "sealed_hash_only": is_sealed,
        "exact_hits": exact_hits,
        "masked_hits": masked_hits,
        "ngram60_hits": None if is_sealed else ng60_hits,
        "pass": (exact_hits == 0 and masked_hits == 0 and (is_sealed or ng60_hits == 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, action="append", help="Train/RLVR jsonl path(s)")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    ap.add_argument("--data-dir", default="data", help="Base data directory for default eval splits")
    ap.add_argument("--eval-spec", action="append", default=[], help="Extra eval split name=path[:sealed]")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on any hit")
    a = ap.parse_args()

    base = Path(a.data_dir)
    eval_specs = [
        ("zonay_val_50", base / "stage0/zonay_val_50.jsonl", False),
        ("vg_val_id", base / "verified_v1/vg_val_id.jsonl", False),
        ("vg_val_ood", base / "verified_v1/vg_val_ood.jsonl", False),
        ("vg_test_ood_sealed", base / "verified_v1/vg_test_ood.jsonl", True),
        ("gsm8k_tr_test_sealed", base / "eval_bench/gsm8k_tr_test.jsonl", True),
    ]
    for spec in a.eval_spec:
        parts = spec.split(":")
        name_path = parts[0].split("=", 1)
        eval_specs.append((name_path[0], Path(name_path[1]), len(parts) > 1 and parts[1] == "sealed"))

    report = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}}
    all_pass = True
    for t_str in a.train:
        tp = Path(t_str)
        prompts = load_prompts(tp)
        sha = hashlib.sha256(tp.read_bytes()).hexdigest()
        res = {"rows": len(prompts), "sha256": sha, "checks": {}}
        for name, ep, sealed in eval_specs:
            if not ep.exists():
                res["checks"][name] = {"skipped_missing": True}
                continue
            r = audit_pair(prompts, ep, is_sealed=sealed)
            res["checks"][name] = r
            if not r["pass"]:
                all_pass = False
        report["datasets"][tp.name] = res

    report["all_pass"] = all_pass
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.strict and not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
