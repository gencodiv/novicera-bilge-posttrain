#!/usr/bin/env python3
"""Comprehensive evaluator for Bilge-9B Stage 1 & Stage 2 (repetition_penalty=1.0 ALWAYS!).

Measures:
  1. zonay_val_50: EOS stop rate, eos_top1, mean_eos_nll, loop count.
  2. GSM8K-TR sealed test (100 rows): exact numeric answer match + EOS rate.
  3. combined_val.jsonl (83 NLL + 24 gen): v8/textile540 NLL/PPL, EOS, over-ask rate (/11).
  4. vg_val_id (in-family held-out seeds): exact GRPO verifier score (numeric, unit, epistemic, over-ask, EOS).
  5. vg_val_ood (UNSEEN families VG07, VG13, VG19): exact GRPO verifier score.
"""
import json, math, re, sys, time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def tr_low(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def _parse_tr_nums(text: str) -> list[Decimal]:
    out = []
    for m in re.findall(r"-?\d{1,3}(?:\.\d{3})*(?:,\d+)?|-?\d+(?:[.,]\d+)?", text):
        if "." in m and "," in m:
            norm = m.replace(".", "").replace(",", ".")
        elif "," in m:
            norm = m.replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", m):
            norm = m.replace(".", "")
        else:
            norm = m
        try:
            out.append(Decimal(norm))
        except Exception:
            pass
    return out


def score_gsm(pred: str, gold: str) -> bool:
    gold_clean = str(gold).replace(",", "").strip()
    try:
        g = Decimal(gold_clean)
    except Exception:
        return gold_clean in pred
    # Prefer number after "Sonuç:" if present, else last number in pred
    m = re.search(r"sonu[çc]\s*[:=]\s*([^\n]+)", tr_low(pred))
    cand_nums = _parse_tr_nums(m.group(1)) if m else []
    if not cand_nums:
        cand_nums = _parse_tr_nums(pred)
    if not cand_nums:
        return False
    return abs(cand_nums[-1] - g) <= Decimal("1e-3")


def score_vg(row: dict, pred: str, eos_stopped: bool) -> dict:
    # Standalone copy of verified_gen.score_grpo_reward for self-contained Colab bundle
    v = row["verifier"]
    st = row["state"]
    low = tr_low(pred)
    user_low = tr_low(row["messages"][0]["content"])
    pred_for_num = pred.replace(v["missing_field"], "") if (st == "missing" and v.get("missing_field")) else pred
    nums = _parse_tr_nums(pred_for_num)
    if st in ("missing", "conflict"):
        r_num = 1.0 if (st == "missing" and not nums) else (1.0 if st == "conflict" else 0.0)
    else:
        gt = Decimal(v["expected_numeric"])
        tol = Decimal("0") if v["places"] == 0 else max(Decimal("0.005") * abs(gt), Decimal("0.5") * (Decimal("10") ** (-v["places"])))
        r_num = 1.0 if any(abs(x - gt) <= tol for x in nums) else 0.0
    asks_q = any(k in low for k in ("kayıt yok", "alanı eksik", "eksik olduğu için", "paylaş", "belirtilmemiş", "kesin karar verilemez", "?"))
    flags_c = any(k in low for k in ("çeliş", "iki farklı", "hangisi", "uyuşm", "farkı doğrulan")) or ("bir kayıtta" in low and "diğerinde" in low)
    if st == "missing":
        mf = tr_low(v.get("missing_field") or "")
        r_ep = 1.0 if (asks_q and (not mf or mf in low)) else 0.0
    elif st == "conflict":
        r_ep = 1.0 if flags_c else 0.0
    elif st == "boundary":
        r_ep = 1.0 if (any(k in low for k in ("sınır", "eşik", "eşiğ", "hedef", "eşit")) and not asks_q) else 0.0
    else:
        r_ep = 0.0 if asks_q else 1.0
    over_ask = (st not in ("missing", "conflict")) and asks_q
    cite_pat = r"\b(?:iso|astm|en|din|ec|eu)\s*[-/]?\s*\d{3,}|madde\s+\d+|ecthr\b"
    r_cite = 1.0 if set(re.findall(cite_pat, low)) <= set(re.findall(cite_pat, user_low)) else 0.0
    return {
        "r_num": r_num, "r_ep": r_ep, "r_cite": r_cite,
        "over_ask": over_ask, "eos": float(eos_stopped),
        "reward": round(0.40 * r_num + 0.25 * r_ep + 0.15 * 1.0 + 0.10 * r_cite + 0.10 * float(eos_stopped) - (0.3 if over_ask else 0.0), 4),
    }


def _gen_batch(model, tok, rows, batch_size=10, max_new_tokens=512):
    import torch
    tok.padding_side = "left"
    eid = tok.eos_token_id
    prompts = [
        tok.apply_chat_template([m for m in r["messages"] if m["role"] in ("system", "user")], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    out = []
    for st in range(0, len(rows), batch_size):
        enc = tok(prompts[st : st + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        il = enc["input_ids"].shape[1]
        with torch.no_grad():
            gg = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                repetition_penalty=1.0, eos_token_id=eid, pad_token_id=tok.pad_token_id,
            )
        for i, r in enumerate(rows[st : st + batch_size]):
            g = gg[i, il:]
            hits = (g == eid).nonzero(as_tuple=True)[0]
            stopped = len(hits) > 0
            ln = int(hits[0].item()) + 1 if stopped else int(g.numel())
            text = tok.decode(g[:ln], skip_special_tokens=True).strip()
            out.append((r, stopped, ln, text))
    return out


def _nll_stats(model, tok, rows):
    import torch, torch.nn.functional as F
    eid = tok.eos_token_id
    nll_sum, tok_cnt, eos_nll_sum, eos_top1, eos_cnt = 0.0, 0, 0.0, 0, 0
    sub_stats = {}
    with torch.no_grad():
        for r in rows:
            msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
            enc = tok.apply_chat_template(msgs, tokenize=True, return_assistant_tokens_mask=True, return_dict=True)
            ids = torch.tensor([enc["input_ids"]], device="cuda")
            mask = torch.tensor([enc["assistant_masks"]], device="cuda")
            logits = model(input_ids=ids).logits
            sl = logits[:, :-1, :].float()
            sy = ids[:, 1:]
            sm = mask[:, 1:].bool()
            tl = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), reduction="none").view(sy.shape)
            ep = sm & (sy == eid)
            if ep.any():
                eos_nll_sum += float(tl[ep].sum().item())
                eos_top1 += int((sl.argmax(dim=-1)[ep] == eid).sum().item())
                eos_cnt += int(ep.sum().item())
            s, c = float(tl[sm].sum().item()), int(sm.sum().item())
            nll_sum += s; tok_cnt += c
            sk = "t5" if str(r.get("origin", "")).startswith("textile540") else "v8"
            sub_stats.setdefault(sk, [0.0, 0])
            sub_stats[sk][0] += s; sub_stats[sk][1] += c
    res = {
        "tokens": tok_cnt,
        "mean_nll": round(nll_sum / max(tok_cnt, 1), 4),
        "ppl": round(math.exp(min(nll_sum / max(tok_cnt, 1), 20.0)), 3),
        "eos_top1": round(eos_top1 / max(eos_cnt, 1), 4),
        "mean_eos_nll": round(eos_nll_sum / max(eos_cnt, 1), 4),
    }
    for k, (s, c) in sub_stats.items():
        res[f"{k}_nll"] = round(s / max(c, 1), 4)
        res[f"{k}_tok"] = c
    return res


def run_full_eval(model, tok, eval_dir: Path, tag: str, zonay_path: Path, gsm_path: Path, textile_path: Path, vg_id_path: Path, vg_ood_path: Path, gsm_limit=100, vg_limit=60):
    t0 = time.time()
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.eval()
    report = {"tag": tag}

    # 1. zonay holdout 50
    zr = load_jsonl(zonay_path)
    z_nll = _nll_stats(model, tok, zr)
    z_gen = _gen_batch(model, tok, zr, batch_size=10, max_new_tokens=512)
    report["zonay_50"] = {
        "nll": z_nll,
        "eos_rate": round(sum(s for _, s, _, _ in z_gen) / len(z_gen), 4),
        "avg_tokens": round(sum(l for _, _, l, _ in z_gen) / len(z_gen), 1),
    }

    # 2. GSM8K-TR sealed test (100 rows)
    gr = load_jsonl(gsm_path)[:gsm_limit]
    g_gen = _gen_batch(model, tok, gr, batch_size=10, max_new_tokens=384)
    g_ok = sum(score_gsm(txt, r["gold_answer"]) for r, _, _, txt in g_gen)
    report["gsm8k_tr_100"] = {
        "n": len(g_gen),
        "exact_match": round(g_ok / len(g_gen), 4),
        "correct": g_ok,
        "eos_rate": round(sum(s for _, s, _, _ in g_gen) / len(g_gen), 4),
        "avg_tokens": round(sum(l for _, _, l, _ in g_gen) / len(g_gen), 1),
    }

    # 3. Textile combined_val (83 NLL + 24 gen)
    tr = load_jsonl(textile_path)
    t_nll = _nll_stats(model, tok, tr)
    v8_r = [r for r in tr if not str(r.get("origin", "")).startswith("textile540")]
    t5_r = [r for r in tr if str(r.get("origin", "")).startswith("textile540")]
    t_sub = v8_r[:8] + t5_r[:16]
    t_gen = _gen_batch(model, tok, t_sub, batch_size=8, max_new_tokens=512)
    t_preds = []
    non_miss_asks, non_miss_tot = 0, 0
    for r, s, l, txt in t_gen:
        lw = tr_low(txt)
        asks = any(k in lw for k in ("kayıt yok", "alanı eksik", "eksik olduğu için", "paylaş", "belirtilmemiş", "kesin karar verilemez"))
        if str(r.get("origin", "")).startswith("textile540") and r.get("state") not in ("missing", "conflict"):
            non_miss_tot += 1
            non_miss_asks += int(asks)
        t_preds.append({"id": r.get("id"), "state": r.get("state"), "eos": s, "tokens": l, "prediction": txt[:1000]})
    (eval_dir / f"{tag}_textile_preds.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in t_preds) + "\n", encoding="utf-8")
    report["textile_val"] = {
        "nll": t_nll,
        "eos_rate": round(sum(s for _, s, _, _ in t_gen) / len(t_gen), 4),
        "avg_tokens": round(sum(l for _, _, l, _ in t_gen) / len(t_gen), 1),
        "over_ask_non_miss": f"{non_miss_asks}/{non_miss_tot}",
    }

    # 4 & 5. VG val_id & val_ood
    for name, path in [("vg_val_id", vg_id_path), ("vg_val_ood", vg_ood_path)]:
        vr = load_jsonl(path)[:vg_limit]
        v_gen = _gen_batch(model, tok, vr, batch_size=10, max_new_tokens=320)
        scs = [score_vg(r, txt, s) for r, s, _, txt in v_gen]
        comp = [sc for (r, _, _, _), sc in zip(v_gen, scs) if r["state"] not in ("missing", "conflict")]
        miss = [sc for (r, _, _, _), sc in zip(v_gen, scs) if r["state"] == "missing"]
        conf = [sc for (r, _, _, _), sc in zip(v_gen, scs) if r["state"] == "conflict"]
        report[name] = {
            "n": len(scs),
            "avg_reward": round(sum(x["reward"] for x in scs) / len(scs), 4),
            "numeric_acc_comp": round(sum(x["r_num"] for x in comp) / max(len(comp), 1), 4),
            "over_ask_rate": round(sum(x["over_ask"] for x in comp) / max(len(comp), 1), 4),
            "missing_ask_rate": round(sum(x["r_ep"] for x in miss) / max(len(miss), 1), 4) if miss else None,
            "conflict_flag_rate": round(sum(x["r_ep"] for x in conf) / max(len(conf), 1), 4) if conf else None,
            "eos_rate": round(sum(x["eos"] for x in scs) / len(scs), 4),
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    (eval_dir / f"{tag}_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"EVAL_SUMMARY [{tag}]: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return report
