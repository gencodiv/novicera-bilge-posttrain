#!/usr/bin/env python3
"""Portable zero-GPU unit tests for VG01–VG40 Decimal-verified generators & GRPO reward."""
import json, subprocess, sys
from pathlib import Path

GEN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GEN_DIR))
import verified_gen as vg


def test_vg01_to_vg20_and_ood_disjointness(tmp_path: Path):
    m = vg.generate_dataset(tmp_path / "v1", seeds_per_family=20, seed=20261221)
    assert m["leak_stats"]["mismatch"] == 0
    assert m["leak_stats"]["locked_exact"] == 0
    assert m["counts"]["train"] > 0 and m["counts"]["val_ood"] > 0 and m["counts"]["test_ood"] > 0

    rows = [json.loads(l) for l in (tmp_path / "v1" / "vg_train.jsonl").open(encoding="utf-8")]
    train_fams = {r["family"] for r in rows}
    assert train_fams.isdisjoint(vg.VAL_OOD_FAMILIES)
    assert train_fams.isdisjoint(vg.TEST_OOD_FAMILIES)
    for r in rows[:40]:
        sc = vg.score_grpo_reward(r, r["messages"][1]["content"], eos_stopped=True)
        assert sc["reward"] >= 0.999, (r["id"], sc)


def test_vg21_to_vg40_cli(tmp_path: Path):
    out = tmp_path / "ext"
    cp = subprocess.run(
        [sys.executable, str(GEN_DIR / "verified_gen_ext.py"), "--out-dir", str(out), "--seeds-per-family", "12"],
        capture_output=True, text=True, check=True,
    )
    manifest = json.loads(cp.stdout)
    assert manifest["families"] == 20
    assert manifest["counts"]["mismatch"] == 0
    assert manifest["counts"]["train"] > 0 and manifest["counts"]["val"] > 0
