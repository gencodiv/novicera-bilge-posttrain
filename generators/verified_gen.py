#!/usr/bin/env python3
"""Python/Decimal-verified Turkish textile & industrial reasoning generator (VG01-VG20).

Strict rules:
  - Pure decimal.Decimal arithmetic (prec=34, ROUND_HALF_UP; NO float math).
  - Every solvable row passes BOTH primary algebra AND independent alternate check.
  - Zero internal tool jargon, zero rigid boilerplate ("1) Varsayım", "Düşünce adımları:", "[hesap]").
  - Balanced 6 epistemic states (75% computable / 25% missing+conflict) to kill over-asking.
  - Strict leak guard against eval_holdout.jsonl + hash-only in-memory check against sealed_holdout.jsonl
    (sealed holdout content is NEVER printed, logged, or copied).
  - Exports score_grpo_reward(row, pred_text, eos_stopped) for Stage 3 GRPO/RLVR.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP, getcontext
from pathlib import Path
from typing import Callable

getcontext().prec = 34

VAL_PATH = Path("data/eval_holdout.jsonl")
LOCKED_PATH = Path("data/sealed_holdout.jsonl")

BANNED_BOILERPLATE = (
    "1) varsayım",
    "düşünce adımları:",
    "[hesap]",
    "[değer]",
)

STATE_WEIGHTS = [
    ("normal", 30),
    ("boundary", 15),
    ("irrelevant_change", 20),
    ("invalid_version", 10),
    ("missing", 15),
    ("conflict", 10),
]

DISTRACTORS = [
    ("dosya kapağı rengi", "mavi", "yeşil"),
    ("klasör raf kodu", "B-14", "C-08"),
    ("rapor yazı tipi", "düz liste", "tablo"),
    ("toplantı odası", "Kat 2", "Kat 4"),
    ("arşiv etiketi", "2026-Q3", "2026-Q4"),
]

# Fixed family split for OOD family eval (14 train / 3 val_ood / 3 test_ood)
VAL_OOD_FAMILIES = {"VG07", "VG13", "VG19"}
TEST_OOD_FAMILIES = {"VG04", "VG11", "VG17"}


def D(x: int | str | Decimal) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def fmt_tr(val: Decimal, places: int = 2) -> str:
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    r = val.quantize(q, rounding=ROUND_HALF_UP)
    s = f"{r:,.{places}f}"
    # Swap US separators to TR (1,234.56 -> 1.234,56)
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def ceil_d(val: Decimal) -> Decimal:
    return val.to_integral_value(rounding=ROUND_CEILING)


def assert_close(a: Decimal, b: Decimal, tol: Decimal = Decimal("1e-10"), label: str = "") -> None:
    if abs(a - b) > tol:
        raise ValueError(f"verifier_mismatch[{label}]: primary={a} alt={b} diff={abs(a-b)}")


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


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class Case:
    family: str
    domain: str
    topic: str
    title: str
    params_text: list[tuple[str, str]]  # (field_label, formatted_value)
    missing_field: str
    conflict_field: str
    conflict_alt_val: str
    numeric_answer: Decimal
    unit: str
    places: int
    decision_label: str  # e.g. "koşul sağlanıyor" / "koşul sağlanmıyor"
    boundary_text: str
    formula_note: str
    reasoning_variants: list[str]
    conflict_answer: str
    version_note: str
    expected_ok: bool


def _pick_state(rng: random.Random) -> str:
    total = sum(w for _, w in STATE_WEIGHTS)
    r = rng.randrange(total)
    acc = 0
    for st, w in STATE_WEIGHTS:
        acc += w
        if r < acc:
            return st
    return "normal"


def _build_vg01(rng: random.Random, boundary: bool) -> Case:
    # Shrinkage compensation: L_cut = L_final / (1 - s)
    s_pct = D(rng.choice([4, 5, 6, 8, 10, 12]))
    s = s_pct / D(100)
    k = D(rng.choice([6, 7, 8, 9, 10, 11]))
    l_final = k * D(10) * (D(1) - s)  # Exact terminating L_cut = k*10!
    l_cut = l_final / (D(1) - s)
    # Alt check: round-trip
    assert_close(l_cut * (D(1) - s), l_final, label="VG01")
    limit = l_cut if boundary else l_cut + D(rng.choice([-4, -2, 2, 4, 6]))
    wrong_naive = l_final * (D(1) + s)
    ok = l_cut <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    diff = limit - l_cut
    lf_s, sp_s, lc_s, lm_s, wn_s = fmt_tr(l_final, 1), fmt_tr(s_pct, 0), fmt_tr(l_cut, 2), fmt_tr(limit, 2), fmt_tr(wrong_naive, 2)
    btxt = f"Kesim boyu tam sınırda ({lc_s} cm = {lm_s} cm); üst limit aşılmadığı için kesime uygundur."
    return Case(
        family="VG01", domain="03/04", topic="Çekme telafisi kesim boyu",
        title="Yıkama sonrası çekme telafisi kontrolü",
        params_text=[("Bitmiş hedef boy", f"{lf_s} cm"), ("Boy çekmesi", f"%{sp_s}"), ("Maksimum kesim boyu sınırı", f"{lm_s} cm")],
        missing_field="Boy çekmesi", conflict_field="Boy çekmesi", conflict_alt_val=f"%{fmt_tr(s_pct + D(2), 0)}",
        numeric_answer=l_cut, unit="cm", places=2, decision_label=dec, boundary_text=btxt,
        formula_note="L_kesim = L_hedef / (1 − çekme)",
        reasoning_variants=[
            f"Yıkama çekmesi bitmiş boya eklenerek değil kesim boyundan oran düşülerek geri alınır. Bu yüzden {lf_s} / (1 − {fmt_tr(s, 2)}) = {lc_s} cm kesim boyu gerekir ({lf_s} × (1 + {fmt_tr(s, 2)}) = {wn_s} cm eksik hesap verir). Sınır {lm_s} cm olduğu için fark {fmt_tr(abs(diff), 2)} cm; sonuç olarak {dec}.",
            f"Doğru kesim boyu {lc_s} cm çıkar ve {lm_s} cm sınırı karşısında {dec}. Hesap {lf_s} ÷ (1 − {fmt_tr(s, 2)}) = {lc_s} cm şeklindedir; sağlaması {lc_s} × {fmt_tr(D(1) - s, 2)} = {lf_s} cm.",
            f"Ters orantı mantığıyla {lc_s} cm kesildiğinde %{sp_s} çekme sonrası tam {lf_s} cm kalır. {lm_s} cm limiti nedeniyle {dec}.",
        ],
        conflict_answer=f"Boy çekmesi için aynı yetkide %{sp_s} ve %{fmt_tr(s_pct + D(2), 0)} kayıtları çelişiyor. %{sp_s} ile kesim boyu {lc_s} cm, diğer kayıtla daha yüksek çıkar; tek kesim boyu onaylanmadan önce hangisinin geçerli olduğu doğrulanmalıdır.",
        version_note="Taslak reçetedeki eski çekme notu yerine onaylı laboratuvar ölçümü esas alınır.",
        expected_ok=ok,
    )


def _build_vg02(rng: random.Random, boundary: bool) -> Case:
    # Waste net -> gross: gross = net / (1 - f)
    net = D(rng.choice([90, 120, 180, 270, 360, 450, 540]))
    f_pct = D(rng.choice([5, 10, 12, 15, 20]))
    f = f_pct / D(100)
    gross = net / (D(1) - f)
    assert_close(gross * (D(1) - f), net, label="VG02")
    already_incl = (not boundary) and rng.random() < 0.3
    ans = net if already_incl else gross
    limit = ans if boundary else ans + D(rng.choice([-25, -10, 15, 30, 50]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    n_s, fp_s, a_s, l_s = fmt_tr(net, 1), fmt_tr(f_pct, 0), fmt_tr(ans, 2), fmt_tr(limit, 2)
    flag_txt = "Fire dahil (brüt verilmiş)" if already_incl else "Net ihtiyaç (fire hariç)"
    if already_incl:
        rvs = [
            f"Verilen {n_s} m sarf zaten fire dahil olduğu için yeniden fire bölmesi yapılmaz; çift sayımı önlemek adına ihtiyaç {a_s} m kalır. Depo sınırı {l_s} m olduğundan {dec}.",
            f"İhtiyaç doğrudan {a_s} m olarak alınır çünkü fire %{fp_s} zaten dahil edilmiş durumda. {l_s} m tavanı karşısında {dec}.",
        ]
    else:
        rvs = [
            f"Kesim firesi %{fp_s} brüt kumaştan düştüğünden net {n_s} m elde etmek için {n_s} / (1 − {fmt_tr(f, 2)}) = {a_s} m brüt gerekir. Sağlaması: {a_s} × {fmt_tr(D(1) - f, 2)} = {n_s} m. Stok sınırı {l_s} m olduğu için {dec}.",
            f"Gerekli brüt kumaş {a_s} m'dir ({n_s} ÷ {fmt_tr(D(1) - f, 2)}). Üst limit {l_s} m olduğundan {dec}.",
        ]
    return Case(
        family="VG02", domain="09", topic="Fire dahil brüt kumaş hesabı",
        title="Net ihtiyaçtan fireli brüt kumaş kontrolü",
        params_text=[("Kumaş ihtiyacı", f"{n_s} m"), ("Kayıt türü", flag_txt), ("Fire oranı", f"%{fp_s}"), ("Ayrılan rulo stoku", f"{l_s} m")],
        missing_field="Fire oranı", conflict_field="Fire oranı", conflict_alt_val=f"%{fmt_tr(f_pct + D(5), 0)}",
        numeric_answer=ans, unit="m", places=2, decision_label=dec,
        boundary_text=f"Hesaplanan ihtiyaç tam stok sınırında ({a_s} m = {l_s} m); tam karşılandığı için yeterlidir.",
        formula_note="brüt = net / (1 − fire)",
        reasoning_variants=rvs,
        conflict_answer=f"Fire oranı için %{fp_s} ve %{fmt_tr(f_pct + D(5), 0)} değerleri çelişiyor; net/brüt siparişi kapatmadan önce geçerli fire kaydı netleştirilmelidir.",
        version_note="Eski taslak fire oranı yerine onaylı kesimhane reçetesi geçerlidir.",
        expected_ok=ok,
    )


def _build_vg03(rng: random.Random, boundary: bool) -> Case:
    # Tex = 1000 * g / m; Nm = 1000 / Tex; Ne = 590.54 / Tex; Denier = 9 * Tex
    mode = rng.choice(["tex_from_gm", "ne_from_tex", "den_from_tex"])
    if mode == "tex_from_gm":
        length_m = D(rng.choice([100, 200, 250, 500, 1000]))
        mass_g = D(rng.choice([2, 3, 4, 5, 6, 8, 10]))
        ans = D(1000) * mass_g / length_m
        assert_close(ans * length_m / D(1000), mass_g, label="VG03_tex")
        unit = "tex"
        limit = ans if boundary else ans + D(rng.choice([-4, 4, 8]))
        ok = ans <= limit
        dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
        params = [("Numune uzunluğu", f"{fmt_tr(length_m, 0)} m"), ("Numune kütlesi", f"{fmt_tr(mass_g, 1)} g"), ("Maksimum numara sınırı", f"{fmt_tr(limit, 2)} tex")]
        missing_f, conf_f, conf_alt = "Numune kütlesi", "Numune kütlesi", f"{fmt_tr(mass_g + D(1), 1)} g"
        rvs = [
            f"Tex, 1.000 metre ipliğin gram cinsinden kütlesidir. {fmt_tr(length_m, 0)} m numune {fmt_tr(mass_g, 1)} g geldiğine göre tex = 1.000 × {fmt_tr(mass_g, 1)} / {fmt_tr(length_m, 0)} = {fmt_tr(ans, 2)} tex bulunur (doğrudan g/m alınmaz). Sınır {fmt_tr(limit, 2)} tex olduğundan {dec}.",
            f"Doğrusal kütle {fmt_tr(ans, 2)} tex olarak hesaplanır ({fmt_tr(mass_g, 1)} g / {fmt_tr(length_m, 0)} m × 1.000). Üst sınır {fmt_tr(limit, 2)} tex karşısında {dec}.",
        ]
        fnote = "tex = 1000 × kütle(g) / uzunluk(m)"
    elif mode == "ne_from_tex":
        tex = D(rng.choice([15, 20, 25, 30, 40, 50]))
        ans = D("590.54") / tex
        assert_close(D("590.54") / ans, tex, label="VG03_ne")
        unit = "Ne"
        limit = ans if boundary else ans + D(rng.choice([-5, 5, 10]))
        ok = ans >= limit
        dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
        params = [("İplik doğrusal kütlesi", f"{fmt_tr(tex, 0)} tex"), ("Minimum incelik sınırı", f"{fmt_tr(limit, 2)} Ne")]
        missing_f, conf_f, conf_alt = "İplik doğrusal kütlesi", "İplik doğrusal kütlesi", f"{fmt_tr(tex + D(5), 0)} tex"
        rvs = [
            f"Pamuk numarası Ne ile tex ters orantılıdır: Ne = 590,54 / tex. Buna göre 590,54 / {fmt_tr(tex, 0)} = {fmt_tr(ans, 2)} Ne çıkar. Sağlaması: 590,54 / {fmt_tr(ans, 2)} = {fmt_tr(tex, 0)} tex. Alt sınır {fmt_tr(limit, 2)} Ne olduğu için {dec}.",
            f"İplik inceliği {fmt_tr(ans, 2)} Ne değerindedir (590,54 ÷ {fmt_tr(tex, 0)}). En az {fmt_tr(limit, 2)} Ne şartına göre {dec}.",
        ]
        fnote = "Ne = 590,54 / tex"
    else:
        tex = D(rng.choice([12, 16, 20, 30, 40, 50]))
        ans = D(9) * tex
        assert_close(ans / D(9), tex, label="VG03_den")
        unit = "denye"
        limit = ans if boundary else ans + D(rng.choice([-40, 40, 80]))
        ok = ans <= limit
        dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
        params = [("İplik doğrusal kütlesi", f"{fmt_tr(tex, 0)} tex"), ("Maksimum denye sınırı", f"{fmt_tr(limit, 0)} denye")]
        missing_f, conf_f, conf_alt = "İplik doğrusal kütlesi", "İplik doğrusal kütlesi", f"{fmt_tr(tex + D(4), 0)} tex"
        rvs = [
            f"Denye 9.000 m, tex ise 1.000 m uzunluğun gram kütlesi olduğundan denye = 9 × tex. Yani 9 × {fmt_tr(tex, 0)} = {fmt_tr(ans, 0)} denye bulunur. Limit {fmt_tr(limit, 0)} denye olduğundan {dec}.",
            f"Sonuç {fmt_tr(ans, 0)} denyedir ({fmt_tr(tex, 0)} × 9). {fmt_tr(limit, 0)} denye sınırına göre {dec}.",
        ]
        fnote = "denye = 9 × tex"
    return Case(
        family="VG03", domain="05", topic="İplik numarası dönüşümü",
        title="İplik numarası ve birim dönüşüm kontrolü",
        params_text=params, missing_field=missing_f, conflict_field=conf_f, conflict_alt_val=conf_alt,
        numeric_answer=ans, unit=unit, places=2 if unit != "denye" else 0, decision_label=dec,
        boundary_text=f"Hesaplanan numara tam eşik değerindedir ({fmt_tr(ans, 2 if unit != 'denye' else 0)} {unit}).",
        formula_note=fnote, reasoning_variants=rvs,
        conflict_answer=f"{conf_f} için iki farklı değer çelişiyor; dönüşümü kesinleştirmek için laboratuvarda onaylı değer seçilmelidir.",
        version_note="Eski taslak iplik föyü yerine onaylı güncel teknik kart kullanılmıştır.",
        expected_ok=ok,
    )


def _build_vg04(rng: random.Random, boundary: bool) -> Case:
    # Yarn diameter scaling: d2 = d1 * sqrt(tex2 / tex1)
    tex1, tex2, ratio = rng.choice([(16, 64, 2), (16, 36, D("1.5")), (20, 80, 2), (25, 100, 2), (16, 100, D("2.5"))])
    d1 = D(rng.choice(["0.12", "0.14", "0.15", "0.16", "0.18", "0.20"]))
    t1, t2 = D(tex1), D(tex2)
    ans = d1 * (t2 / t1).sqrt()
    assert_close((ans / d1) ** 2, t2 / t1, label="VG04")
    limit = ans if boundary else ans + D(rng.choice(["-0.05", "0.05", "0.10"]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG04", domain="05", topic="Tex ve iplik çapı ölçekleme",
        title="İplik doğrusal kütlesinden tahmini çap hesabı",
        params_text=[("Referans iplik", f"{tex1} tex"), ("Referans çap", f"{fmt_tr(d1, 2)} mm"), ("Yeni iplik", f"{tex2} tex"), ("İğne gözü çap sınırı", f"{fmt_tr(limit, 3)} mm")],
        missing_field="Referans çap", conflict_field="Yeni iplik", conflict_alt_val=f"{tex2 + 12} tex",
        numeric_answer=ans, unit="mm", places=3, decision_label=dec,
        boundary_text=f"Yeni çap tam sınırda ({fmt_tr(ans, 3)} mm = {fmt_tr(limit, 3)} mm).",
        formula_note="d2 = d1 × √(tex2 / tex1)",
        reasoning_variants=[
            f"Lif yoğunluğu ve paketleme katsayısı sabitken tex kesit alanıyla, yani çapın karesiyle orantılıdır. Bu yüzden çap doğrusal değil karekök oranında büyür: {fmt_tr(d1, 2)} × √({tex2}/{tex1}) = {fmt_tr(d1, 2)} × {fmt_tr(D(ratio), 2)} = {fmt_tr(ans, 3)} mm. Sınır {fmt_tr(limit, 3)} mm olduğundan {dec}.",
            f"Tahmini yeni iplik çapı {fmt_tr(ans, 3)} mm'dir; sağlama olarak ({fmt_tr(ans, 3)}/{fmt_tr(d1, 2)})² = {fmt_tr((ans/d1)**2, 2)} = {tex2}/{tex1}. {fmt_tr(limit, 3)} mm sınırı nedeniyle {dec}.",
        ],
        conflict_answer=f"Yeni iplik numarası {tex2} tex ve {tex2+12} tex olarak çelişiyor; iğne uyumu için doğru numara onaylanmalıdır.",
        version_note="Taslak iplik tablosu yerine onaylı büküm-kesit föyü kullanıldı.",
        expected_ok=ok,
    )


def _build_vg05(rng: random.Random, boundary: bool) -> Case:
    # GSM to kg: kg = GSM * width_m * length_m / 1000
    gsm = D(rng.choice([160, 180, 220, 240, 280, 320, 420]))
    width_cm = D(rng.choice([140, 150, 160, 180]))
    width_m = width_cm / D(100)
    length_m = D(rng.choice([10, 25, 40, 50, 80, 100]))
    kg = gsm * width_m * length_m / D(1000)
    assert_close(kg * D(1000) / (gsm * width_m), length_m, label="VG05")
    limit = kg if boundary else kg + D(rng.choice([-3, 3, 5, 10]))
    ok = kg <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG05", domain="05/09", topic="Kumaş gramajı (GSM) ve ağırlık hesabı",
        title="Rulo metrajından toplam kumaş ağırlığı kontrolü",
        params_text=[("Kumaş gramajı", f"{fmt_tr(gsm, 0)} g/m²"), ("Faydalı en", f"{fmt_tr(width_cm, 0)} cm"), ("Metraj", f"{fmt_tr(length_m, 0)} m"), ("Taşıma sınırı", f"{fmt_tr(limit, 2)} kg")],
        missing_field="Faydalı en", conflict_field="Kumaş gramajı", conflict_alt_val=f"{fmt_tr(gsm + D(20), 0)} g/m²",
        numeric_answer=kg, unit="kg", places=2, decision_label=dec,
        boundary_text=f"Rulo ağırlığı tam taşıma sınırında ({fmt_tr(kg, 2)} kg = {fmt_tr(limit, 2)} kg).",
        formula_note="kg = GSM × en(m) × boy(m) / 1000",
        reasoning_variants=[
            f"Önce en cm'den metreye çevrilir ({fmt_tr(width_m, 2)} m). Toplam kütle {fmt_tr(gsm, 0)} × {fmt_tr(width_m, 2)} × {fmt_tr(length_m, 0)} ÷ 1.000 = {fmt_tr(kg, 2)} kg bulunur. Limit {fmt_tr(limit, 2)} kg olduğundan {dec}.",
            f"Metrede {fmt_tr(gsm * width_m / D(1000), 3)} kg gelen kumaşın {fmt_tr(length_m, 0)} metresi {fmt_tr(kg, 2)} kg eder; {fmt_tr(limit, 2)} kg eşiği için {dec}.",
        ],
        conflict_answer=f"Gramaj için {fmt_tr(gsm, 0)} g/m² ve {fmt_tr(gsm+D(20), 0)} g/m² kayıtları çelişiyor; kesin kg için onaylı test raporu gerekir.",
        version_note="Eski numune kartela gramajı yerine onaylı lot gramajı esas alındı.",
        expected_ok=ok,
    )


def _build_vg06(rng: random.Random, boundary: bool) -> Case:
    # Marker efficiency: cons_per_pc = area_m2 / (eff * width_m)
    area = D(rng.choice(["1.20", "1.35", "1.50", "1.62", "1.80"]))
    eff_pct = D(rng.choice([75, 80, 82, 85, 90]))
    eff = eff_pct / D(100)
    width_m = D(rng.choice(["1.40", "1.50", "1.60"]))
    ans = area / (eff * width_m)
    assert_close(ans * width_m * eff, area, label="VG06")
    limit = ans if boundary else ans + D(rng.choice(["-0.15", "0.15", "0.25"]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG06", domain="09", topic="Pastal verimi ve adet başı sarf",
        title="Pastal veriminden adet başı kumaş sarfı",
        params_text=[("Net kalıp alanı", f"{fmt_tr(area, 2)} m²/adet"), ("Pastal verimi", f"%{fmt_tr(eff_pct, 0)}"), ("Kumaş eni", f"{fmt_tr(width_m, 2)} m"), ("Bütçe sarf sınırı", f"{fmt_tr(limit, 3)} m/adet")],
        missing_field="Pastal verimi", conflict_field="Pastal verimi", conflict_alt_val=f"%{fmt_tr(eff_pct - D(5), 0)}",
        numeric_answer=ans, unit="m/adet", places=3, decision_label=dec,
        boundary_text=f"Adet başı sarf tam bütçe sınırında ({fmt_tr(ans, 3)} m/adet = {fmt_tr(limit, 3)} m/adet).",
        formula_note="sarf = alan / (verim × en)",
        reasoning_variants=[
            f"Pastal verimi %{fmt_tr(eff_pct, 0)} olduğunda gereken brüt alan {fmt_tr(area, 2)} / {fmt_tr(eff, 2)} m² olur. Bunu {fmt_tr(width_m, 2)} m ene bölünce adet başı sarf {fmt_tr(ans, 3)} m bulunur. Sınır {fmt_tr(limit, 3)} m olduğundan {dec}.",
            f"Sağlaması: {fmt_tr(ans, 3)} × {fmt_tr(width_m, 2)} × {fmt_tr(eff, 2)} = {fmt_tr(area, 2)} m². {fmt_tr(limit, 3)} m/adet hedefi için {dec}.",
        ],
        conflict_answer=f"Pastal verimi iki farklı raporda %{fmt_tr(eff_pct, 0)} ve %{fmt_tr(eff_pct-D(5), 0)} görünüyor; sarf onayı öncesi hangisinin güncel olduğu doğrulanmalıdır.",
        version_note="Taslak çizim verimi yerine onaylı kesim pastal çıktısı kullanılmıştır.",
        expected_ok=ok,
    )


def _build_vg07(rng: random.Random, boundary: bool) -> Case:
    # Pattern/plaid repeat: rounded = ceil(len_cm / repeat_cm) * repeat_cm
    len_cm = D(rng.choice([125, 134, 146, 155, 168, 173]))
    rep = D(rng.choice([4, 6, 8, 10, 12]))
    n_rep = ceil_d(len_cm / rep)
    ans = n_rep * rep
    assert (n_rep - 1) * rep < len_cm <= ans
    extra = ans - len_cm
    limit = ans if boundary else ans + D(rng.choice([-6, 6, 12]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG07", domain="09", topic="Ekose ve desen raport sarf artışı",
        title="Raportlu kumaşta desen eşleştirme boyu",
        params_text=[("Düz kesim boyu", f"{fmt_tr(len_cm, 0)} cm"), ("Desen raport adımı", f"{fmt_tr(rep, 0)} cm"), ("Maksimum kalıp boyu sınırı", f"{fmt_tr(limit, 0)} cm")],
        missing_field="Desen raport adımı", conflict_field="Desen raport adımı", conflict_alt_val=f"{fmt_tr(rep + D(2), 0)} cm",
        numeric_answer=ans, unit="cm", places=0, decision_label=dec,
        boundary_text=f"Raportlu boy tam sınırda ({fmt_tr(ans, 0)} cm = {fmt_tr(limit, 0)} cm).",
        formula_note="boy_raport = tavan(boy / raport) × raport",
        reasoning_variants=[
            f"Desen eşleşmesi için boy bir üst raport katına yuvarlanır: tavan({fmt_tr(len_cm, 0)} / {fmt_tr(rep, 0)}) = {fmt_tr(n_rep, 0)} raport, yani {fmt_tr(ans, 0)} cm ({fmt_tr(extra, 0)} cm ek sarf). Sınır {fmt_tr(limit, 0)} cm olduğundan {dec}.",
            f"{fmt_tr(rep, 0)} cm adımda {fmt_tr(len_cm, 0)} cm boy {fmt_tr(ans, 0)} cm'ye oturur. {fmt_tr(limit, 0)} cm limitine göre {dec}.",
        ],
        conflict_answer=f"Raport adımı {fmt_tr(rep, 0)} cm ve {fmt_tr(rep+D(2), 0)} cm olarak çelişiyor; desen eşleştirme boyu kesinleştirilemez.",
        version_note="Eski baskı taslağı yerine onaylı fiziksel kumaş raport ölçümü esas alındı.",
        expected_ok=ok,
    )


def _build_vg08(rng: random.Random, boundary: bool) -> Case:
    # BOM spare + carton ceiling
    order = D(rng.choice([350, 480, 620, 750, 920]))
    per_pc = D(rng.choice([2, 3, 4, 5]))
    spare_pct = D(rng.choice([2, 4, 5]))
    box_size = D(rng.choice([100, 120, 200, 250]))
    raw = order * per_pc / (D(1) - spare_pct / D(100))
    qty = ceil_d(raw)
    boxes = ceil_d(qty / box_size)
    assert qty - 1 < raw <= qty
    assert (boxes - 1) * box_size < qty <= boxes * box_size
    limit = boxes if boundary else boxes + D(rng.choice([-2, -1, 1, 2, 3]))
    ok = boxes <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG08", domain="07", topic="BOM yedek ve paket yuvarlama",
        title="Düğme/aksesuar kutu satın alma hesabı",
        params_text=[("Sipariş adedi", f"{fmt_tr(order, 0)} adet"), ("Ürün başı kullanım", f"{fmt_tr(per_pc, 0)} adet/ürün"), ("Fire/yedek payı", f"%{fmt_tr(spare_pct, 0)}"), ("Kutu içi miktar", f"{fmt_tr(box_size, 0)} adet/kutu"), ("Maksimum kutu sınırı", f"{fmt_tr(limit, 0)} kutu")],
        missing_field="Kutu içi miktar", conflict_field="Kutu içi miktar", conflict_alt_val=f"{fmt_tr(box_size + D(50), 0)} adet/kutu",
        numeric_answer=boxes, unit="kutu", places=0, decision_label=dec,
        boundary_text=f"Tam {fmt_tr(boxes, 0)} kutu gerekiyor ve bu değer sınırla eşit ({fmt_tr(limit, 0)} kutu).",
        formula_note="kutu = tavan(tavan(sipariş × kullanım / (1 − yedek)) / kutu_içi)",
        reasoning_variants=[
            f"Net aksesuar ihtiyacı {fmt_tr(order*per_pc, 0)} adettir. %{fmt_tr(spare_pct, 0)} pay sonrası brüt ihtiyaç {fmt_tr(raw, 2)} → yukarı yuvarlanarak {fmt_tr(qty, 0)} adet olur. Kısmi kutu alınmadığı için tavan({fmt_tr(qty, 0)} / {fmt_tr(box_size, 0)}) = {fmt_tr(boxes, 0)} kutu gerekir. Sınır {fmt_tr(limit, 0)} kutu olduğundan {dec}.",
            f"Sağlamada {fmt_tr(boxes-1, 0)} kutu {fmt_tr((boxes-1)*box_size, 0)} adetle yetersiz kalır, {fmt_tr(boxes, 0)} kutu {fmt_tr(boxes*box_size, 0)} adet sağlar. {fmt_tr(limit, 0)} kutu limiti için {dec}.",
        ],
        conflict_answer=f"Kutu içi adet {fmt_tr(box_size, 0)} ve {fmt_tr(box_size+D(50), 0)} olarak çelişiyor; sipariş kutu sayısı tedarikçi teyidiyle netleşmelidir.",
        version_note="Eski BOM taslağı yerine onaylı aksesuar paket kartı kullanıldı.",
        expected_ok=ok,
    )


def _build_vg09(rng: random.Random, boundary: bool) -> Case:
    # AQL acceptance decision (parameters MUST be given; never invent table!)
    n_sample = rng.choice([80, 125, 200, 315])
    ac = rng.choice([3, 5, 7, 10])
    re_val = ac + 1
    defects = ac if boundary else rng.choice([max(0, ac - 2), ac - 1, ac + 1, ac + 3])
    ok = defects <= ac
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG09", domain="15", topic="AQL kabul-red kararı",
        title="Verilen Ac/Re sınırıyla parti kabul kontrolü",
        params_text=[("Örneklem büyüklüğü", f"{n_sample} adet"), ("Kabul sayısı (Ac)", f"{ac}"), ("Red sayısı (Re)", f"{re_val}"), ("Bulunan kusur", f"{defects} adet")],
        missing_field="Kabul sayısı (Ac)", conflict_field="Kabul sayısı (Ac)", conflict_alt_val=f"{ac + 2}",
        numeric_answer=D(defects), unit="kusur", places=0, decision_label=dec,
        boundary_text=f"Kusur sayısı tam kabul sınırında ({defects} = Ac {ac}); kabul kuralı kusur ≤ Ac olduğu için parti kabul edilir.",
        formula_note="kabul ⇔ kusur ≤ Ac",
        reasoning_variants=[
            f"Verilen kontrol planında Ac={ac} ve Re={re_val} olduğundan {defects} kusur {'sınırın altında/eşit olduğu için kabul edilir' if ok else 'Re eşiğini bulduğu/aştığı için reddedilir'}; dolayısıyla {dec}.",
            f"Dışarıdan tablo uydurulmadan doğrudan kayıttaki Ac={ac} değeriyle kıyaslanır: {defects} {'≤' if ok else '>'} {ac}, sonuç {dec}.",
        ],
        conflict_answer=f"Aynı yetkide Ac={ac} ve Ac={ac+2} değerleri çelişiyor; parti kararı için onaylı kalite planı doğrulanmalıdır.",
        version_note="Taslak iç kontrol notu yerine müşteri onaylı kabul planı esas alındı.",
        expected_ok=ok,
    )


def _build_vg10(rng: random.Random, boundary: bool) -> Case:
    # Skip-lot consecutive accepted lots rule
    k_req = rng.choice([5, 8, 10])
    streak = k_req if boundary else rng.choice([max(1, k_req - 3), k_req - 1, k_req + 2, k_req + 4])
    ok = streak >= k_req
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG10", domain="15", topic="Atlamalı parti örneklemesi kuralı",
        title="Kesintisiz kabul serisi ile atlamalı kontrol uygunluğu",
        params_text=[("Gerekli ardışık kabul partisi", f"{k_req} parti"), ("Mevcut kesintisiz kabul serisi", f"{streak} parti")],
        missing_field="Gerekli ardışık kabul partisi", conflict_field="Mevcut kesintisiz kabul serisi", conflict_alt_val=f"{max(1, streak - 2)} parti",
        numeric_answer=D(streak), unit="parti", places=0, decision_label=dec,
        boundary_text=f"Ardışık kabul sayısı tam geçiş eşiğinde ({streak} = {k_req} parti); kural sağlandığı için atlamalı örnekleme uygundur.",
        formula_note="uygun ⇔ ardışık_kabul ≥ k",
        reasoning_variants=[
            f"Atlamalı örnekleme için ardışık {k_req} partinin kesintisiz kabul edilmesi gerekir. Mevcut seri {streak} parti olduğundan {dec}.",
            f"Son reddedilen partiden sonra {streak} kesintisiz kabul alındı; {k_req} eşiğiyle karşılaştırıldığında {dec}.",
        ],
        conflict_answer=f"Ardışık kabul serisi iki kayıtta {streak} ve {max(1, streak-2)} parti olarak çelişiyor; geri dönüş veya atlama kararı öncesi parti defteri doğrulanmalıdır.",
        version_note="Eski çeyrek kuralı yerine onaylı güncel örnekleme prosedürü uygulandı.",
        expected_ok=ok,
    )


def _build_vg11(rng: random.Random, boundary: bool) -> Case:
    # CIE76 ΔE = sqrt(dL^2 + da^2 + db^2)
    dl, da, db, expected = rng.choice([(1, 2, 2, 3), (0, 3, 4, 5), (2, 3, 6, 7), (1, 4, 8, 9), (2, 6, 9, 11)])
    dl_d, da_d, db_d = D(dl) / D(2), D(da) / D(2), D(db) / D(2)
    ans = (dl_d**2 + da_d**2 + db_d**2).sqrt()
    assert_close(ans**2, dl_d**2 + da_d**2 + db_d**2, label="VG11")
    limit = ans if boundary else ans + D(rng.choice(["-0.5", "0.5", "1.0"]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG11", domain="06", topic="CIE76 ΔE renk farkı hesabı",
        title="CIE76 renk farkı ve tolerans kontrolü",
        params_text=[("ΔL*", f"{fmt_tr(dl_d, 1)}"), ("Δa*", f"{fmt_tr(da_d, 1)}"), ("Δb*", f"{fmt_tr(db_d, 1)}"), ("CIE76 eşiği", f"{fmt_tr(limit, 2)}")],
        missing_field="Δb*", conflict_field="ΔE formülü", conflict_alt_val="CIEDE2000",
        numeric_answer=ans, unit="ΔE76", places=2, decision_label=dec,
        boundary_text=f"CIE76 renk farkı tam sınırda ({fmt_tr(ans, 2)} = {fmt_tr(limit, 2)}).",
        formula_note="ΔE76 = √(ΔL² + Δa² + Δb²)",
        reasoning_variants=[
            f"CIE76 Öklid uzaklığı √({fmt_tr(dl_d, 1)}² + {fmt_tr(da_d, 1)}² + {fmt_tr(db_d, 1)}²) = √{fmt_tr(dl_d**2+da_d**2+db_d**2, 2)} = {fmt_tr(ans, 2)} ΔE76 verir. Eşik {fmt_tr(limit, 2)} ile aynı CIE76 ölçeğinde kıyaslandığında {dec}.",
            f"Sonuç {fmt_tr(ans, 2)} ΔE76'dır; CMC veya CIEDE2000 eşikleriyle doğrudan kıyaslanmadan {fmt_tr(limit, 2)} CIE76 sınırına göre {dec}.",
        ],
        conflict_answer="Bir kayıtta CIE76 değeri, diğerinde CIEDE2000 ölçeği geçiyor; iki formül aynı ağırlıklandırmayı kullanmadığından doğrudan kıyaslanamaz, tek formülde yeniden ölçülmelidir.",
        version_note="Eski lab-dip taslak rengi yerine onaylı standart ölçüm kullanıldı.",
        expected_ok=ok,
    )


def _build_vg12(rng: random.Random, boundary: bool) -> Case:
    # Line balancing efficiency: eff = sum(SMV) / (n * bottleneck) * 100
    smvs = [D(rng.choice(["1.2", "1.5", "1.8", "2.0", "2.4"])) for _ in range(4)]
    bn = max(smvs)
    total_smv = sum(smvs)
    n = D(len(smvs))
    eff_pct = total_smv / (n * bn) * D(100)
    assert_close(eff_pct / D(100) * n * bn, total_smv, label="VG12")
    limit = eff_pct if boundary else eff_pct + D(rng.choice([-10, -5, 5, 10]))
    ok = eff_pct >= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    smv_str = ", ".join(fmt_tr(s, 1) for s in smvs)
    return Case(
        family="VG12", domain="10", topic="SMV ve hat dengeleme verimi",
        title="Dikim hattı darboğaz ve dengeleme verimi",
        params_text=[("Operasyon SMV süreleri", f"{smv_str} dk"), ("İstasyon sayısı", f"{len(smvs)}"), ("Minimum hat verimi hedefi", f"%{fmt_tr(limit, 2)}")],
        missing_field="Operasyon SMV süreleri", conflict_field="Minimum hat verimi hedefi", conflict_alt_val=f"%{fmt_tr(limit + D(5), 2)}",
        numeric_answer=eff_pct, unit="%", places=2, decision_label=dec,
        boundary_text=f"Hat dengeleme verimi tam hedefte (%{fmt_tr(eff_pct, 2)} = %{fmt_tr(limit, 2)}).",
        formula_note="verim = ΣSMV / (n × darboğaz) × 100",
        reasoning_variants=[
            f"Toplam iş yükü {fmt_tr(total_smv, 1)} dk, darboğaz (en yavaş istasyon) {fmt_tr(bn, 1)} dk'dır. {len(smvs)} istasyonla dengeleme verimi {fmt_tr(total_smv, 1)} / ({len(smvs)} × {fmt_tr(bn, 1)}) × 100 = %{fmt_tr(eff_pct, 2)} çıkar. Hedef %{fmt_tr(limit, 2)} olduğu için {dec}.",
            f"Hat verimi %{fmt_tr(eff_pct, 2)} bulunur ve en az %{fmt_tr(limit, 2)} şartına göre {dec}.",
        ],
        conflict_answer=f"Minimum hat verimi hedefi için %{fmt_tr(limit, 2)} ve %{fmt_tr(limit+D(5), 2)} çelişiyor; hat onayı öncesi geçerli hedef netleştirilmelidir.",
        version_note="Taslak iş etüdü yerine onaylı zaman ölçüm tablosu kullanılmıştır.",
        expected_ok=ok,
    )


def _build_vg13(rng: random.Random, boundary: bool) -> Case:
    # Rework capacity in minutes
    output = D(rng.choice([200, 300, 400, 500, 600]))
    rate_pct = D(rng.choice([5, 8, 10, 12, 15]))
    mins_pc = D(rng.choice([2, 3, 4, 5]))
    rework_dk = output * (rate_pct / D(100)) * mins_pc
    assert_close(rework_dk / mins_pc / output * D(100), rate_pct, label="VG13")
    avail = rework_dk if boundary else rework_dk + D(rng.choice([-40, -20, 30, 60]))
    ok = rework_dk <= avail
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG13", domain="10", topic="Yeniden işleme (rework) kapasitesi",
        title="Günlük tamir süresi ve kapasite kontrolü",
        params_text=[("Günlük çıktı", f"{fmt_tr(output, 0)} adet"), ("Tamir oranı", f"%{fmt_tr(rate_pct, 0)}"), ("Adet başı tamir süresi", f"{fmt_tr(mins_pc, 0)} dk"), ("Ayrılan tamir kapasitesi", f"{fmt_tr(avail, 0)} dk")],
        missing_field="Adet başı tamir süresi", conflict_field="Tamir oranı", conflict_alt_val=f"%{fmt_tr(rate_pct + D(4), 0)}",
        numeric_answer=rework_dk, unit="dk", places=0, decision_label=dec,
        boundary_text=f"Tamir ihtiyacı ayrılan kapasiteye tam eşit ({fmt_tr(rework_dk, 0)} dk = {fmt_tr(avail, 0)} dk).",
        formula_note="rework_dk = çıktı × oran × dk/adet",
        reasoning_variants=[
            f"Tamire ayrılan adet {fmt_tr(output * rate_pct / D(100), 1)}, toplam süre ise {fmt_tr(rework_dk, 0)} dk'dır. Ayrılan {fmt_tr(avail, 0)} dk kapasiteye göre {dec}.",
            f"Gereken rework süresi {fmt_tr(output, 0)} × {fmt_tr(rate_pct/D(100), 2)} × {fmt_tr(mins_pc, 0)} = {fmt_tr(rework_dk, 0)} dk çıkar; limit {fmt_tr(avail, 0)} dk olduğundan {dec}.",
        ],
        conflict_answer=f"Tamir oranı %{fmt_tr(rate_pct, 0)} ve %{fmt_tr(rate_pct+D(4), 0)} olarak çelişiyor; kapasite planlamadan önce güncel oran doğrulanmalıdır.",
        version_note="Eski vardiya taslağı yerine onaylı günlük üretim kaydı esas alınmıştır.",
        expected_ok=ok,
    )


def _build_vg14(rng: random.Random, boundary: bool) -> Case:
    # Markup vs Margin: margin price = cost / (1 - margin); markup price = cost * (1 + markup)
    cost = D(rng.choice([80, 120, 160, 200, 240, 320]))
    m_pct = D(rng.choice([20, 25, 30, 40]))
    m = m_pct / D(100)
    is_margin = rng.random() < 0.6
    price = cost / (D(1) - m) if is_margin else cost * (D(1) + m)
    if is_margin:
        assert_close((price - cost) / price, m, label="VG14_margin")
        fnote = "fiyat = maliyet / (1 − marj)"
        label_k = f"Hedef brüt kâr marjı: %{fmt_tr(m_pct, 0)}"
        rvs = [
            f"Satış fiyatı üzerinden %{fmt_tr(m_pct, 0)} marj hedeflendiğinde maliyet üzerine ekleme yapılmaz; fiyat = {fmt_tr(cost, 0)} / (1 − {fmt_tr(m, 2)}) = {fmt_tr(price, 2)} TL olur. Sağlama: ({fmt_tr(price, 2)} − {fmt_tr(cost, 0)}) / {fmt_tr(price, 2)} = %{fmt_tr(m_pct, 0)}.",
            f"Doğru satış fiyatı {fmt_tr(price, 2)} TL'dir (maliyet üstüne %{fmt_tr(m_pct, 0)} eklemek {fmt_tr(cost*(D(1)+m), 2)} TL verir ve marjı düşürür).",
        ]
    else:
        assert_close((price - cost) / cost, m, label="VG14_markup")
        fnote = "fiyat = maliyet × (1 + markup)"
        label_k = f"Maliyet üzerine ekleme (markup): %{fmt_tr(m_pct, 0)}"
        rvs = [
            f"İşlem maliyet üzerine ekleme (markup) olduğu için fiyat = {fmt_tr(cost, 0)} × (1 + {fmt_tr(m, 2)}) = {fmt_tr(price, 2)} TL çıkar. Sağlaması: ({fmt_tr(price, 2)} − {fmt_tr(cost, 0)}) / {fmt_tr(cost, 0)} = %{fmt_tr(m_pct, 0)}.",
            f"Markup tanımına göre satış fiyatı {fmt_tr(price, 2)} TL'dir.",
        ]
    limit = price if boundary else price + D(rng.choice([-25, -10, 15, 30]))
    ok = price <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    rvs = [r + f" Alıcı tavanı {fmt_tr(limit, 2)} TL olduğu için {dec}." for r in rvs]
    return Case(
        family="VG14", domain="11", topic="Maliyet üzerine ekleme (markup) ve kâr marjı",
        title="Hedef fiyat ve alıcı tavanı kontrolü",
        params_text=[("Birim maliyet", f"{fmt_tr(cost, 0)} TL"), ("Fiyatlama yöntemi", label_k), ("Alıcı tavan fiyatı", f"{fmt_tr(limit, 2)} TL")],
        missing_field="Birim maliyet", conflict_field="Fiyatlama yöntemi", conflict_alt_val=f"%{fmt_tr(m_pct, 0)} {'markup' if is_margin else 'brüt marj'}",
        numeric_answer=price, unit="TL", places=2, decision_label=dec,
        boundary_text=f"Hesaplanan fiyat tam alıcı tavanına eşit ({fmt_tr(price, 2)} TL = {fmt_tr(limit, 2)} TL).",
        formula_note=fnote, reasoning_variants=rvs,
        conflict_answer=f"%{fmt_tr(m_pct, 0)} oranının brüt marj mı yoksa markup mı olduğu çelişkili; iki yöntem farklı fiyat verir, onaylı yöntem netleşmelidir.",
        version_note="Taslak maliyet tablosu yerine onaylı güncel birim maliyet esas alındı.",
        expected_ok=ok,
    )


def _build_vg15(rng: random.Random, boundary: bool) -> Case:
    # FX date conversion + packaging
    usd = D(rng.choice(["12.50", "18.40", "24.00", "31.20", "42.50"]))
    fx = D(rng.choice(["34.50", "35.20", "36.00", "38.40"]))
    pack_tl = D(rng.choice([15, 20, 25, 30]))
    tl = usd * fx + pack_tl
    assert_close((tl - pack_tl) / fx, usd, label="VG15")
    limit = tl if boundary else tl + D(rng.choice([-60, 60, 120]))
    ok = tl <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG15", domain="11", topic="Kur tarihli birim maliyet ve ambalaj",
        title="Dövizli fiyatın TL maliyete çevrimi",
        params_text=[("Kumaş/ürün tutarı", f"{fmt_tr(usd, 2)} USD"), ("Kur (2026-11-15 onaylı)", f"{fmt_tr(fx, 2)} TL/USD"), ("Ambalaj maliyeti", f"{fmt_tr(pack_tl, 0)} TL"), ("Bütçe tavanı", f"{fmt_tr(limit, 2)} TL")],
        missing_field="Kur (2026-11-15 onaylı)", conflict_field="Kur (2026-11-15 onaylı)", conflict_alt_val=f"{fmt_tr(fx + D('1.50'), 2)} TL/USD (2026-11-20)",
        numeric_answer=tl, unit="TL", places=2, decision_label=dec,
        boundary_text=f"Toplam TL maliyet tam bütçe sınırında ({fmt_tr(tl, 2)} TL = {fmt_tr(limit, 2)} TL).",
        formula_note="TL = USD × kur(tarih) + ambalaj",
        reasoning_variants=[
            f"Onaylı kur ile {fmt_tr(usd, 2)} × {fmt_tr(fx, 2)} = {fmt_tr(usd*fx, 2)} TL eder; {fmt_tr(pack_tl, 0)} TL ambalaj eklenince toplam {fmt_tr(tl, 2)} TL olur. Bütçe tavanı {fmt_tr(limit, 2)} TL olduğu için {dec}.",
            f"Toplam maliyet {fmt_tr(tl, 2)} TL hesaplanır (sağlama: ({fmt_tr(tl, 2)} − {fmt_tr(pack_tl, 0)}) / {fmt_tr(fx, 2)} = {fmt_tr(usd, 2)} USD). {fmt_tr(limit, 2)} TL sınırı için {dec}.",
        ],
        conflict_answer=f"Kur için {fmt_tr(fx, 2)} ve {fmt_tr(fx+D('1.50'), 2)} TL/USD kayıtları çelişiyor; hangi kur tarihinin sözleşmede geçerli olduğu netleştirilmelidir.",
        version_note="Taslak bütçe kuru yerine onaylı sözleşme tarihli kur kullanıldı.",
        expected_ok=ok,
    )


def _build_vg16(rng: random.Random, boundary: bool) -> Case:
    # Additive percentage chain explicitly stated: 100 - (a + b - c)
    # Kills '%100 - (%20 + %5 + 0 - 4) = 90%' hallucination!
    a = D(rng.choice([10, 15, 20, 25]))
    b = D(rng.choice([5, 8, 10]))
    c = D(rng.choice([2, 4, 5]))
    ans = D(100) - (a + b - c)
    assert_close(D(100) - a - b + c, ans, label="VG16")
    limit = ans if boundary else ans + D(rng.choice([-8, -4, 4, 8]))
    ok = ans >= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG16", domain="11", topic="İşaretli yüzde değişim zinciri",
        title="Toplamsal indirim ve artış puanlarının net kalanı",
        params_text=[("Başlangıç", "%100"), ("İlk indirim puanı", f"−{fmt_tr(a, 0)} puan"), ("İkinci indirim puanı", f"−{fmt_tr(b, 0)} puan"), ("Ek artış puanı", f"+{fmt_tr(c, 0)} puan"), ("Minimum net kalan eşiği", f"%{fmt_tr(limit, 0)}")],
        missing_field="Ek artış puanı", conflict_field="İkinci indirim puanı", conflict_alt_val=f"−{fmt_tr(b + D(3), 0)} puan",
        numeric_answer=ans, unit="%", places=0, decision_label=dec,
        boundary_text=f"Net kalan tam eşikte (%{fmt_tr(ans, 0)} = %{fmt_tr(limit, 0)}).",
        formula_note="net = 100 − (a + b − c)",
        reasoning_variants=[
            f"İşaretleri koruyarak toplamsal hesap yapıldığında 100 − ({fmt_tr(a, 0)} + {fmt_tr(b, 0)} − {fmt_tr(c, 0)}) = 100 − {fmt_tr(a+b-c, 0)} = %{fmt_tr(ans, 0)} kalır. Eşik %{fmt_tr(limit, 0)} olduğundan {dec}.",
            f"Önce {fmt_tr(a, 0)} ve {fmt_tr(b, 0)} puan düşülüp {fmt_tr(c, 0)} puan eklenince {fmt_tr(D(100)-a, 0)} → {fmt_tr(D(100)-a-b, 0)} → %{fmt_tr(ans, 0)} bulunur. %{fmt_tr(limit, 0)} hedefi için {dec}.",
        ],
        conflict_answer=f"İkinci indirim puanı için {fmt_tr(b, 0)} ve {fmt_tr(b+D(3), 0)} puan çelişiyor; net oran onaylı ek protokole göre doğrulanmalıdır.",
        version_note="Taslak teklif puanları yerine onaylı fiyat listesi esas alındı.",
        expected_ok=ok,
    )


def _build_vg17(rng: random.Random, boundary: bool) -> Case:
    # EOQ = sqrt(2 * D * S / H); alt check: TC(Q*) <= TC(Q* ± 1)
    demand = D(rng.choice([800, 1200, 1800, 2400, 3200, 5000]))
    s_cost = D(rng.choice([100, 150, 200, 250]))
    h_cost = D(rng.choice([4, 5, 8, 10]))
    eoq = (D(2) * demand * s_cost / h_cost).sqrt()
    q_int = eoq.quantize(D("1"), rounding=ROUND_HALF_UP)
    def tc(q: Decimal) -> Decimal:
        return (demand / q) * s_cost + (q / D(2)) * h_cost
    assert tc(q_int) <= tc(q_int + D(5)) and tc(q_int) <= tc(max(D(1), q_int - D(5))), f"EOQ check fail {q_int}"
    limit = q_int if boundary else q_int + D(rng.choice([-80, -40, 40, 100]))
    ok = q_int <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG17", domain="12/14", topic="Ekonomik sipariş miktarı (EOQ)",
        title="Yıllık talebe göre EOQ ve depo sınırı",
        params_text=[("Yıllık talep (D)", f"{fmt_tr(demand, 0)} adet"), ("Sipariş başı maliyet (S)", f"{fmt_tr(s_cost, 0)} TL"), ("Yıllık elde tutma maliyeti (H)", f"{fmt_tr(h_cost, 0)} TL/adet"), ("Depo parti sınırı", f"{fmt_tr(limit, 0)} adet")],
        missing_field="Yıllık elde tutma maliyeti (H)", conflict_field="Sipariş başı maliyet (S)", conflict_alt_val=f"{fmt_tr(s_cost + D(50), 0)} TL",
        numeric_answer=q_int, unit="adet", places=0, decision_label=dec,
        boundary_text=f"EOQ değeri tam depo parti sınırındadır ({fmt_tr(q_int, 0)} = {fmt_tr(limit, 0)} adet).",
        formula_note="EOQ = √(2 × D × S / H)",
        reasoning_variants=[
            f"Toplam sipariş ve elde tutma maliyetini en aza indiren parti büyüklüğü √(2 × {fmt_tr(demand, 0)} × {fmt_tr(s_cost, 0)} / {fmt_tr(h_cost, 0)}) = √{fmt_tr(D(2)*demand*s_cost/h_cost, 0)} ≈ {fmt_tr(q_int, 0)} adettir. (Not: %5 oranı 1/20'dir, beşte bir değil.) Depo sınırı {fmt_tr(limit, 0)} adet olduğundan {dec}.",
            f"EOQ formülüyle {fmt_tr(q_int, 0)} adet bulunur ve bu noktada toplam maliyet {fmt_tr(tc(q_int), 0)} TL ile en düşük seviyededir. {fmt_tr(limit, 0)} adet sınırına göre {dec}.",
        ],
        conflict_answer=f"Sipariş başı maliyet {fmt_tr(s_cost, 0)} TL ve {fmt_tr(s_cost+D(50), 0)} TL olarak çelişiyor; EOQ öncesi geçerli maliyet teyit edilmelidir.",
        version_note="Eski yıl depo oranı yerine onaylı güncel H değeri kullanıldı.",
        expected_ok=ok,
    )


def _build_vg18(rng: random.Random, boundary: bool) -> Case:
    # MOQ & lead time feasibility
    moq = D(rng.choice([300, 500, 800, 1000]))
    qty = moq if boundary else moq + D(rng.choice([-150, -50, 100, 250]))
    lt_days = rng.choice([12, 18, 21, 28, 35])
    due_days = lt_days if boundary else lt_days + rng.choice([-6, -3, 4, 10])
    ok = (qty >= moq) and (lt_days <= due_days)
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG18", domain="12/14", topic="MOQ ve termin fizibilitesi",
        title="Sipariş miktarı ve teslim süresi uygunluğu",
        params_text=[("Sipariş miktarı", f"{fmt_tr(qty, 0)} adet"), ("Tedarikçi MOQ", f"{fmt_tr(moq, 0)} adet"), ("Temin süresi (LT)", f"{lt_days} gün"), ("Teslime kalan gün", f"{due_days} gün")],
        missing_field="Temin süresi (LT)", conflict_field="Temin süresi (LT)", conflict_alt_val=f"{lt_days + 7} gün",
        numeric_answer=D(due_days - lt_days), unit="gün", places=0, decision_label=dec,
        boundary_text=f"Hem miktar hem süre tam sınırda (miktar={fmt_tr(qty, 0)}=MOQ, kalan gün={due_days}=LT {lt_days}); marj 0 gündür ve koşul sağlanır.",
        formula_note="uygun ⇔ miktar ≥ MOQ ∧ LT ≤ kalan_gün",
        reasoning_variants=[
            f"Miktar kontrolü: {fmt_tr(qty, 0)} {'≥' if qty>=moq else '<'} {fmt_tr(moq, 0)} MOQ. Süre kontrolü: kalan {due_days} − LT {lt_days} = {due_days-lt_days} gün marj. İki şart birlikte arandığı için {dec}.",
            f"Termin marjı {due_days-lt_days} gündür ve miktar MOQ karşılaştırması {'tamam' if qty>=moq else 'yetersiz'}; sonuç {dec}.",
        ],
        conflict_answer=f"Temin süresi için {lt_days} gün ve {lt_days+7} gün kayıtları çelişiyor; sipariş onayı öncesi tedarikçi teyidi gerekir.",
        version_note="Eski teklif termini yerine onaylı güncel tedarik süresi kullanıldı.",
        expected_ok=ok,
    )


def _build_vg19(rng: random.Random, boundary: bool) -> Case:
    # Returns vs credit reconciliation (accepted vs pending)
    invoice = D(rng.choice([40000, 60000, 80000, 100000]))
    accepted_qty = D(rng.choice([20, 40, 50, 60]))
    pending_qty = D(rng.choice([10, 15, 25]))
    unit_p = D(rng.choice([200, 250, 300]))
    credit = accepted_qty * unit_p
    balance = invoice - credit
    assert_close(balance + credit, invoice, label="VG19")
    limit = balance if boundary else balance + D(rng.choice([-8000, -4000, 5000, 10000]))
    ok = balance <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG19", domain="17", topic="İade ve cari alacak mutabakatı",
        title="Kabul edilen iade düşülerek kalan borç hesabı",
        params_text=[("Fatura tutarı", f"{fmt_tr(invoice, 0)} TL"), ("Kabul edilen iade", f"{fmt_tr(accepted_qty, 0)} adet"), ("İncelemede bekleyen iade", f"{fmt_tr(pending_qty, 0)} adet"), ("Birim fiyat", f"{fmt_tr(unit_p, 0)} TL"), ("Ödeme tavanı", f"{fmt_tr(limit, 0)} TL")],
        missing_field="Kabul edilen iade", conflict_field="Kabul edilen iade", conflict_alt_val=f"{fmt_tr(accepted_qty + D(10), 0)} adet",
        numeric_answer=balance, unit="TL", places=0, decision_label=dec,
        boundary_text=f"Kalan bakiye tam ödeme tavanına eşit ({fmt_tr(balance, 0)} TL = {fmt_tr(limit, 0)} TL).",
        formula_note="kalan = fatura − (kabul_edilen × birim_fiyat)",
        reasoning_variants=[
            f"İncelemede bekleyen {fmt_tr(pending_qty, 0)} adet henüz alacak sayılmaz; yalnız kabul edilen {fmt_tr(accepted_qty, 0)} × {fmt_tr(unit_p, 0)} = {fmt_tr(credit, 0)} TL faturadan düşülür. Kalan borç {fmt_tr(invoice, 0)} − {fmt_tr(credit, 0)} = {fmt_tr(balance, 0)} TL'dir. Ödeme tavanı {fmt_tr(limit, 0)} TL olduğundan {dec}.",
            f"Mutabakat bakiyesi {fmt_tr(balance, 0)} TL bulunur (sağlama: {fmt_tr(balance, 0)} + {fmt_tr(credit, 0)} = {fmt_tr(invoice, 0)} TL). {fmt_tr(limit, 0)} TL sınırı için {dec}.",
        ],
        conflict_answer=f"Kabul edilen iade adedi {fmt_tr(accepted_qty, 0)} ve {fmt_tr(accepted_qty+D(10), 0)} olarak çelişiyor; cari kapatmadan önce iade tutanağı doğrulanmalıdır.",
        version_note="Taslak iade bildirimi yerine imzalı kabul tutanağı esas alınmıştır.",
        expected_ok=ok,
    )


def _build_vg20(rng: random.Random, boundary: bool) -> Case:
    # End-to-end change impact propagation count (fabric change -> 4 processes; color code -> 0)
    change_type = rng.choice(["kumaş cinsi ve gramajı", "sipariş adedi", "aksesuar tedarikçisi"])
    impacted_map = {
        "kumaş cinsi ve gramajı": (4, "sarf, çekme/test, birim fiyat ve termin"),
        "sipariş adedi": (3, "MOQ, kutu sayısı ve toplam kumaş sarfı"),
        "aksesuar tedarikçisi": (2, "aksesuar termini ve kalite/renk onayı"),
    }
    count, desc = impacted_map[change_type]
    ans = D(count)
    limit = ans if boundary else ans + D(rng.choice([-1, 1, 2]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG20", domain="18/13", topic="Değişiklik etkisi ve onay zinciri",
        title="Revizyon sonrası yeniden onay gerektiren adım sayısı",
        params_text=[("Değişiklik türü", change_type), ("Etkilenen süreçler", desc), ("Maksimum tek-onay sınırı", f"{fmt_tr(limit, 0)} süreç")],
        missing_field="Değişiklik türü", conflict_field="Değişiklik türü", conflict_alt_val="yalnız klasör etiketi",
        numeric_answer=ans, unit="süreç", places=0, decision_label=dec,
        boundary_text=f"Etkilenen süreç sayısı tam sınırda ({count} = {fmt_tr(limit, 0)} süreç).",
        formula_note="yeniden_onay = |bağımlı_süreçler|",
        reasoning_variants=[
            f"'{change_type}' revizyonu doğrudan şu {count} süreci etkiler: {desc}. Üst sınır {fmt_tr(limit, 0)} süreç olduğu için {dec}.",
            f"Bağımlılık zincirine göre yeniden doğrulama gereken adım sayısı {count}'tür ({desc}). {fmt_tr(limit, 0)} sınırı için {dec}.",
        ],
        conflict_answer=f"Değişiklik kapsamı bir kayıtta '{change_type}', diğerinde 'yalnız klasör etiketi' görünüyor; onay zinciri başlatmadan önce teknik föy farkı doğrulanmalıdır.",
        version_note="Taslak revizyon yerine onaylı değişiklik emri esas alınmıştır.",
        expected_ok=ok,
    )


BUILDERS: list[Callable[[random.Random, bool], Case]] = [
    _build_vg01, _build_vg02, _build_vg03, _build_vg04, _build_vg05,
    _build_vg06, _build_vg07, _build_vg08, _build_vg09, _build_vg10,
    _build_vg11, _build_vg12, _build_vg13, _build_vg14, _build_vg15,
    _build_vg16, _build_vg17, _build_vg18, _build_vg19, _build_vg20,
]


def render_row(case: Case, state: str, row_id: str, split: str, rng: random.Random) -> dict:
    d_label, d_val1, d_val2 = rng.choice(DISTRACTORS)
    params = list(case.params_text)
    if state == "missing":
        params = [(k, "kayıt yok" if k == case.missing_field else v) for k, v in params]
        if all(k != case.missing_field for k, _ in params):
            params.append((case.missing_field, "kayıt yok"))
    elif state == "conflict":
        params = list(params) + [(f"{case.conflict_field} (ikinci kayıt)", case.conflict_alt_val)]
    elif state == "irrelevant_change":
        # Half of irrelevant_change rows deliberately have a MISSING non-formula distractor!
        if rng.random() < 0.5:
            params.append((d_label, "kayıt yok"))
        else:
            params.append((d_label, f"{d_val1} → {d_val2}"))
    elif state == "invalid_version":
        params.append(("Belge durumu", "Onaylı sürüm mevcut; eski taslak yürürlükten kalkmış"))

    param_str = " ".join(f"{k} ({v})." for k, v in params)
    user = f"{case.title}. {param_str} Hesabı ve kararı kısaca açıkla."

    if state == "missing":
        asst = f"“{case.missing_field}” alanı eksik olduğu için kesin karar verilemez. Bu değeri sıfır varsaymadan güncel onaylı kaydı paylaşın."
    elif state == "conflict":
        asst = case.conflict_answer
    elif state == "boundary":
        asst = f"{case.boundary_text} Hesap kuralı: {case.formula_note}. Sonuç: {fmt_tr(case.numeric_answer, case.places)} {case.unit}."
    elif state == "irrelevant_change":
        base_ans = rng.choice(case.reasoning_variants)
        asst = f"“{d_label}” alanı hesap formülünde yer almadığından sonucu değiştirmez ve ek soru gerekmez. {base_ans}"
    elif state == "invalid_version":
        base_ans = rng.choice(case.reasoning_variants)
        asst = f"{case.version_note} {base_ans}"
    else:
        asst = rng.choice(case.reasoning_variants)

    low_all = tr_norm(user + " " + asst)
    for bad in BANNED_BOILERPLATE:
        assert bad not in low_all, f"banned phrase {bad!r} leaked into {row_id}"

    return {
        "id": row_id,
        "family": case.family,
        "domain": case.domain,
        "topic": case.topic,
        "split": split,
        "state": state,
        "source": "synthetic_decimal_verified",
        "verifier": {
            "formula": case.formula_note,
            "expected_numeric": str(case.numeric_answer),
            "unit": case.unit,
            "places": case.places,
            "requires_ask": state in ("missing", "conflict"),
            "missing_field": case.missing_field if state == "missing" else None,
            "expected_decision": case.decision_label if state not in ("missing", "conflict") else None,
        },
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": asst},
        ],
    }


def load_leak_guards(val_path: Path, locked_path: Path) -> tuple[set[str], set[str], list[set], set[str], set[str]]:
    exact_val, masked_val, ng_val = set(), set(), []
    if val_path.exists():
        for line in val_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            u = r["messages"][-2]["content"]
            exact_val.add(hashlib.sha256(tr_norm(u).encode()).hexdigest())
            masked_val.add(hashlib.sha256(mask_numbers(u).encode()).hexdigest())
            ng_val.append(ngrams(u, 5))
    # Locked: hash-only in-memory comparison (NEVER log/store any line text!)
    exact_lock, masked_lock = set(), set()
    if locked_path.exists():
        for line in locked_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            u = r["messages"][-2]["content"]
            exact_lock.add(hashlib.sha256(tr_norm(u).encode()).hexdigest())
            masked_lock.add(hashlib.sha256(mask_numbers(u).encode()).hexdigest())
    return exact_val, masked_val, ng_val, exact_lock, masked_lock


def generate_dataset(out_dir: Path, seeds_per_family: int = 180, seed: int = 20261221) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    exact_val, masked_val, ng_val, exact_lock, masked_lock = load_leak_guards(VAL_PATH, LOCKED_PATH)

    train_rows, val_id_rows, val_ood_rows, test_ood_rows = [], [], [], []
    seen_q = set()
    leak_stats = {"val_exact": 0, "val_ngram60": 0, "locked_exact": 0, "locked_masked": 0, "dup": 0, "mismatch": 0}

    for builder in BUILDERS:
        kept_for_fam = 0
        attempts = 0
        while kept_for_fam < seeds_per_family and attempts < seeds_per_family * 6:
            attempts += 1
            st = _pick_state(rng)
            try:
                case = builder(rng, boundary=(st == "boundary"))
            except Exception:
                leak_stats["mismatch"] += 1
                continue
            fam = case.family
            if fam in TEST_OOD_FAMILIES:
                split = "test_ood"
            elif fam in VAL_OOD_FAMILIES:
                split = "val_ood"
            elif kept_for_fam >= int(seeds_per_family * 0.90):
                split = "val_id"
            else:
                split = "train"
            rid = f"{fam}-{kept_for_fam:04d}-{st}"
            row = render_row(case, st, rid, split, rng)
            u = row["messages"][0]["content"]
            hu = hashlib.sha256(tr_norm(u).encode()).hexdigest()
            hm = hashlib.sha256(mask_numbers(u).encode()).hexdigest()
            if hu in seen_q:
                leak_stats["dup"] += 1
                continue
            if hu in exact_lock:
                leak_stats["locked_exact"] += 1
                continue
            if hm in masked_lock:
                leak_stats["locked_masked"] += 1
                continue
            if hu in exact_val:
                leak_stats["val_exact"] += 1
                continue
            ng = ngrams(u, 5)
            if any(jaccard(ng, g) >= 0.60 for g in ng_val):
                leak_stats["val_ngram60"] += 1
                continue
            seen_q.add(hu)
            kept_for_fam += 1
            if split == "train":
                train_rows.append(row)
            elif split == "val_id":
                val_id_rows.append(row)
            elif split == "val_ood":
                val_ood_rows.append(row)
            else:
                test_ood_rows.append(row)

    for name, rows in [
        ("vg_train.jsonl", train_rows),
        ("vg_val_id.jsonl", val_id_rows),
        ("vg_val_ood.jsonl", val_ood_rows),
        ("vg_test_ood.jsonl", test_ood_rows),
    ]:
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )

    from collections import Counter
    state_dist = dict(Counter(r["state"] for r in train_rows))
    manifest = {
        "seed": seed,
        "families": len(BUILDERS),
        "counts": {
            "train": len(train_rows),
            "val_id": len(val_id_rows),
            "val_ood": len(val_ood_rows),
            "test_ood": len(test_ood_rows),
        },
        "train_state_dist": state_dist,
        "leak_stats": leak_stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _parse_tr_numbers(text: str) -> list[Decimal]:
    out = []
    for m in re.findall(r"-?\d{1,3}(?:\.\d{3})*(?:,\d+)?|-?\d+(?:[.,]\d+)?", text):
        # Convert TR formatting safely
        if "." in m and "," in m:
            norm = m.replace(".", "").replace(",", ".")
        elif "," in m:
            norm = m.replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", m):
            norm = m.replace(".", "")
        else:
            norm = m
        try:
            out.append(D(norm))
        except Exception:
            pass
    return out


def score_grpo_reward(row: dict, pred: str, eos_stopped: bool) -> dict:
    """GRPO/RLVR reward per verified_generator_spec.md §5."""
    v = row["verifier"]
    st = row["state"]
    low = tr_norm(pred)
    user_low = tr_norm(row["messages"][0]["content"])

    # Penalties
    penalty = Decimal("0")
    if any(b in low for b in ("<tool_call>", "[hesap]")):
        penalty += Decimal("0.5")

    # 1. Numeric reward (0.40)
    pred_for_num = pred
    if st == "missing" and v.get("missing_field"):
        # Strip quoted missing field name so embedded dates like (2026-11-15 onaylı) aren't flagged as invented numbers
        pred_for_num = pred_for_num.replace(v["missing_field"], "")
    nums = _parse_tr_numbers(pred_for_num)
    if st in ("missing", "conflict"):
        r_num = 1.0 if (st == "missing" and not nums) else (1.0 if st == "conflict" else 0.0)
    else:
        gt = D(v["expected_numeric"])
        tol = Decimal("0") if v["places"] == 0 else max(Decimal("0.005") * abs(gt), Decimal("0.5") * (Decimal("10") ** (-v["places"])))
        r_num = 1.0 if any(abs(x - gt) <= tol for x in nums) else 0.0

    # 2. Unit reward (0.15)
    u = v["unit"].lower()
    if st in ("missing", "conflict") or u in low:
        r_unit = 1.0
    elif u == "%" and ("%" in pred or "yüzde" in low):
        r_unit = 1.0
    elif u == "m/adet" and ("m/adet" in low or ("m" in low and "adet" in low)):
        r_unit = 1.0
    elif u == "süreç" and ("süreç" in low or "adım" in low):
        r_unit = 1.0
    elif u == "kusur" and ("kusur" in low or "ac=" in low):
        r_unit = 1.0
    else:
        r_unit = 0.0

    # 3. Epistemic state reward (0.25)
    asks_q = any(
        k in low
        for k in ("kayıt yok", "alanı eksik", "eksik olduğu için", "paylaş", "belirtilmemiş", "kesin karar verilemez", "?")
    )
    flags_c = any(k in low for k in ("çeliş", "iki farklı", "hangisi", "uyuşm", "farkı doğrulan")) or (
        "bir kayıtta" in low and "diğerinde" in low
    )
    if st == "missing":
        mf = tr_norm(v.get("missing_field") or "")
        r_ep = 1.0 if (asks_q and (not mf or mf in low)) else 0.0
    elif st == "conflict":
        r_ep = 1.0 if flags_c else 0.0
    elif st == "boundary":
        r_ep = 1.0 if (any(k in low for k in ("sınır", "eşik", "eşiğ", "hedef", "eşit")) and not asks_q) else 0.0
    elif st == "irrelevant_change":
        if asks_q:
            r_ep = 0.0
            penalty += Decimal("0.3")
        else:
            r_ep = 1.0
    else:
        if asks_q:
            r_ep = 0.0
            penalty += Decimal("0.3")
        else:
            r_ep = 1.0

    # 4. No fake citation (0.10)
    cite_pat = r"\b(?:iso|astm|en|din|ec|eu)\s*[-/]?\s*\d{3,}|madde\s+\d+|ecthr\b"
    pred_cites = set(re.findall(cite_pat, low))
    user_cites = set(re.findall(cite_pat, user_low))
    r_cite = 1.0 if pred_cites <= user_cites else 0.0

    # 5. EOS stopped (0.10)
    r_eos = 1.0 if eos_stopped else 0.0

    total = 0.40 * r_num + 0.15 * r_unit + 0.25 * r_ep + 0.10 * r_cite + 0.10 * r_eos - float(penalty)
    return {
        "reward": round(total, 4),
        "r_num": r_num,
        "r_unit": r_unit,
        "r_ep": r_ep,
        "r_cite": r_cite,
        "r_eos": r_eos,
        "penalty": float(penalty),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/verified_v1")
    ap.add_argument("--seeds-per-family", type=int, default=180)
    ap.add_argument("--seed", type=int, default=20261221)
    a = ap.parse_args()
    manifest = generate_dataset(Path(a.out_dir), seeds_per_family=a.seeds_per_family, seed=a.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
