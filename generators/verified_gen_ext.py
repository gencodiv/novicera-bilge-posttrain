#!/usr/bin/env python3
"""Extended Decimal-verified Turkish textile & industrial reasoning generator (VG21-VG40).

Strictly disjoint from locked OOD families in verified_gen.py:
  - VAL_OOD_FAMILIES = {"VG07", "VG13", "VG19"} (plaid/rapport, rework, returns/credit)
  - TEST_OOD_FAMILIES = {"VG04", "VG11", "VG17"} (Tex-diameter, CIE76 dE, EOQ)

Every solvable row passes BOTH primary Decimal formula AND independent round-trip check,
and teaches explicit 'Ara Kontrol:' verification (eliminating ratio/algebra slips).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from decimal import Decimal, getcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verified_gen import (
    Case,
    D,
    DISTRACTORS,
    LOCKED_PATH,
    VAL_PATH,
    _pick_state,
    assert_close,
    ceil_d,
    fmt_tr,
    jaccard,
    mask_numbers,
    ngrams,
    score_grpo_reward,
    tr_norm,
)

getcontext().prec = 34


def _build_vg21(rng: random.Random, boundary: bool) -> Case:
    # 2D shrinkage compensation: A_cut = A_net / ((1 - sw) * (1 - sl))
    sw_p = D(rng.choice([2, 4, 5, 6]))
    sl_p = D(rng.choice([3, 5, 8, 10]))
    sw, sl = sw_p / D(100), sl_p / D(100)
    factor = (D(1) - sw) * (D(1) - sl)
    a_cut = D(rng.choice([1000, 1500, 2000, 2500, 3000]))  # exact cm^2
    a_net = a_cut * factor
    ans = a_net / factor
    assert_close(ans, a_cut, label="VG21")
    limit = ans if boundary else ans + D(rng.choice([-150, -50, 100, 250]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG21", domain="03/04", topic="İki yönlü (en-boy) çekme alan telafisi",
        title="En ve boy çekmesi sonrası brüt kesim alanı",
        params_text=[("Bitmiş hedef alan", f"{fmt_tr(a_net, 2)} cm²"), ("En çekmesi", f"%{fmt_tr(sw_p, 0)}"), ("Boy çekmesi", f"%{fmt_tr(sl_p, 0)}"), ("Maksimum kesim alanı sınırı", f"{fmt_tr(limit, 2)} cm²")],
        missing_field="En çekmesi", conflict_field="Boy çekmesi", conflict_alt_val=f"%{fmt_tr(sl_p + D(2), 0)}",
        numeric_answer=ans, unit="cm²", places=2, decision_label=dec,
        boundary_text=f"Hesaplanan kesim alanı tam sınırda ({fmt_tr(ans, 2)} cm² = {fmt_tr(limit, 2)} cm²); uygundur.",
        formula_note="A_kesim = A_net / ((1 − s_en) × (1 − s_boy))",
        reasoning_variants=[
            f"İki eksenli çekme çarpımsal etki eder (toplanmaz): kalan oran {fmt_tr(D(1)-sw, 2)} × {fmt_tr(D(1)-sl, 2)} = {fmt_tr(factor, 4)}. Gerekli alan {fmt_tr(a_net, 2)} / {fmt_tr(factor, 4)} = {fmt_tr(ans, 2)} cm². Ara Kontrol: {fmt_tr(ans, 2)} × {fmt_tr(factor, 4)} = {fmt_tr(a_net, 2)} cm². {fmt_tr(limit, 2)} cm² sınırı için {dec}.",
            f"En ve boy çekmeleri ayrı ayrı geri alınır: {fmt_tr(a_net, 2)} ÷ {fmt_tr(factor, 4)} = {fmt_tr(ans, 2)} cm². Ara Kontrol: geri çarpımda net alan tam {fmt_tr(a_net, 2)} cm² çıkar. Sınır karşısında {dec}.",
        ],
        conflict_answer=f"Boy çekmesi için %{fmt_tr(sl_p, 0)} ve %{fmt_tr(sl_p + D(2), 0)} kayıtları çelişiyor; kesim alanı onaylanmadan geçerli test raporu doğrulanmalıdır.",
        version_note="Taslak çekme tahmini yerine onaylı yıkama testi ölçümü kullanılır.",
        expected_ok=ok,
    )


def _build_vg22(rng: random.Random, boundary: bool) -> Case:
    # Dye bath chemical: kg_fabric * (owf_pct / 100) * 1000 g
    kg = D(rng.choice([80, 120, 150, 200, 250, 300]))
    owf = D(rng.choice(["0.8", "1.2", "1.5", "2.0", "2.5", "3.0"]))
    lr = D(rng.choice([6, 8, 10, 12]))
    water_l = kg * lr
    chem_g = kg * owf * D(10)  # owf% of kg in grams = kg * (owf/100) * 1000
    assert_close(chem_g / D(1000) / kg * D(100), owf, label="VG22")
    limit = chem_g if boundary else chem_g + D(rng.choice([-800, -400, 500, 1000]))
    ok = chem_g <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG22", domain="06", topic="Boyahane kimyasal dozajı (% o.w.f.)",
        title="Parti ağırlığına göre boya kimyasal tartımı",
        params_text=[("Kumaş ağırlığı", f"{fmt_tr(kg, 0)} kg"), ("Flote oranı", f"1:{fmt_tr(lr, 0)}"), ("Kimyasal oranı (% o.w.f.)", f"%{fmt_tr(owf, 1)}"), ("Mevcut kimyasal stoku", f"{fmt_tr(limit, 0)} g")],
        missing_field="Kimyasal oranı (% o.w.f.)", conflict_field="Kumaş ağırlığı", conflict_alt_val=f"{fmt_tr(kg + D(25), 0)} kg",
        numeric_answer=chem_g, unit="g", places=0, decision_label=dec,
        boundary_text=f"İhtiyaç tam stok sınırında ({fmt_tr(chem_g, 0)} g = {fmt_tr(limit, 0)} g); dozaj yapılabilir.",
        formula_note="kimyasal(g) = kumaş(kg) × (%o.w.f. / 100) × 1000",
        reasoning_variants=[
            f"% o.w.f. flote hacmine değil kumaş ağırlığına göre hesaplanır ({fmt_tr(water_l, 0)} L su hacmi burada kimyasal miktarını değiştirmez). Tartım: {fmt_tr(kg, 0)} × {fmt_tr(owf, 1)}% × 1.000 = {fmt_tr(chem_g, 0)} g. Ara Kontrol: {fmt_tr(chem_g, 0)} g / {fmt_tr(kg * D(1000), 0)} g = %{fmt_tr(owf, 1)}. {fmt_tr(limit, 0)} g stokla {dec}.",
        ],
        conflict_answer=f"Kumaş ağırlığı için {fmt_tr(kg, 0)} kg ve {fmt_tr(kg + D(25), 0)} kg kayıtları çelişiyor; kimyasal dozajından önce kantar tartımı doğrulanmalıdır.",
        version_note="Eski deneme reçetesi yerine onaylı laboratuvar boya reçetesi esas alınır.",
        expected_ok=ok,
    )


def _build_vg23(rng: random.Random, boundary: bool) -> Case:
    # Weighted fiber blend cost: p1*w1 + p2*w2
    w1 = D(rng.choice([20, 30, 40, 50, 60, 70, 80]))
    w2 = D(100) - w1
    p1 = D(rng.choice(["3.20", "4.00", "4.80", "5.50", "6.40"]))
    p2 = D(rng.choice(["2.10", "2.60", "3.00", "3.50", "4.20"]))
    ans = (w1 * p1 + w2 * p2) / D(100)
    assert_close(ans * D(100), w1 * p1 + w2 * p2, label="VG23")
    limit = ans if boundary else ans + D(rng.choice(["-0.40", "-0.20", "0.30", "0.60"]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG23", domain="05/11", topic="Karışım lif ağırlıklı birim maliyeti",
        title="İki lifli iplik karışımının kg maliyeti",
        params_text=[("Birinci lif payı", f"%{fmt_tr(w1, 0)}"), ("Birinci lif fiyatı", f"{fmt_tr(p1, 2)} USD/kg"), ("İkinci lif payı", f"%{fmt_tr(w2, 0)}"), ("İkinci lif fiyatı", f"{fmt_tr(p2, 2)} USD/kg"), ("Hedef tavan maliyet", f"{fmt_tr(limit, 2)} USD/kg")],
        missing_field="İkinci lif fiyatı", conflict_field="Birinci lif payı", conflict_alt_val=f"%{fmt_tr(w1 + D(10), 0)}",
        numeric_answer=ans, unit="USD/kg", places=2, decision_label=dec,
        boundary_text=f"Karışım maliyeti tam hedef tavanında ({fmt_tr(ans, 2)} = {fmt_tr(limit, 2)} USD/kg); uygundur.",
        formula_note="maliyet = (p1×pay1 + p2×pay2) / 100",
        reasoning_variants=[
            f"Basit ortalama yerine paylarla ağırlıklı ortalama alınır: ({fmt_tr(w1, 0)} × {fmt_tr(p1, 2)} + {fmt_tr(w2, 0)} × {fmt_tr(p2, 2)}) / 100 = {fmt_tr(ans, 2)} USD/kg. Ara Kontrol: sonuç {fmt_tr(min(p1,p2), 2)} ile {fmt_tr(max(p1,p2), 2)} USD/kg arasındadır. Tavan {fmt_tr(limit, 2)} USD/kg olduğu için {dec}.",
        ],
        conflict_answer=f"Birinci lif payı için %{fmt_tr(w1, 0)} ve %{fmt_tr(w1 + D(10), 0)} kayıtları çelişiyor; karışım maliyeti onaylanmadan oran netleşmelidir.",
        version_note="Taslak fiyat listesi yerine onaylı güncel teklif fiyatları geçerlidir.",
        expected_ok=ok,
    )


def _build_vg24(rng: random.Random, boundary: bool) -> Case:
    # Roll planning: ceil(plies * (marker_len + end_loss) / roll_len)
    plies = D(rng.choice([20, 30, 40, 50, 60]))
    mlen = D(rng.choice(["3.8", "4.2", "4.5", "5.0", "5.4"]))
    eloss = D(rng.choice(["0.1", "0.2"]))
    roll_len = D(rng.choice([50, 60, 80, 100]))
    needed_m = plies * (mlen + eloss)
    rolls = ceil_d(needed_m / roll_len)
    assert_close(rolls * roll_len >= needed_m and (rolls - 1) * roll_len < needed_m and D(1) or D(0), D(1), label="VG24")
    limit = rolls if boundary else rolls + D(rng.choice([-1, 1, 2]))
    ok = rolls <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG24", domain="09", topic="Kesim masası rulo sayısı planlaması",
        title="Kat sayısı ve uç fireden gereken tam rulo adedi",
        params_text=[("Serim kat sayısı", f"{fmt_tr(plies, 0)} kat"), ("Pastal boyu", f"{fmt_tr(mlen, 2)} m"), ("Kat başı uç fire", f"{fmt_tr(eloss, 2)} m"), ("Rulo metrajı", f"{fmt_tr(roll_len, 0)} m/rulo"), ("Hazır rulo limiti", f"{fmt_tr(limit, 0)} rulo")],
        missing_field="Rulo metrajı", conflict_field="Serim kat sayısı", conflict_alt_val=f"{fmt_tr(plies + D(10), 0)} kat",
        numeric_answer=rolls, unit="rulo", places=0, decision_label=dec,
        boundary_text=f"Tam gereken rulo sayısı limite eşit ({fmt_tr(rolls, 0)} = {fmt_tr(limit, 0)} rulo); yeterlidir.",
        formula_note="rulo = yukarı_yuvarla(kat × (pastal + uç_fire) / rulo_metrajı)",
        reasoning_variants=[
            f"Toplam kumaş ihtiyacı {fmt_tr(plies, 0)} × ({fmt_tr(mlen, 2)} + {fmt_tr(eloss, 2)}) = {fmt_tr(needed_m, 2)} m. Tam rulo sayısı yukarı yuvarlanır: ceil({fmt_tr(needed_m, 2)} / {fmt_tr(roll_len, 0)}) = {fmt_tr(rolls, 0)} rulo. Ara Kontrol: {fmt_tr(rolls - 1, 0)} rulo = {fmt_tr((rolls - 1) * roll_len, 0)} m yetersiz kalır, {fmt_tr(rolls, 0)} rulo = {fmt_tr(rolls * roll_len, 0)} m yeter. {fmt_tr(limit, 0)} rulo limiti için {dec}.",
        ],
        conflict_answer=f"Serim kat sayısı için {fmt_tr(plies, 0)} ve {fmt_tr(plies + D(10), 0)} kayıtları çelişiyor; rulo çekmeden önce kesim emri doğrulanmalıdır.",
        version_note="Eski taslak serim planı yerine onaylı kesim fişi esas alınır.",
        expected_ok=ok,
    )


def _build_vg25(rng: random.Random, boundary: bool) -> Case:
    # Stitch thread consumption: seam_m * factor * pcs
    seam_m = D(rng.choice(["1.2", "1.5", "2.0", "2.5", "3.0"]))
    factor = D(rng.choice(["2.5", "3.2", "4.0", "5.0"]))
    pcs = D(rng.choice([400, 600, 800, 1000, 1200]))
    ans = seam_m * factor * pcs
    assert_close(ans / pcs / factor, seam_m, label="VG25")
    limit = ans if boundary else ans + D(rng.choice([-1000, -500, 800, 1500]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG25", domain="07/09", topic="Dikiş ipliği tüketim hesabı",
        title="Dikiş boyu çarpanı ile toplam iplik metrajı",
        params_text=[("Parça başı dikiş boyu", f"{fmt_tr(seam_m, 2)} m"), ("Dikiş tipi çarpanı", f"{fmt_tr(factor, 1)}"), ("Sipariş adedi", f"{fmt_tr(pcs, 0)} adet"), ("Stoktaki toplam iplik", f"{fmt_tr(limit, 0)} m")],
        missing_field="Dikiş tipi çarpanı", conflict_field="Dikiş boyu", conflict_alt_val=f"{fmt_tr(seam_m + D('0.4'), 2)} m",
        numeric_answer=ans, unit="m", places=0, decision_label=dec,
        boundary_text=f"İplik ihtiyacı tam stok sınırında ({fmt_tr(ans, 0)} m = {fmt_tr(limit, 0)} m); karşılanır.",
        formula_note="toplam_iplik = dikiş_boyu × çarpan × adet",
        reasoning_variants=[
            f"Parça başı tüketim {fmt_tr(seam_m, 2)} × {fmt_tr(factor, 1)} = {fmt_tr(seam_m * factor, 2)} m; toplam {fmt_tr(pcs, 0)} parça için {fmt_tr(ans, 0)} m gerekir. Ara Kontrol: {fmt_tr(ans, 0)} / {fmt_tr(pcs, 0)} = {fmt_tr(seam_m * factor, 2)} m/adet. {fmt_tr(limit, 0)} m stok karşısında {dec}.",
        ],
        conflict_answer=f"Dikiş boyu için {fmt_tr(seam_m, 2)} m ve {fmt_tr(seam_m + D('0.4'), 2)} m değerleri çelişiyor; bobin siparişi öncesi teknik föy teyit edilmelidir.",
        version_note="Taslak iplik çarpanı yerine onaylı makine dikiş testi verisi geçerlidir.",
        expected_ok=ok,
    )


def _build_vg26(rng: random.Random, boundary: bool) -> Case:
    # Multi-unit tolerance conversion (inch -> cm)
    inches = D(rng.choice(["0.50", "0.75", "1.00", "1.25", "1.50", "2.00"]))
    target_cm = inches * D("2.54")
    ans = target_cm
    assert_close(ans / D("2.54"), inches, label="VG26")
    limit = ans if boundary else (ans + D(rng.choice(["-0.40", "0.40", "0.80"]))).quantize(D("0.01"))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG26", domain="03", topic="İnç-cm ölçü dönüşümü ve tolerans kontrolü",
        title="Ölçü tablosu inç değerinin cm karşılığı",
        params_text=[("Tablo artımı (inç)", f"{fmt_tr(inches, 2)} inç"), ("Dönüşüm katsayısı", "2,54 cm/inç"), ("Maksimum izin verilen fark", f"{fmt_tr(limit, 2)} cm")],
        missing_field="Tablo artımı (inç)", conflict_field="Tablo artımı (inç)", conflict_alt_val=f"{fmt_tr(inches + D('0.25'), 2)} inç",
        numeric_answer=ans, unit="cm", places=2, decision_label=dec,
        boundary_text=f"Çevrilen ölçü tam tolerans sınırında ({fmt_tr(ans, 2)} cm = {fmt_tr(limit, 2)} cm); uygundur.",
        formula_note="ölçü_cm = ölçü_inç × 2,54",
        reasoning_variants=[
            f"1 inç tam 2,54 cm'dir (2,5 değil). Çevrim: {fmt_tr(inches, 2)} × 2,54 = {fmt_tr(ans, 2)} cm. Ara Kontrol: {fmt_tr(ans, 2)} ÷ 2,54 = {fmt_tr(inches, 2)} inç. Sınır {fmt_tr(limit, 2)} cm olduğundan {dec}.",
        ],
        conflict_answer=f"Tablo artımı için {fmt_tr(inches, 2)} inç ve {fmt_tr(inches + D('0.25'), 2)} inç kayıtları çelişiyor; gradasyon öncesi birim ve değer doğrulanmalıdır.",
        version_note="Taslak ölçü notu yerine onaylı güncel POM tablosu esas alınır.",
        expected_ok=ok,
    )


def _build_vg27(rng: random.Random, boundary: bool) -> Case:
    # Ratio / multiple comparison ("eskiye göre kaç kat?") — directly fixes E06-03 "250 kat" class bug!
    old_val = D(rng.choice([200, 250, 400, 500, 600, 800]))
    mult = D(rng.choice(["1.5", "2.0", "2.5", "3.0", "4.0"]))
    new_val = old_val * mult
    ans = new_val / old_val
    assert_close(old_val * ans, new_val, label="VG27")
    limit = ans if boundary else ans + D(rng.choice(["-0.5", "0.5", "1.0"]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG27", domain="11/14", topic="Eski-yeni değer oran ve kat karşılaştırması",
        title="Revizyon sonrası kapasite/sipariş kat artışı",
        params_text=[("Önceki dönem değeri", f"{fmt_tr(old_val, 0)} adet"), ("Yeni dönem değeri", f"{fmt_tr(new_val, 0)} adet"), ("İzin verilen maksimum artış katı", f"{fmt_tr(limit, 2)} kat")],
        missing_field="Önceki dönem değeri", conflict_field="Yeni dönem değeri", conflict_alt_val=f"{fmt_tr(new_val + old_val, 0)} adet",
        numeric_answer=ans, unit="kat", places=2, decision_label=dec,
        boundary_text=f"Artış oranı tam sınırda ({fmt_tr(ans, 2)} kat = {fmt_tr(limit, 2)} kat); limit aşılmamıştır.",
        formula_note="kat = yeni / eski",
        reasoning_variants=[
            f"Kat hesabı fark değil bölme ile bulunur: {fmt_tr(new_val, 0)} ÷ {fmt_tr(old_val, 0)} = {fmt_tr(ans, 2)} kat (fark {fmt_tr(new_val - old_val, 0)} adet; yüzde değişim %{fmt_tr((ans - D(1)) * D(100), 0)}). Ara Kontrol: {fmt_tr(old_val, 0)} × {fmt_tr(ans, 2)} = {fmt_tr(new_val, 0)} adet. Üst sınır {fmt_tr(limit, 2)} kat olduğu için {dec}.",
        ],
        conflict_answer=f"Yeni dönem değeri için {fmt_tr(new_val, 0)} ve {fmt_tr(new_val + old_val, 0)} adet kayıtları çelişiyor; kat karşılaştırması öncesi veri netleşmelidir.",
        version_note="Taslak bütçe verisi yerine gerçekleşen onaylı dönem kaydı kullanılır.",
        expected_ok=ok,
    )


def _build_vg28(rng: random.Random, boundary: bool) -> Case:
    # OEE = Availability * Performance * Quality (%)
    av = D(rng.choice([80, 85, 90, 95]))
    pf = D(rng.choice([80, 85, 90, 95]))
    ql = D(rng.choice([90, 95, 98, 100]))
    ans = av * pf * ql / D(10000)
    assert_close(ans * D(10000), av * pf * ql, label="VG28")
    limit = ans if boundary else (ans + D(rng.choice(["-8", "6", "12"]))).quantize(D("0.01"))
    ok = ans >= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG28", domain="10/14", topic="OEE (genel ekipman verimliliği)",
        title="Makine hattı OEE yüzdesi kontrolü",
        params_text=[("Kullanılabilirlik", f"%{fmt_tr(av, 0)}"), ("Performans", f"%{fmt_tr(pf, 0)}"), ("Kalite", f"%{fmt_tr(ql, 0)}"), ("Hedef minimum OEE", f"%{fmt_tr(limit, 2)}")],
        missing_field="Performans", conflict_field="Kalite", conflict_alt_val=f"%{fmt_tr(ql - D(5), 0)}",
        numeric_answer=ans, unit="%", places=2, decision_label=dec,
        boundary_text=f"OEE tam hedef sınırında (%{fmt_tr(ans, 2)} = %{fmt_tr(limit, 2)}); hedef karşılanmıştır.",
        formula_note="OEE = Kullanılabilirlik × Performans × Kalite",
        reasoning_variants=[
            f"OEE üç oranın ortalaması değil çarpımıdır: {fmt_tr(av/D(100), 2)} × {fmt_tr(pf/D(100), 2)} × {fmt_tr(ql/D(100), 2)} = {fmt_tr(ans/D(100), 4)} = %{fmt_tr(ans, 2)}. Ara Kontrol: çarpım her üç faktörden de küçük veya eşittir (%{fmt_tr(ans, 2)} ≤ %{fmt_tr(min(av,pf,ql), 0)}). Hedef %{fmt_tr(limit, 2)} olduğundan {dec}.",
        ],
        conflict_answer=f"Kalite oranı için %{fmt_tr(ql, 0)} ve %{fmt_tr(ql - D(5), 0)} kayıtları çelişiyor; OEE raporu kesinleşmeden kalite kaydı doğrulanmalıdır.",
        version_note="Taslak vardiya notu yerine onaylı SCADA/üretim raporu esas alınır.",
        expected_ok=ok,
    )


def _build_vg29(rng: random.Random, boundary: bool) -> Case:
    # Reorder point ROP = daily_demand * lead_time + safety_stock
    demand = D(rng.choice([40, 60, 80, 100, 120]))
    lt = D(rng.choice([5, 7, 10, 14]))
    ss = D(rng.choice([100, 150, 200, 300]))
    ans = demand * lt + ss
    assert_close((ans - ss) / lt, demand, label="VG29")
    limit = ans if boundary else ans + D(rng.choice([-250, -100, 150, 300]))
    ok = limit >= ans  # current stock >= ROP means no urgent order yet
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG29", domain="12/14", topic="Yeniden sipariş noktası (ROP)",
        title="Termin ve emniyet stoğuna göre sipariş tetikleme eşiği",
        params_text=[("Günlük tüketim", f"{fmt_tr(demand, 0)} adet/gün"), ("Tedarik süresi", f"{fmt_tr(lt, 0)} gün"), ("Emniyet stoğu", f"{fmt_tr(ss, 0)} adet"), ("Mevcut kullanılabilir stok", f"{fmt_tr(limit, 0)} adet")],
        missing_field="Emniyet stoğu", conflict_field="Tedarik süresi", conflict_alt_val=f"{fmt_tr(lt + D(3), 0)} gün",
        numeric_answer=ans, unit="adet", places=0, decision_label=dec,
        boundary_text=f"Mevcut stok tam yeniden sipariş eşiğinde ({fmt_tr(limit, 0)} = {fmt_tr(ans, 0)} adet); tetikleme noktasındadır.",
        formula_note="ROP = günlük_tüketim × termin + emniyet_stoğu",
        reasoning_variants=[
            f"Termin boyunca tüketim {fmt_tr(demand, 0)} × {fmt_tr(lt, 0)} = {fmt_tr(demand * lt, 0)} adet; emniyet stoğu {fmt_tr(ss, 0)} adet eklenince ROP = {fmt_tr(ans, 0)} adet bulunur. Ara Kontrol: ({fmt_tr(ans, 0)} − {fmt_tr(ss, 0)}) / {fmt_tr(lt, 0)} = {fmt_tr(demand, 0)} adet/gün. Mevcut {fmt_tr(limit, 0)} adet stok eşiği karşıladığı için {dec}.",
        ],
        conflict_answer=f"Tedarik süresi için {fmt_tr(lt, 0)} ve {fmt_tr(lt + D(3), 0)} gün kayıtları çelişiyor; ROP güncellenmeden termin doğrulanmalıdır.",
        version_note="Eski tedarikçi tahmini yerine onaylı güncel termin kaydı esas alınır.",
        expected_ok=ok,
    )


def _build_vg30(rng: random.Random, boundary: bool) -> Case:
    # Process capability Cp = (USL - LSL) / (6 * sigma)
    sigma = D(rng.choice(["0.2", "0.25", "0.5", "1.0"]))
    cp_exact = D(rng.choice(["1.00", "1.20", "1.33", "1.50", "1.60", "2.00"]))
    if cp_exact == D("1.33"):
        spread = D(8) * sigma
        ans = spread / (D(6) * sigma)
    else:
        spread = cp_exact * D(6) * sigma
        ans = spread / (D(6) * sigma)
    lsl = D(rng.choice([40, 50, 60]))
    usl = lsl + spread
    assert_close(ans * D(6) * sigma, usl - lsl, label="VG30")
    limit = ans.quantize(D("0.01")) if boundary else D(rng.choice(["1.00", "1.33", "1.67"]))
    ok = ans >= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG30", domain="15", topic="Süreç yeterlilik indeksi (Cp)",
        title="Ölçü toleransı ve standart sapmadan Cp hesabı",
        params_text=[("Alt tolerans sınırı (LSL)", f"{fmt_tr(lsl, 2)} mm"), ("Üst tolerans sınırı (USL)", f"{fmt_tr(usl, 2)} mm"), ("Standart sapma (σ)", f"{fmt_tr(sigma, 2)} mm"), ("Minimum hedef Cp", f"{fmt_tr(limit, 2)}")],
        missing_field="Standart sapma (σ)", conflict_field="Standart sapma (σ)", conflict_alt_val=f"{fmt_tr(sigma * D(2), 2)} mm",
        numeric_answer=ans, unit="Cp", places=2, decision_label=dec,
        boundary_text=f"Hesaplanan Cp tam sınırda ({fmt_tr(ans, 2)} = {fmt_tr(limit, 2)}); asgari yeterlilik sağlanmıştır.",
        formula_note="Cp = (USL − LSL) / (6σ)",
        reasoning_variants=[
            f"Tolerans aralığı {fmt_tr(usl, 2)} − {fmt_tr(lsl, 2)} = {fmt_tr(spread, 2)} mm; süreç yayılımı 6 × {fmt_tr(sigma, 2)} = {fmt_tr(D(6)*sigma, 2)} mm. Cp = {fmt_tr(spread, 2)} / {fmt_tr(D(6)*sigma, 2)} = {fmt_tr(ans, 2)}. Ara Kontrol: Cp × 6σ = {fmt_tr(ans * D(6) * sigma, 2)} mm = USL − LSL. Hedef {fmt_tr(limit, 2)} karşısında {dec}.",
        ],
        conflict_answer=f"Standart sapma için {fmt_tr(sigma, 2)} mm ve {fmt_tr(sigma * D(2), 2)} mm kayıtları çelişiyor; Cp hesabı öncesi ölçüm serisi doğrulanmalıdır.",
        version_note="Taslak SPC tahmini yerine onaylı parti ölçüm verisi kullanılır.",
        expected_ok=ok,
    )


def _build_vg31(rng: random.Random, boundary: bool) -> Case:
    # Carton total CBM = L * W * H / 1e6 * cartons
    L = D(rng.choice([40, 50, 60]))
    W = D(rng.choice([30, 40, 50]))
    H = D(rng.choice([25, 30, 40, 50]))
    n = D(rng.choice([50, 80, 100, 120, 200]))
    one = L * W * H / D(1000000)
    ans = one * n
    assert_close(ans * D(1000000) / n, L * W * H, label="VG31")
    limit = ans if boundary else ans + D(rng.choice(["-1.5", "-0.5", "1.0", "2.5"]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG31", domain="16", topic="Koli hacmi ve konteyner CBM hesabı",
        title="İhracat koli ölçülerinden toplam CBM",
        params_text=[("Koli ölçüsü (cm)", f"{fmt_tr(L,0)}×{fmt_tr(W,0)}×{fmt_tr(H,0)} cm"), ("Koli adedi", f"{fmt_tr(n, 0)} koli"), ("Konteyner hacim sınırı", f"{fmt_tr(limit, 3)} m³")],
        missing_field="Koli adedi", conflict_field="Koli adedi", conflict_alt_val=f"{fmt_tr(n + D(20), 0)} koli",
        numeric_answer=ans, unit="m³", places=3, decision_label=dec,
        boundary_text=f"Toplam hacim tam konteyner sınırında ({fmt_tr(ans, 3)} m³ = {fmt_tr(limit, 3)} m³); sığmaktadır.",
        formula_note="CBM = (E × B × Y / 1.000.000) × koli_adedi",
        reasoning_variants=[
            f"Tek koli hacmi {fmt_tr(L,0)} × {fmt_tr(W,0)} × {fmt_tr(H,0)} = {fmt_tr(L*W*H, 0)} cm³ = {fmt_tr(one, 4)} m³ (1 m³ = 1.000.000 cm³). Toplam {fmt_tr(n, 0)} koli için {fmt_tr(ans, 3)} m³. Ara Kontrol: {fmt_tr(ans, 3)} / {fmt_tr(n, 0)} = {fmt_tr(one, 4)} m³/koli. Sınır {fmt_tr(limit, 3)} m³ için {dec}.",
        ],
        conflict_answer=f"Koli adedi için {fmt_tr(n, 0)} ve {fmt_tr(n + D(20), 0)} koli kayıtları çelişiyor; yükleme planı öncesi çeki listesi doğrulanmalıdır.",
        version_note="Taslak paketleme tahmini yerine onaylı son çeki listesi geçerlidir.",
        expected_ok=ok,
    )


def _build_vg32(rng: random.Random, boundary: bool) -> Case:
    # Duty + VAT cascading (compound): total = CIF * (1 + duty) * (1 + vat)
    cif = D(rng.choice([10000, 15000, 20000, 25000, 40000]))
    duty_p = D(rng.choice([8, 10, 12]))
    vat_p = D(rng.choice([10, 20]))
    duty_f = D(1) + duty_p / D(100)
    vat_f = D(1) + vat_p / D(100)
    ans = cif * duty_f * vat_f
    assert_close(ans / vat_f / duty_f, cif, label="VG32")
    limit = ans if boundary else ans + D(rng.choice([-4000, -1500, 2500, 5000]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG32", domain="13/11", topic="Gümrük vergisi ve KDV zincirleme matrahı",
        title="CIF bedel üzerinden vergili ithalat toplamı",
        params_text=[("CIF bedeli", f"{fmt_tr(cif, 2)} EUR"), ("Gümrük vergisi", f"%{fmt_tr(duty_p, 0)}"), ("KDV oranı", f"%{fmt_tr(vat_p, 0)}"), ("Ayrılan bütçe tavanı", f"{fmt_tr(limit, 2)} EUR")],
        missing_field="Gümrük vergisi", conflict_field="KDV oranı", conflict_alt_val=f"%{fmt_tr(D(20) if vat_p == D(10) else D(10), 0)}",
        numeric_answer=ans, unit="EUR", places=2, decision_label=dec,
        boundary_text=f"Vergili toplam tam bütçe sınırında ({fmt_tr(ans, 2)} EUR = {fmt_tr(limit, 2)} EUR); bütçeye uygundur.",
        formula_note="toplam = CIF × (1 + gümrük) × (1 + KDV)",
        reasoning_variants=[
            f"KDV, gümrük vergisi eklenmiş matrah üzerinden alınır (oranlar düz toplanmaz): gümrüklü bedel {fmt_tr(cif, 0)} × {fmt_tr(duty_f, 2)} = {fmt_tr(cif*duty_f, 2)} EUR; KDV dahil {fmt_tr(cif*duty_f, 2)} × {fmt_tr(vat_f, 2)} = {fmt_tr(ans, 2)} EUR. Ara Kontrol: düz toplam {fmt_tr(cif*(D(1)+(duty_p+vat_p)/D(100)), 2)} EUR eksik hesap verirdi. {fmt_tr(limit, 2)} EUR bütçe için {dec}.",
        ],
        conflict_answer=f"KDV oranı için %{fmt_tr(vat_p, 0)} ve alternatif oran çelişiyor; ödeme planı öncesi GTİP ve vergi kaydı doğrulanmalıdır.",
        version_note="Taslak vergi notu yerine onaylı güncel tarife kaydı esas alınır.",
        expected_ok=ok,
    )


def _build_vg33(rng: random.Random, boundary: bool) -> Case:
    # First Pass Yield (FPY %)
    tot = D(rng.choice([200, 250, 400, 500, 800, 1000]))
    defects = D(rng.choice([10, 15, 20, 25, 30, 40, 50]))
    good = tot - defects
    ans = good / tot * D(100)
    assert_close(tot * ans / D(100) + defects, tot, label="VG33")
    limit = ans if boundary else (ans + D(rng.choice(["-3", "2", "4"]))).quantize(D("0.01"))
    ok = ans >= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG33", domain="15", topic="İlk seferde doğru geçiş (FPY)",
        title="Kalite kontrol hattı FPY yüzdesi",
        params_text=[("Kontrole giren adet", f"{fmt_tr(tot, 0)} adet"), ("Tamire/rede ayrılan adet", f"{fmt_tr(defects, 0)} adet"), ("Hedef minimum FPY", f"%{fmt_tr(limit, 2)}")],
        missing_field="Tamire/rede ayrılan adet", conflict_field="Tamire/rede ayrılan adet", conflict_alt_val=f"{fmt_tr(defects + D(15), 0)} adet",
        numeric_answer=ans, unit="%", places=2, decision_label=dec,
        boundary_text=f"FPY tam hedef eşikte (%{fmt_tr(ans, 2)} = %{fmt_tr(limit, 2)}); şart sağlanmıştır.",
        formula_note="FPY = (toplam − hatalı) / toplam × 100",
        reasoning_variants=[
            f"İlk seferde sağlam geçen adet {fmt_tr(tot, 0)} − {fmt_tr(defects, 0)} = {fmt_tr(good, 0)}. FPY = {fmt_tr(good, 0)} / {fmt_tr(tot, 0)} × 100 = %{fmt_tr(ans, 2)}. Ara Kontrol: hata oranı %{fmt_tr(defects/tot*D(100), 2)} ile toplam %100 eder. Hedef %{fmt_tr(limit, 2)} için {dec}.",
        ],
        conflict_answer=f"Hatalı adet için {fmt_tr(defects, 0)} ve {fmt_tr(defects + D(15), 0)} kayıtları çelişiyor; FPY raporu öncesi kalite tutanağı doğrulanmalıdır.",
        version_note="Taslak sayım yerine onaylı final kalite kaydı kullanılır.",
        expected_ok=ok,
    )


def _build_vg34(rng: random.Random, boundary: bool) -> Case:
    # Two-stage series yield -> required gross input = ceil(target / (y1 * y2))
    y1_p = D(rng.choice([80, 90, 95]))
    y2_p = D(rng.choice([80, 90, 95]))
    y1, y2 = y1_p / D(100), y2_p / D(100)
    comb = y1 * y2
    inp_exact = D(rng.choice([500, 1000, 1500, 2000]))
    target = (inp_exact * comb).quantize(D("1"))
    ans = ceil_d(target / comb)
    assert_close(ans * comb >= target and D(1) or D(0), D(1), label="VG34")
    limit = ans if boundary else ans + D(rng.choice([-200, -100, 150, 300]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG34", domain="09/10", topic="İki aşamalı seri üretim verimi",
        title="Boyahane ve kesim verimlerinden gereken ham girdi",
        params_text=[("Hedef bitmiş miktar", f"{fmt_tr(target, 0)} adet"), ("1. aşama verimi", f"%{fmt_tr(y1_p, 0)}"), ("2. aşama verimi", f"%{fmt_tr(y2_p, 0)}"), ("Mevcut ham malzeme stoku", f"{fmt_tr(limit, 0)} adet")],
        missing_field="2. aşama verimi", conflict_field="1. aşama verimi", conflict_alt_val=f"%{fmt_tr(y1_p - D(5), 0)}",
        numeric_answer=ans, unit="adet", places=0, decision_label=dec,
        boundary_text=f"Gereken ham girdi tam stok sınırında ({fmt_tr(ans, 0)} = {fmt_tr(limit, 0)} adet); yeterlidir.",
        formula_note="girdi = yukarı_yuvarla(hedef / (y1 × y2))",
        reasoning_variants=[
            f"Seri verim çarpımsaldır: {fmt_tr(y1, 2)} × {fmt_tr(y2, 2)} = {fmt_tr(comb, 4)} (%{fmt_tr(comb*D(100), 2)}). Gereken girdi ceil({fmt_tr(target, 0)} / {fmt_tr(comb, 4)}) = {fmt_tr(ans, 0)} adet. Ara Kontrol: {fmt_tr(ans, 0)} × {fmt_tr(comb, 4)} = {fmt_tr(ans * comb, 1)} ≥ {fmt_tr(target, 0)}. Stok {fmt_tr(limit, 0)} adet olduğundan {dec}.",
        ],
        conflict_answer=f"1. aşama verimi için %{fmt_tr(y1_p, 0)} ve %{fmt_tr(y1_p - D(5), 0)} kayıtları çelişiyor; ham madde çekmeden önce verim doğrulanmalıdır.",
        version_note="Taslak verim tahmini yerine onaylı geçmiş parti ortalaması kullanılır.",
        expected_ok=ok,
    )


def _build_vg35(rng: random.Random, boundary: bool) -> Case:
    # Shift capacity days = ceil(order / (machines * shifts * hrs * rate))
    order = D(rng.choice([2400, 3600, 4800, 6000, 7200]))
    mach = D(rng.choice([4, 5, 6, 8]))
    shifts = D(rng.choice([1, 2]))
    hrs = D(8)
    rate = D(rng.choice([10, 12, 15, 20]))
    daily = mach * shifts * hrs * rate
    ans = ceil_d(order / daily)
    assert_close((ans * daily >= order and (ans - 1) * daily < order) and D(1) or D(0), D(1), label="VG35")
    limit = ans if boundary else ans + D(rng.choice([-2, -1, 1, 2]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG35", domain="10/14", topic="Vardiya kapasitesi ve teslim günü hesabı",
        title="Makine sayısı ve vardiya düzeninden üretim süresi",
        params_text=[("Sipariş adedi", f"{fmt_tr(order, 0)} adet"), ("Aktif makine sayısı", f"{fmt_tr(mach, 0)} makine"), ("Günlük vardiya (8 sa)", f"{fmt_tr(shifts, 0)} vardiya"), ("Makine başı hız", f"{fmt_tr(rate, 0)} adet/sa"), ("Kalan termin süresi", f"{fmt_tr(limit, 0)} gün")],
        missing_field="Makine başı hız", conflict_field="Aktif makine sayısı", conflict_alt_val=f"{fmt_tr(mach + D(2), 0)} makine",
        numeric_answer=ans, unit="gün", places=0, decision_label=dec,
        boundary_text=f"Üretim süresi tam termin sınırında ({fmt_tr(ans, 0)} gün = {fmt_tr(limit, 0)} gün); yetişir.",
        formula_note="gün = yukarı_yuvarla(sipariş / (makine × vardiya × 8 × hız))",
        reasoning_variants=[
            f"Günlük kapasite {fmt_tr(mach, 0)} × {fmt_tr(shifts, 0)} × 8 × {fmt_tr(rate, 0)} = {fmt_tr(daily, 0)} adet/gün. Gerekli gün: ceil({fmt_tr(order, 0)} / {fmt_tr(daily, 0)}) = {fmt_tr(ans, 0)} gün. Ara Kontrol: {fmt_tr(ans, 0)} × {fmt_tr(daily, 0)} = {fmt_tr(ans*daily, 0)} ≥ {fmt_tr(order, 0)} adet. Termin {fmt_tr(limit, 0)} gün olduğu için {dec}.",
        ],
        conflict_answer=f"Aktif makine sayısı için {fmt_tr(mach, 0)} ve {fmt_tr(mach + D(2), 0)} kayıtları çelişiyor; termin sözü vermeden önce makine planı doğrulanmalıdır.",
        version_note="Eski vardiya taslağı yerine onaylı güncel üretim çizelgesi geçerlidir.",
        expected_ok=ok,
    )


def _build_vg36(rng: random.Random, boundary: bool) -> Case:
    # Woven fabric weight estimate from warp/weft density (ends/cm, picks/cm, tex, crimp 5%)
    epi_cm = D(rng.choice([20, 24, 28, 30, 32]))
    ppi_cm = D(rng.choice([18, 20, 24, 26]))
    tex_w = D(rng.choice([15, 20, 25, 30]))
    tex_f = D(rng.choice([15, 20, 25, 30]))
    crimp = D("1.05")
    # threads per cm * 100 = threads per m; each 1m thread weighs tex/1000 g -> (density_cm * tex) / 10 g/m^2
    gsm = (epi_cm * tex_w + ppi_cm * tex_f) * crimp / D(10)
    assert_close(gsm * D(10) / crimp, epi_cm * tex_w + ppi_cm * tex_f, label="VG36")
    limit = gsm if boundary else (gsm + D(rng.choice(["-25", "-10", "15", "30"]))).quantize(D("0.1"))
    ok = gsm <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG36", domain="05", topic="Çözgü-atkı sıklığından dokuma gramaj tahmini",
        title="Sıklık ve iplik numarasından dokuma g/m² hesabı",
        params_text=[("Çözgü sıklığı", f"{fmt_tr(epi_cm, 0)} tel/cm"), ("Çözgü numarası", f"{fmt_tr(tex_w, 0)} tex"), ("Atkı sıklığı", f"{fmt_tr(ppi_cm, 0)} tel/cm"), ("Atkı numarası", f"{fmt_tr(tex_f, 0)} tex"), ("Kıvrım çarpanı", "1,05"), ("Maksimum hedef gramaj", f"{fmt_tr(limit, 2)} g/m²")],
        missing_field="Atkı sıklığı", conflict_field="Çözgü sıklığı", conflict_alt_val=f"{fmt_tr(epi_cm + D(4), 0)} tel/cm",
        numeric_answer=gsm, unit="g/m²", places=2, decision_label=dec,
        boundary_text=f"Tahmini gramaj tam hedef sınırında ({fmt_tr(gsm, 2)} = {fmt_tr(limit, 2)} g/m²); uygundur.",
        formula_note="GSM = (çözgü_sıklık×tex_w + atkı_sıklık×tex_f) × 1,05 / 10",
        reasoning_variants=[
            f"1 cm'de n tel varsa 1 m'de 100n tel vardır ve 1 m iplik tex/1000 g gelir; yani katkı n×tex/10 g/m² olur. Kıvrım dahil: ({fmt_tr(epi_cm,0)}×{fmt_tr(tex_w,0)} + {fmt_tr(ppi_cm,0)}×{fmt_tr(tex_f,0)}) × 1,05 / 10 = {fmt_tr(gsm, 2)} g/m². Ara Kontrol: kıvrımsız toplam {fmt_tr((epi_cm*tex_w+ppi_cm*tex_f)/D(10), 2)} g/m² ve %5 fazlası {fmt_tr(gsm, 2)} g/m². {fmt_tr(limit, 2)} g/m² sınırı için {dec}.",
        ],
        conflict_answer=f"Çözgü sıklığı için {fmt_tr(epi_cm, 0)} ve {fmt_tr(epi_cm + D(4), 0)} tel/cm kayıtları çelişiyor; gramaj tahmini öncesi kumaş analizi doğrulanmalıdır.",
        version_note="Taslak reçete tahmini yerine onaylı lup sayımı esas alınır.",
        expected_ok=ok,
    )


def _build_vg37(rng: random.Random, boundary: bool) -> Case:
    # Energy & carbon footprint: kg * kWh_per_kg * kgCO2_per_kWh
    kg = D(rng.choice([500, 800, 1000, 1200, 1500]))
    kwh_kg = D(rng.choice(["1.2", "1.5", "2.0", "2.4", "3.0"]))
    ef = D(rng.choice(["0.40", "0.45", "0.50"]))
    kwh = kg * kwh_kg
    ans = kwh * ef
    assert_close(ans / ef / kwh_kg, kg, label="VG37")
    limit = ans if boundary else ans + D(rng.choice([-400, -150, 200, 500]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG37", domain="18", topic="Parti enerji ve karbon ayak izi hesabı",
        title="Üretim enerjisinden toplam CO₂e emisyonu",
        params_text=[("Parti kütlesi", f"{fmt_tr(kg, 0)} kg"), ("Özgül enerji tüketimi", f"{fmt_tr(kwh_kg, 2)} kWh/kg"), ("Emisyon faktörü", f"{fmt_tr(ef, 2)} kgCO₂e/kWh"), ("Parti emisyon tavanı", f"{fmt_tr(limit, 2)} kgCO₂e")],
        missing_field="Emisyon faktörü", conflict_field="Özgül enerji tüketimi", conflict_alt_val=f"{fmt_tr(kwh_kg + D('0.5'), 2)} kWh/kg",
        numeric_answer=ans, unit="kgCO₂e", places=2, decision_label=dec,
        boundary_text=f"Emisyon tam tavan sınırında ({fmt_tr(ans, 2)} = {fmt_tr(limit, 2)} kgCO₂e); uygundur.",
        formula_note="CO2e = kütle(kg) × kWh/kg × emisyon_faktörü",
        reasoning_variants=[
            f"Önce toplam elektrik: {fmt_tr(kg, 0)} × {fmt_tr(kwh_kg, 2)} = {fmt_tr(kwh, 0)} kWh. Emisyon: {fmt_tr(kwh, 0)} × {fmt_tr(ef, 2)} = {fmt_tr(ans, 2)} kgCO₂e. Ara Kontrol: kg başı emisyon {fmt_tr(kwh_kg*ef, 3)} kgCO₂e/kg × {fmt_tr(kg, 0)} kg = {fmt_tr(ans, 2)} kgCO₂e. {fmt_tr(limit, 2)} kgCO₂e sınırı için {dec}.",
        ],
        conflict_answer=f"Özgül enerji tüketimi için {fmt_tr(kwh_kg, 2)} ve {fmt_tr(kwh_kg + D('0.5'), 2)} kWh/kg kayıtları çelişiyor; raporlama öncesi sayaç kaydı doğrulanmalıdır.",
        version_note="Taslak katsayı yerine onaylı yıllık şebeke emisyon faktörü kullanılır.",
        expected_ok=ok,
    )


def _build_vg38(rng: random.Random, boundary: bool) -> Case:
    # Inverse proportion staffing: ops1 * days1 = ops2 * days2
    ops1 = D(rng.choice([4, 6, 8, 10, 12]))
    days1 = D(rng.choice([6, 9, 10, 12, 15]))
    work = ops1 * days1
    ops2 = D(rng.choice([d for d in [3, 4, 5, 6, 8, 10, 12, 15, 20] if d != int(ops1) and work % D(d) == 0]))
    ans = work / ops2
    assert_close(ans * ops2, work, label="VG38")
    limit = ans if boundary else ans + D(rng.choice([-2, -1, 1, 3]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG38", domain="10/14", topic="Ters orantılı işgücü ve süre hesabı",
        title="Ekip büyüklüğü değişikliğinde iş tamamlanma günü",
        params_text=[("Mevcut ekip", f"{fmt_tr(ops1, 0)} operatör"), ("Mevcut süre", f"{fmt_tr(days1, 0)} gün"), ("Yeni ekip", f"{fmt_tr(ops2, 0)} operatör"), ("Hedef teslim sınırı", f"{fmt_tr(limit, 0)} gün")],
        missing_field="Yeni ekip", conflict_field="Mevcut süre", conflict_alt_val=f"{fmt_tr(days1 + D(3), 0)} gün",
        numeric_answer=ans, unit="gün", places=0, decision_label=dec,
        boundary_text=f"Yeni süre tam teslim sınırında ({fmt_tr(ans, 0)} = {fmt_tr(limit, 0)} gün); yetişir.",
        formula_note="yeni_gün = (eski_kişi × eski_gün) / yeni_kişi",
        reasoning_variants=[
            f"Toplam iş sabit = {fmt_tr(ops1, 0)} × {fmt_tr(days1, 0)} = {fmt_tr(work, 0)} kişi-gün (ters orantı, doğru orantı kurulmaz). {fmt_tr(ops2, 0)} operatörle {fmt_tr(work, 0)} / {fmt_tr(ops2, 0)} = {fmt_tr(ans, 0)} gün sürer. Ara Kontrol: {fmt_tr(ops2, 0)} × {fmt_tr(ans, 0)} = {fmt_tr(work, 0)} kişi-gün. Sınır {fmt_tr(limit, 0)} gün olduğundan {dec}.",
        ],
        conflict_answer=f"Mevcut süre için {fmt_tr(days1, 0)} ve {fmt_tr(days1 + D(3), 0)} gün kayıtları çelişiyor; işgücü planlaması öncesi iş emri doğrulanmalıdır.",
        version_note="Taslak tahmin yerine onaylı geçmiş iş etüdü süresi esas alınır.",
        expected_ok=ok,
    )


def _build_vg39(rng: random.Random, boundary: bool) -> Case:
    # Quadratic/sqrt scaling in pipe/tube cross-section (STRICTLY non-textile-Tex domain so VG04 stays 100% OOD!)
    r1 = D(rng.choice([2, 3, 4, 5]))
    k = D(rng.choice([2, 3, 4]))
    area_ratio = k * k  # exact perfect square!
    ans = r1 * k
    assert_close((ans / r1) ** 2, area_ratio, label="VG39")
    limit = ans if boundary else ans + D(rng.choice([-3, -1, 2, 4]))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    return Case(
        family="VG39", domain="14", topic="Silindirik boru/tüp kesit alanı ve çap ölçekleme",
        title="Akış alanı oranından gereken yeni boru yarıçapı",
        params_text=[("Mevcut yarıçap (r₁)", f"{fmt_tr(r1, 0)} cm"), ("Hedef kesit alanı oranı (A₂/A₁)", f"{fmt_tr(area_ratio, 0)} kat"), ("Maksimum montaj yarıçapı", f"{fmt_tr(limit, 2)} cm")],
        missing_field="Hedef kesit alanı oranı (A₂/A₁)", conflict_field="Mevcut yarıçap (r₁)", conflict_alt_val=f"{fmt_tr(r1 + D(1), 0)} cm",
        numeric_answer=ans, unit="cm", places=2, decision_label=dec,
        boundary_text=f"Gereken yarıçap tam montaj sınırında ({fmt_tr(ans, 2)} = {fmt_tr(limit, 2)} cm); sığmaktadır.",
        formula_note="r₂ = r₁ × √(A₂ / A₁)",
        reasoning_variants=[
            f"Daire alanı yarıçapın karesiyle orantılıdır (A = πr²). Alan {fmt_tr(area_ratio, 0)} katına çıktığında yarıçap √{fmt_tr(area_ratio, 0)} = {fmt_tr(k, 0)} katına çıkar (doğrudan {fmt_tr(area_ratio, 0)} ile çarpılmaz). r₂ = {fmt_tr(r1, 0)} × {fmt_tr(k, 0)} = {fmt_tr(ans, 2)} cm. Ara Kontrol: ({fmt_tr(ans, 2)} / {fmt_tr(r1, 0)})² = {fmt_tr(k, 0)}² = {fmt_tr(area_ratio, 0)}. Sınır {fmt_tr(limit, 2)} cm için {dec}.",
        ],
        conflict_answer=f"Mevcut yarıçap için {fmt_tr(r1, 0)} ve {fmt_tr(r1 + D(1), 0)} cm kayıtları çelişiyor; parça siparişi öncesi teknik ölçüm doğrulanmalıdır.",
        version_note="Taslak çizim ölçüsü yerine onaylı güncel tesisat planı esas alınır.",
        expected_ok=ok,
    )


def _build_vg40(rng: random.Random, boundary: bool) -> Case:
    # Net unit price after two sequential discounts: p_net = p * (1 - d1) * (1 - d2)
    p = D(rng.choice([100, 120, 150, 200, 250]))
    d1_p = D(rng.choice([10, 15, 20]))
    d2_p = D(rng.choice([5, 10]))
    f1, f2 = D(1) - d1_p / D(100), D(1) - d2_p / D(100)
    ans = p * f1 * f2
    assert_close(ans / f2 / f1, p, label="VG40")
    limit = ans if boundary else (ans + D(rng.choice(["-10", "8", "15"]))).quantize(D("0.01"))
    ok = ans <= limit
    dec = "koşul sağlanıyor" if ok else "koşul sağlanmıyor"
    eff_disc = (D(1) - f1 * f2) * D(100)
    return Case(
        family="VG40", domain="11/12", topic="Ardışık iskonto sonrası net birim fiyat",
        title="Toplu alım ve peşin iskonto sonrası net teklif",
        params_text=[("Liste fiyatı", f"{fmt_tr(p, 2)} TL/adet"), ("Miktar iskontosu", f"%{fmt_tr(d1_p, 0)}"), ("Peşin ödeme iskontosu", f"%{fmt_tr(d2_p, 0)}"), ("Hedef birim fiyat tavanı", f"{fmt_tr(limit, 2)} TL/adet")],
        missing_field="Peşin ödeme iskontosu", conflict_field="Miktar iskontosu", conflict_alt_val=f"%{fmt_tr(d1_p + D(5), 0)}",
        numeric_answer=ans, unit="TL/adet", places=2, decision_label=dec,
        boundary_text=f"Net teklif tam hedef fiyat sınırında ({fmt_tr(ans, 2)} = {fmt_tr(limit, 2)} TL/adet); onaylanabilir.",
        formula_note="net = liste × (1 − d1) × (1 − d2)",
        reasoning_variants=[
            f"Ardışık iskontolar toplanmaz, çarpımsal uygulanır: net = {fmt_tr(p, 2)} × {fmt_tr(f1, 2)} × {fmt_tr(f2, 2)} = {fmt_tr(ans, 2)} TL/adet (efektif indirim %{fmt_tr(eff_disc, 2)}, düz %{fmt_tr(d1_p+d2_p, 0)} değil). Ara Kontrol: {fmt_tr(ans, 2)} ÷ {fmt_tr(f1*f2, 4)} = {fmt_tr(p, 2)} TL. Tavan {fmt_tr(limit, 2)} TL/adet için {dec}.",
        ],
        conflict_answer=f"Miktar iskontosu için %{fmt_tr(d1_p, 0)} ve %{fmt_tr(d1_p + D(5), 0)} kayıtları çelişiyor; sipariş onayı öncesi güncel teklif doğrulanmalıdır.",
        version_note="Taslak fiyat notu yerine imzalı proforma teklifi esas alınır.",
        expected_ok=ok,
    )


BUILDERS_EXT = [
    _build_vg21, _build_vg22, _build_vg23, _build_vg24, _build_vg25,
    _build_vg26, _build_vg27, _build_vg28, _build_vg29, _build_vg30,
    _build_vg31, _build_vg32, _build_vg33, _build_vg34, _build_vg35,
    _build_vg36, _build_vg37, _build_vg38, _build_vg39, _build_vg40,
]


def _render_ext_row(case: Case, state: str, rng: random.Random, idx: int) -> dict:
    # Build user prompt & assistant gold response (consistent with verified_gen.py schema!)
    params = list(case.params_text)
    if state == "missing":
        params = [(k, v) for k, v in params if k != case.missing_field]
        user = f"{case.title}. " + ". ".join(f"{k} ({v})" for k, v in params) + "."
        ans = f"{case.missing_field} alanı eksik olduğu için bu hesap kesinleştirilemez. Doğru sonucu verebilmem için {case.missing_field.lower()} değerini paylaşır mısınız?"
    elif state == "conflict":
        extra = f"{case.conflict_field} ikinci kayıtta ({case.conflict_alt_val})"
        user = f"{case.title}. " + ". ".join(f"{k} ({v})" for k, v in params) + f". {extra}."
        ans = case.conflict_answer
    elif state == "irrelevant_change":
        d_k, d_v1, d_v2 = rng.choice(DISTRACTORS)
        user = f"{case.title}. " + ". ".join(f"{k} ({v})" for k, v in params) + f". {d_k} ({d_v1} yerine {d_v2})."
        rv = rng.choice(case.reasoning_variants)
        ans = f"{d_k.capitalize()} değişikliği sonucu etkilemez. {rv}\n\nSonuç: {fmt_tr(case.numeric_answer, case.places)} {case.unit}; {case.decision_label}."
    elif state == "invalid_version":
        user = f"{case.title}. " + ". ".join(f"{k} ({v})" for k, v in params) + ". Taslak not farklı bir eski değer içeriyor."
        rv = rng.choice(case.reasoning_variants)
        ans = f"{case.version_note} {rv}\n\nSonuç: {fmt_tr(case.numeric_answer, case.places)} {case.unit}; {case.decision_label}."
    elif state == "boundary":
        user = f"{case.title}. " + ". ".join(f"{k} ({v})" for k, v in params) + "."
        rv = rng.choice(case.reasoning_variants)
        ans = f"{case.boundary_text} {rv}\n\nSonuç: {fmt_tr(case.numeric_answer, case.places)} {case.unit}; {case.decision_label}."
    else:
        user = f"{case.title}. " + ". ".join(f"{k} ({v})" for k, v in params) + "."
        rv = rng.choice(case.reasoning_variants)
        ans = f"{rv}\n\nSonuç: {fmt_tr(case.numeric_answer, case.places)} {case.unit}; {case.decision_label}."

    return {
        "id": f"{case.family}-{idx:04d}-{state}",
        "family": case.family,
        "domain": case.domain,
        "topic": case.topic,
        "state": state,
        "origin": "synthetic_decimal_verified_ext",
        "license_verified": True,
        "source_licenses": ["original-synthetic"],
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": ans},
        ],
        "verifier": {
            "expected_numeric": None if state in ("missing", "conflict") else str(case.numeric_answer),
            "places": case.places,
            "unit": case.unit,
            "decision": None if state in ("missing", "conflict") else case.decision_label,
            "missing_field": case.missing_field if state == "missing" else None,
            "conflict_field": case.conflict_field if state == "conflict" else None,
            "formula": case.formula_note,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/verified_ext_v1")
    ap.add_argument("--seeds-per-family", type=int, default=140)
    ap.add_argument("--seed", type=int, default=20261223)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Leak guards: eval_holdout.jsonl + hash-only sealed_holdout.jsonl (never print/copy sealed content!)
    val_norms, val_ng = set(), []
    for l in (VAL_PATH.open(encoding="utf-8") if VAL_PATH.exists() else []):
        if not l.strip():
            continue
        u = json.loads(l)["messages"][0]["content"]
        val_norms.add(tr_norm(u))
        val_ng.append(ngrams(u, 5))
    locked_hashes, locked_masked = set(), set()
    for l in (LOCKED_PATH.open(encoding="utf-8") if LOCKED_PATH.exists() else []):
        if not l.strip():
            continue
        u = json.loads(l)["messages"][0]["content"]
        locked_hashes.add(hashlib.sha256(tr_norm(u).encode()).hexdigest())
        locked_masked.add(hashlib.sha256(mask_numbers(u).encode()).hexdigest())

    seen_prompts = set()
    train_rows, val_rows = [], []
    gold_ok, mismatch = 0, 0
    leaks = {"val_exact": 0, "val_ngram60": 0, "locked_exact": 0, "locked_masked": 0, "dup": 0}
    state_dist = {}

    for b in BUILDERS_EXT:
        for i in range(a.seeds_per_family):
            st = _pick_state(rng)
            try:
                c = b(rng, boundary=(st == "boundary"))
            except ValueError:
                mismatch += 1
                continue
            row = _render_ext_row(c, st, rng, i)
            u = row["messages"][0]["content"]
            un = tr_norm(u)
            if un in seen_prompts:
                leaks["dup"] += 1
                continue
            if un in val_norms:
                leaks["val_exact"] += 1
                continue
            ung = ngrams(u, 5)
            if any(jaccard(ung, vg) >= 0.60 for vg in val_ng):
                leaks["val_ngram60"] += 1
                continue
            if hashlib.sha256(un.encode()).hexdigest() in locked_hashes:
                leaks["locked_exact"] += 1
                continue
            if hashlib.sha256(mask_numbers(u).encode()).hexdigest() in locked_masked:
                leaks["locked_masked"] += 1
                continue
            sc = score_grpo_reward(row, row["messages"][1]["content"], eos_stopped=True)
            if sc["reward"] < 0.999:
                # Print first diagnostic if any format quirk occurs
                if mismatch < 3:
                    print("GOLD_WARN", row["id"], st, sc, "ANS:", row["messages"][1]["content"][:180])
                mismatch += 1
                continue
            seen_prompts.add(un)
            gold_ok += 1
            state_dist[st] = state_dist.get(st, 0) + 1
            if i < 6:
                val_rows.append(row)
            else:
                train_rows.append(row)

    (out_dir / "vg_ext_train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (out_dir / "vg_ext_val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    manifest = {
        "seed": a.seed,
        "families": len(BUILDERS_EXT),
        "counts": {"train": len(train_rows), "val": len(val_rows), "gold_ok": gold_ok, "mismatch": mismatch},
        "state_dist": state_dist,
        "leak_stats": leaks,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
