# `Bilge-9B-base` Türkçe Akıl Yürütme Post-Training, EOS Kalibrasyonu ve Doğrulayıcılı GRPO Paketi

`BILGEM-AI/Bilge-9B-base` (`80a1afcddd45b33cebad7924d3233316d33dde88`) üzerinde Türkçe matematiksel/endüstriyel akıl yürütme, `16 KB fp32` bağsız `lm_head` EOS kalibrasyonu, `Decimal` doğrulayıcılı 40 problem ailesi (`VG01–VG40`), saf PyTorch satır içi (inline) GRPO/RLVR eğitimi ve BF16 değerlendirme makbuzları.

> *Bilge ile geliştirilmiştir / Built with Bilge* — [bilge.gov.tr/license](https://bilge.gov.tr/license)  
> Bağımsız topluluk çalışmasıdır (`bilge-community-1.0`); TÜBİTAK veya TÜBİTAK BİLGEM ile resmî bağı yoktur ve kurum tarafından onaylanmamıştır.

## Depo İçeriği

| Yol | Açıklama |
|---|---|
| [`scripts/diagnose_bilge_eos.py`](scripts/diagnose_bilge_eos.py) | `Bilge-9B-base` için `tie_word_embeddings=False`, özel token ve `repetition_penalty=1.1` (`~19,6` logit EOS cezası) tanılama betiği. |
| [`templates/bilge_chat_template.jinja`](templates/bilge_chat_template.jinja) | `<|im_start|>`, `<|im_end|>`, `<think>` ve `<tool_call>` uyumlu ChatML Jinja şablonu. |
| [`generators/verified_gen.py`](generators/verified_gen.py) | `VG01–VG20`: Çift cebirsel sağlamalı, saf `Decimal` Türkçe endüstriyel/matematik veri üreteci ve GRPO ödül fonksiyonu (`VAL_OOD` / `TEST_OOD` ayrımıyla). |
| [`generators/verified_gen_ext.py`](generators/verified_gen_ext.py) | `VG21–VG40`: OOD ailelerinden tamamen ayrık 20 ek Türkçe mühendislik, maliyet, stok ve kalite kontrol ailesi. |
| [`scripts/train_s1s2_grpo.py`](scripts/train_s1s2_grpo.py) | Tek oturumda 3 aşamalı (`Stage 1 -> Stage 2 -> Inline GRPO`) BF16 eğitim betiği (`16 KB fp32 lm_head_eos_row.pt` + `disable_adapter()` sıfır-kopya referans politikası). |
| [`scripts/train_s2v2_grpo_v2.py`](scripts/train_s2v2_grpo_v2.py) | Kayıtlı `Stage 1` üzerine `Stage 2 + GRPO` (`--require-think`, döngü cezası `-0.5`, `--smoke`, CUDA ve AMD ROCm `resolve_optim` uyumlu). |
| [`scripts/eval_s1s2.py`](scripts/eval_s1s2.py) | `zonay_50` EOS/NLL, `GSM8K-TR`, epistemik `missing`/`conflict`/`over-ask` ve `VG` ID/OOD değerlendiricisi (`repetition_penalty=1.0`). |
| [`scripts/contamination_gate.py`](scripts/contamination_gate.py) | Eğitim öncesi birebir, sayı-maskeli SHA-256 ve 5-gram Jaccard (`>= 0.60`) benchmark sızıntı kapısı. |
| [`scripts/translate_distill_pilot.py`](scripts/translate_distill_pilot.py) | Korunmuş LaTeX/JSON/`<think>` yer tutucu ve `Decimal` doğrulamalı EN→TR çeviri-damıtma denetim betiği. |
| [`scripts/reload_v01.py`](scripts/reload_v01.py) · [`scripts/reload_v02_chain.py`](scripts/reload_v02_chain.py) | Hugging Face'te yayınlanan `v0.1` ve `v0.2` adaptör zincirlerini BF16 olarak yükleme ve çalıştırma betikleri. |
| [`slurm/`](slurm/) · [`scripts/rocm_h100_smoke.py`](scripts/rocm_h100_smoke.py) | `LUMI-G` (AMD MI250X ROCm) ve `TRUBA` (`kolyoz-cuda` H100) Slurm şablonları ile `<15 sn` çekirdek duman testi. |
| [`reports/BILGE_POSTTRAIN_AUDIT_REPORT.md`](reports/BILGE_POSTTRAIN_AUDIT_REPORT.md) | Teknik bulgular, ham çıktı hata analizi, `Bilge-gemma3-27b-translate` 20 satır denetimi ve [`reports/receipts/`](reports/receipts/) SHA-256 makbuzları. |
| [`notebooks/bilge_9b_posttrain_eval_colab.ipynb`](notebooks/bilge_9b_posttrain_eval_colab.ipynb) | Google Colab üzerinde tek tıkla doğrulama ve `v0.2` çıkarım defteri. |

## BF16 Sonuç Özeti (`NVIDIA L4`, `repetition_penalty=1.0`)

Baz model: `BILGEM-AI/Bilge-9B-base` (`rev: 80a1afcddd45b33cebad7924d3233316d33dde88`, `bfloat16`). Ayrıntılı makbuzlar: [`reports/receipts/`](reports/receipts/).

| Sürüm / Aşama | `zonay_50` EOS | `GSM8K-TR-100`* | Teknik Alan `mean NLL` / `EOS` / `over-ask` | `vg_val_id` (Sayısal / Ödül) | `vg_val_ood` (Sayısal / Ödül) | Eksik / Çelişki Yakalama |
|---|---:|---:|---:|---:|---:|---:|
| **`v0.1` — Stage 1** (`r=64`, `%100 Apache-2.0/MIT`) | `100,0%` | `59,0%` | `2,717` / `95,8%` / `0/11` | `34,1%` / `0,659` | `27,3%` / `0,653` | `18%` / `0%` |
| **Stage 1 → Stage 2 → GRPO (`v1`)** (`14` aile, `151` upd) | `100,0%` | `55,0%` | `2,862` / `91,7%` / `1/11` | **`88,6%`** / **`0,967`** | **`31,8%`** / **`0,800`** | **`100%` / `100%`** |
| **`v0.2` — Stage 1 → Stage 2 v2 → GRPO v2** (`34` aile + `%42` replay, `200` upd) | **`100,0%`** | **`61,0%`** | **`2,166`** / **`95,8%`** / **`0/11`** | `45,5%` / `0,834` | `22,7%` / `0,773` | **`100%` / `100%`** |

*\*Not: `GSM8K-TR-100`, deney döngüsünde sabit tutulan 100 soruluk test alt kümesidir; tam 1.319 soruluk `GSM8K-TR test` split sonucu değildir.*

## Yayınlanan Modeller, Tartışmalar ve Teknik Yazı

* **Hugging Face Adaptörleri (`bilge-community-1.0`):**
  * `v0.1` (`Stage 1`, `%100 Apache-2.0/MIT` eğitim verisi): https://huggingface.co/GencoDiv/novicera-tr-math-bilge9b-lora-v0.1
  * `v0.2` (`Stage 2 v2 + Inline GRPO v2` zinciri): https://huggingface.co/GencoDiv/novicera-tr-reasoning-bilge9b-lora-v0.2
* **Hugging Face Topluluk Katkıları:**
  * `BILGEM-AI/Bilge-9B-base` PR #9 (ham logit ve `repetition_penalty=1.0` doğrulaması): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/9
  * `BILGEM-AI/Bilge-9B-base` Discussion #23 (`chat_template.jinja` ve bağsız `lm_head` EOS kalibrasyonu): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/23
  * `BILGEM-AI/BILGE-Wiki-Tr-Plus` Discussion #2 (lisans meta verisi notu): https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus/discussions/2
* **Teknik Makale (Türkçe):** https://novicera.com/blog/bilge-9b-base-turkce-matematik-lora/

## Hızlı Başlangıç

```bash
# 1. GPU veya HF token gerektirmeyen yerel doğrulamalar (<3 saniye)
pytest -q generators/test_verified_gen.py
python3 scripts/translate_distill_pilot.py --selftest

# 2. 40 ailelik (VG01-VG40) Decimal doğrulamalı Türkçe veri setini üret
python3 generators/verified_gen.py --out-dir ./data/verified_v1 --seeds-per-family 180
python3 generators/verified_gen_ext.py --out-dir ./data/verified_ext_v1 --seeds-per-family 140

# 3. Bilge-9B-base yapılandırma ve EOS logit tanılama (BF16 GPU varsa --with-model ekleyin)
python3 scripts/diagnose_bilge_eos.py

# 4. Yayınlanan v0.1 veya v0.2 adaptör zincirini BF16 GPU üzerinde çalıştır
python3 scripts/reload_v01.py
python3 scripts/reload_v02_chain.py
```

## Lisans ve Marka Politikası

* Bu depodaki özgün Python betikleri ve sentetik veri üreteçleri [`LICENSE`](LICENSE) (**Apache-2.0**) kapsamındadır.
* `BILGEM-AI/Bilge-9B-base` baz modeli ve türetilmiş model ağırlıkları [`BILGE_COMMUNITY_LICENSE.txt`](BILGE_COMMUNITY_LICENSE.txt) (**`bilge-community-1.0`**), [`NOTICE`](NOTICE) ve [`TRADEMARK.md`](TRADEMARK.md) koşullarına tabidir (`https://bilge.gov.tr/license`).
