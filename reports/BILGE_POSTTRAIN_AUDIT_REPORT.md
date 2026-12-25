# `BILGEM-AI/Bilge-9B-base` Post-Training, EOS Kalibrasyonu ve Doğrulayıcılı GRPO Denetim Raporu

> *Bilge ile geliştirilmiştir / Built with Bilge* — [bilge.gov.tr/license](https://bilge.gov.tr/license)  
> Bağımsız topluluk çalışmasıdır; TÜBİTAK veya TÜBİTAK BİLGEM ile resmî bağı yoktur ve kurum tarafından onaylanmamıştır.  
> Tanılama betiği: [`scripts/diagnose_bilge_eos.py`](../scripts/diagnose_bilge_eos.py) · Ham eğitim/ölçüm makbuzları: [`reports/receipts/`](receipts/)

---

## 1. Baz Model Yapısal Bulguları (`Bilge-9B-base@80a1afc...`)

1. **`repetition_penalty=1.1` EOS Bastırma Mekanizması:**
   * Baz modelin `generation_config.json` dosyasında varsayılan `repetition_penalty = 1.1` tanımlıdır.
   * ChatML formatında kullanıcı mesajı `<|im_end|>` (`token_id = 1`) ile bittiği için `<|im_end|>` bağlamda hâlihazırda yer alır.
   * `Bilge-9B-base`'in son katman ham logit ölçeği yüksek olduğundan (`~216–228`), `repetition_penalty = 1.1` pozitif logitleri `1.1`'e böler ve `<|im_end|>` token'ına **`~19,6 – 20,7` logit puanı ceza** uygular (`216 / 1.1 = 196.36`).
   * Sonuç: Çok turlu veya ChatML şablonlu çıkarımda model `<|im_end|>` üretemez (`0/24` EOS) ve `max_new_tokens` sınırına kadar devam eder. **Çözüm:** Çıkarım ve RLVR/GRPO rollout aşamalarının tamamında `repetition_penalty = 1.0` zorunlu tutulmalıdır ([`BILGEM-AI/Bilge-9B-base` PR #9](https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/9)).
2. **Bağsız Çıkış Katmanı (`tie_word_embeddings = false`) ve 24 GB GPU'da `16 KB` `fp32` EOS Satır Yaması:**
   * `Bilge-9B-base` (`Qwen3ForCausalLM`, `hidden_size = 4096`), giriş gömmeleri ile `lm_head` ağırlıklarını paylaşmaz (`tie_word_embeddings = false`).
   * Yalnızca dikkat/MLP projeksiyonlarına (`q/k/v/o/gate/up/down_proj`) LoRA takıldığında `<|im_end|>` çıkış vektörü baz modelin ön-eğitim dağılımında kalır; tam `modules_to_save=["lm_head"]` ise optimizer durumlarıyla birlikte 22–24 GB (`NVIDIA L4`) belleğini aşar.
   * **Çözüm ([`scripts/train_s1s2_grpo.py`](../scripts/train_s1s2_grpo.py)):** `< 35 GB` GPU'larda yalnızca `lm_head.weight[eos_id]` satırına `4096` elemanlı (`16 KB`) bir `fp32` delta vektörü (`bilge_eos_delta`) kancalanır, eğitim sonunda baz satıra gömülüp `lm_head_eos_row.pt` olarak kaydedilir. Bu yöntemle `NVIDIA L4` (tepe `22,30 GB` VRAM) üzerinde **`zonay_50` EOS oranı `%100,0` (`50/50`)** seviyesine ulaşmıştır ([Discussion #23](https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/23)).
3. **Sohbet Şablonu (`chat_template.jinja`):**
   * Baz model sözlüğünde `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>` özel token'ları tanımlı olmakla birlikte `tokenizer_config.json` içinde varsayılan `chat_template` yer almaz. Uyumlu Jinja şablonu [`templates/bilge_chat_template.jinja`](../templates/bilge_chat_template.jinja) altında verilmiştir.

---

## 2. `Decimal` Doğrulayıcılı 40 Türkçe Hesap ve Epistemik Kalibrasyon Ailesi (`VG01–VG40`)

Şablon ezberini ve eksik veride uydurma cevap (halüsinasyon) veya tam veride gereksiz soru sorma (`over-ask`) davranışlarını ölçmek için saf `decimal.Decimal` (`prec=34`) aritmetiğiyle çalışan 40 problem ailesi geliştirilmiştir ([`generators/verified_gen.py`](../generators/verified_gen.py), [`generators/verified_gen_ext.py`](../generators/verified_gen_ext.py)):

* **Çift cebirsel doğrulama:** Her üretilen örnek hem birincil formülle hem bağımsız ters/alternatif cebirsel sağlamayla kontrol edilir (`0` uyuşmazlık).
* **6 epistemik durum:** `%75` hesaplanabilir (`clean`, `distractor`, `unit_shift`, `boundary`), `%25` durması gereken (`missing` — eksik alanı sormalı ve sayı uydurmamalı; `conflict` — iki kayıttaki çelişkiyi bildirmeli).
* **Katı aile ayrımı (OOD):**
  * Doğrulama OOD aileleri (`VAL_OOD`, eğitimde hiç görülmez): `VG07`, `VG13`, `VG19`.
  * Mühürlü test OOD aileleri (`TEST_OOD`, eğitim ve doğrulamada hiç görülmez): `VG04`, `VG11`, `VG17`.

---

## 3. Üç Aşamalı BF16 Eğitim ve Satır İçi (Inline) GRPO Sonuçları (`NVIDIA L4`)

Tüm koşular `BILGEM-AI/Bilge-9B-base@80a1afcddd45b33cebad7924d3233316d33dde88` üzerinde `bfloat16`, `repetition_penalty=1.0` ve SHA-256 doğrulamalı makbuzlarla gerçekleştirilmiştir. Satır içi GRPO aşaması `model.disable_adapter()` ile birleştirilmiş `Stage 1 + Stage 2` politikasını **sıfır ek 9B model kopyasıyla** tam referans politikası olarak kullanır (`Schulman k3` KL tahmini).

| Aşama / Sürüm | Eğitim Verisi & Ayar | `zonay_50` NLL / EOS | `GSM8K-TR-100` (Exact / EOS) | Teknik Alan `mean NLL` / `EOS` / `over-ask` | `vg_val_id` (Sayısal / Ödül) | `vg_val_ood` (Sayısal / Ödül) | Eksik / Çelişki Yakalama |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage 1 (`v0.1`)** | `14.500` satır (`%100 Apache-2.0/MIT`), `r=64`, `1 ep` | `1,4622` / **`100,0%`** | **`59,0%`** / `96,0%` | `2,717` / `95,8%` / **`0/11`** | `34,1%` / `0,659` | `27,3%` / `0,653` | `18%` / `0%` |
| **Stage 2 (`v1`)** | `3.816 × 2 ep` (`14` VG ailesi + replay), `r=32` | `1,4940` / **`100,0%`** | `55,0%` / `97,0%` | `2,459` (v8) / `95,8%` / **`0/11`** | `72,7%` / `0,916` | `29,6%` / `0,793` | **`100%` / `100%`** |
| **Stage 3 GRPO (`v1`)** | `151` güncelleme, `450` prompt, `G=8`, `KL=0,0153` | `1,4923` / **`100,0%`** | `55,0%` / `98,0%` | `2,462` (v8) / `91,7%` / `1/11` | **`88,6%`** / **`0,967`** | **`31,8%`** / **`0,800`** | **`100%` / `100%`** |
| **Stage 2 (`v2`)** | `4.750 × 1 ep` (`34` VG ailesi ≤60/aile + `%42` mat replay), `r=32` | `1,4976` / **`100,0%`** | `58,0%` / `96,0%` | `2,170` / `91,7%` / **`0/11`** | `52,3%` / `0,846` | `20,5%` / `0,767` | **`100%` / `100%`** |
| **Stage 3 GRPO (`v2` · `v0.2`)** | `200` güncelleme, `453` prompt, `G=8`, `KL=0,0206`, döngü cezası | `1,4953` / **`100,0%`** | **`61,0%`** / `98,0%` | **`2,166`** / **`95,8%`** / **`0/11`** | `45,5%` / `0,834` | `22,7%` / `0,773` | **`100%` / `100%`** |

### Ham Çıktı İncelemesi ve Açık Sınırlılıklar

1. **Aile içi vs. OOD ödünleşimi (`v1` vs `v2`):** `v1` (`14` aile × `2` epoch + GRPO) aile içi sayısal doğruluğu **`%88,6`**'ya taşırken `GSM8K-TR-100` skorunu `%55,0`'a çekmiştir. `v2` (`34` aile × `60` örnek sınırı + `%42` matematik replay + GRPO) genel matematik skorunu **`%61,0`**'a ve teknik alan NLL değerini **`2,166`**'ya iyileştirirken aile başına örnek azaldığı için `vg_val_id` `%45,5`'te kalmıştır. Her iki koşuda da görünmeyen aile genellemesi (`vg_val_ood`) `%22,7 – %31,8` bandındadır; bu sınırı aşmak için uzun `<think>` zinciri (`max_new_tokens 2048+`) ve geniş RLVR soru havuzu hedeflenmektedir.
2. **Araçsız aritmetik ve tekil açgözlü döngü:** Ham çıktı denetiminde `v2` modeli `W2-G15` taşmasını tamamen düzeltmiş (`40` token'da temiz EOS), ancak `W2-G04` örneğinde `repetition_penalty=1.0` altında `"3,5 parça / 700 parça = %0,5."` cümlesini `512` token sınırına kadar tekrarlamış ve `E06-03` (EOQ) sorusunda `√1.000.000` değerini `223,61` olarak hatalı hesaplamıştır.
3. **Alt küme notu:** Buradaki `GSM8K-TR-100` skoru eğitim döngüsü içi hızlı karşılaştırma için kullanılan sabit `100` örneklik test alt kümesidir; tam `1.319` soruluk `GSM8K-TR test` split skoru yerine geçmez.

---

## 4. `BILGEM-AI/Bilge-gemma3-27b-translate` 20 Satırlık BF16 Teknik Çeviri Denetimi

İngilizce öğretmen modellerden Türkçe veri üretimi (`distill + translate`) hattının güvenilirliğini ölçmek için `Bilge-gemma3-27b-translate` (`eeb5e232...`, `51 GiB` BF16, Apple M4 Max `128 GB`, pik `54,2 GB`, `6,87 sn/satır`) üzerinde 6 tekstil, 5 ERP, 4 LaTeX matematik, 3 JSON araç çağrısı ve 2 `<think>` satırından oluşan 20 satırlık kontrollü test koşulmuştur ([`scripts/translate_distill_pilot.py`](../scripts/translate_distill_pilot.py), [`reports/receipts/bilge27b_translate_pilot20_summary.json`](receipts/bilge27b_translate_pilot20_summary.json)):

* **Yapısal doğruluk (`20/20`):** `__P0__` yer tutucu korunumu `20/20`, JSON blok geçerliliği `3/3`, LaTeX korunumu `3/3`, `<think>` etiketi korunumu `2/2`.
* **Elle anlamsal denetim bulgusu (`8/20` satırda pürüz):** Otomatik kontroller `%100` geçmesine rağmen 3 satırda ciddi anlam/sözdizimi hatası (`"at 180 g/m²"` → `"180 g/m² fiyatında"`, `"pause release"` → `"yayını durdurun"`, bozuk `kWh/kg` devrik cümlesi) ve 5 satırda sektörel terim kayması (*marker* → işaretleme, *trim* → süsleme, *garment dyeing* → kumaş boyama, *line cost* → hat maliyeti) saptanmıştır.
* **Kök neden:** Sayı ve birimleri tipsiz `__P1__` ile maskelemek çeviri modelinin bağlamını körleştirmekte ve Türkçe ek/ünlü uyumunu bozmaktadır (`81.4%'a`, `195 kg'dur`). Ham çeviri çıktısı ek anlamsal eleme kapısı olmadan doğrudan eğitime sokulmamalıdır.

---

## 5. AMD ROCm (`LUMI-G MI250X`) ve `H100` (`TRUBA`) Hazırlık Notu

* **64 GB GCD `bitsandbytes` tuzağı:** Tek bir AMD MI250X GCD belleği `64 GB` olduğundan `total_vram_gb < 65.0` eşiği kullanan betikler ROCm ortamında `adamw_bnb_8bit` seçerek çöker. [`scripts/train_s1s2_grpo.py`](../scripts/train_s1s2_grpo.py) ve [`scripts/train_s2v2_grpo_v2.py`](../scripts/train_s2v2_grpo_v2.py) içindeki `resolve_optim()` fonksiyonu `torch.version.hip` (ROCm) veya `>= 60 GB` VRAM algıladığında `bitsandbytes` bağımlılığı olmadan `adamw_torch_fused` seçer.
* **Doğrulama durumu:** ROCm ve H100 Slurm şablonları ([`slurm/`](../slurm/)) ile `<15 sn`'lik çekirdek duman testi ([`scripts/rocm_h100_smoke.py`](../scripts/rocm_h100_smoke.py)) statik ve birim testlerden geçirilmiştir; fiziksel `MI250X` donanım koşusu küme erişimi açıldığında `MODE=smoke` ile doğrulanacaktır.
