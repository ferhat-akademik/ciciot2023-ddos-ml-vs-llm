# IoT Ağlarında DDoS Saldırılarının Tespiti: Klasik ML ile Sıfır-Atış Büyük Dil Modelinin Karşılaştırması

Bu depo, nesnelerin interneti ağlarında DDoS saldırılarının tespiti üzerine yürütülen
deneylerin kaynak kodunu, üretilen sonuçları, figürleri ve canlı web uygulamasını içerir.
Güncel CICIoT2023 veri kümesinin DDoS bileşeni üzerinde üç klasik makine öğrenmesi modeli
(Lojistik Regresyon, Rastgele Orman, XGBoost) ile sıfır-atış biçiminde çalıştırılan bir büyük
dil modeli (Gemini); doğruluk, makro-F1, yanlış pozitif oranı, MCC, gecikme ve parasal maliyet
açısından karşılaştırılmaktadır.

## Başlıca Bulgular
- Eğitimli ağaç tabanlı modeller ikili görevde neredeyse kusursuz başarım vermiştir (Rastgele
  Orman %100 doğruluk, 1.000 makro-F1).
- Sıfır-atış Gemini aynı örneklemde %90.5 doğruluğa ulaşmış; ancak eğitimli modelin altında
  kalmış, yaklaşık 4.800 kat daha yavaş çalışmış ve jeton maliyeti getirmiştir.
- **Çapraz-tür genelleme:** Görülmemiş bir uygulama katmanı saldırısında (SlowLoris) hem ML hem
  LLM belirgin biçimde zorlanmıştır — bu, kusursuz başarımın sızıntı değil küme ayrılabilirliği
  kaynaklı olduğunu doğrular.
- **Çapraz-küme doğrulaması:** Aynı XGBoost hattı NSL-KDD'de 0.789 makro-F1'e gerilemiştir.
- **İstem ve model ablasyonu:** Sıfır-atış doğruluk istem tasarımına (%38 → %92) ve model
  ailesine (Gemini %92 vs Llama 3.2 3B %41) güçlü biçimde bağımlıdır.
- Kararlar SHAP ile küresel ve örnek düzeyinde açıklanmıştır.

## Canlı Demo
İnteraktif karşılaştırma uygulaması: https://ag-saldiri-tespiti-fk-26.web.app
(eğitimli Rastgele Orman ↔ Gemini sıfır-atış, tek akış üzerinde canlı).

## Depo Yapısı
```
kod/         Analiz hattı (00-09) ve ortak modül (ortak.py)
  00_veri_indir … 03_model_egitim    Veri, keşif, model eğitimi + metrik/istatistik
  04_llm_karsilastirma               Gemini sıfır-atış + istem/few-shot ablasyonu
  05_figurler 06_shap_analizi        Figürler ve SHAP açıklanabilirlik
  07_capraz_tur                      Çapraz-tür (görülmemiş alt-tür) genelleme deneyi
  08_ikinci_veriseti                 NSL-KDD çapraz-küme doğrulaması
  09_ucuncu_llm                      İkinci LLM ailesi (yerel Llama, Ollama)
sonuclar/    Üretilen metrik/tablo CSV-JSON'ları ve figürler (PNG)
model/       Eğitilmiş modeller (ikili_rf.pkl, cok_rf.pkl)
web/         Canlı uygulama: FastAPI arka uç (backend/) + Streamlit (app.py)
```

## Kurulum
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r kod/requirements.txt
cp .env.example .env        # GEMINI_API_KEY değerini girin (LLM adımları için)
```
Veri edinimi için `kod/data/README.md` dosyasına bakınız (CICIoT2023 ve NSL-KDD).

## Çalıştırma
```bash
cd kod
PY=../.venv/bin/python ./calistir_hepsi.sh      # tüm hattı çalıştırır → sonuclar/
```
- `04_llm_karsilastirma.py` ve web demosu `GEMINI_API_KEY` ister.
- `09_ucuncu_llm.py` yerel bir Ollama servisi (`ollama serve` + `ollama pull llama3.2:3b`) ister;
  yoksa düzgünce atlanır.
- Tüm deneylerde sabit tohum (`SEED=42`) kullanılır; deterministik adımlar yinelenebilir.

## Yeniden Üretilebilirlik
Deterministik makine öğrenmesi sonuçları Python 3.12.13 / scikit-learn 1.9.0 / XGBoost 3.2.0
ortamında doğrulanmıştır. Dil modeli sonuçları, API yanıtlarının doğası gereği küçük
değişkenlik gösterebilir.

## Atıf
Bkz. `CITATION.cff`. Sürüm arşivi yayımlandığında Zenodo DOI'si bu bölüme eklenecektir.

## Lisans
Kaynak kod MIT lisansı altındadır (bkz. `LICENSE`). Veri kümeleri (CICIoT2023, NSL-KDD) kendi
özgün lisans ve atıf koşullarına tabidir.
