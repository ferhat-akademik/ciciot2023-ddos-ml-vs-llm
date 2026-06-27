#!/usr/bin/env bash
# CICIoT2023 (DDoS) tam analiz hattını sırayla çalıştırır ve sonuclar/run_log.txt'e loglar.
# Taşınabilir: betiğin bulunduğu konuma göre çalışır. Python yorumlayıcısı PY ile geçersiz
# kılınabilir (örn. PY=.venv/bin/python ./calistir_hepsi.sh).
set -u
KOD="$(cd "$(dirname "$0")" && pwd)"
PROJE="$(dirname "$KOD")"
PY="${PY:-python3}"
LOG="$PROJE/sonuclar/run_log.txt"
cd "$KOD" || exit 1
mkdir -p "$PROJE/sonuclar"
: > "$LOG"
# Not: 04 (Gemini) GEMINI_API_KEY ister; 09 (yerel Llama) Ollama ister — yoksa düzgünce atlanır.
for step in 01_veri_hazirlik 02_kesif_analizi 03_model_egitim 06_shap_analizi \
            07_capraz_tur 04_llm_karsilastirma 08_ikinci_veriseti 05_figurler; do
  echo "===== ${step} BAŞLADI $(date '+%H:%M:%S') =====" | tee -a "$LOG"
  "$PY" "${step}.py" >> "$LOG" 2>&1
  echo "===== ${step} BİTTİ rc=$? $(date '+%H:%M:%S') =====" | tee -a "$LOG"
done
echo "===== HAT TAMAM $(date '+%H:%M:%S') =====" | tee -a "$LOG"
