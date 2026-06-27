"""
09_ucuncu_llm.py — FAZ 9: İkinci bir LLM ailesiyle sıfır-atış karşılaştırma.

Gerekçe: Ana dil modeli karşılaştırması tek bir aile (Google Gemini) ile yapılmıştır. Bulguların
genel geçerliğini sınamak için, farklı bir aileden açık bir model (Meta Llama 3.2, yerel olarak
Ollama üzerinden) AYNI dengeli örneklem ve AYNI istemlerle (alan-ipuçlu P2 ve ipuçsuz sade P1)
yeniden değerlendirilir. Böylece (i) ikinci ailenin başarımı ve (ii) komut-duyarlılığının
aileler arası tekrarlanıp tekrarlanmadığı raporlanır.

Gereksinim: Ollama servisi (http://localhost:11434) çalışıyor ve model indirilmiş olmalı.
Yoksa betik düzgünce atlar.

Çıktı: sonuclar/ucuncu_llm.csv, sonuclar/ucuncu_llm.json
"""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import ortak

MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
URL = "http://localhost:11434/api/generate"
ORNEK_SAYISI = 100  # 04'teki ablasyon örneklemiyle aynı boyut

SISTEM_TR_ZENGIN = (
    "Sen bir ağ güvenliği analistisin. Sana bir ağ akışının istatistiksel öznitelikleri "
    "verilecek; bunun NORMAL trafik mi yoksa bir DDoS SALDIRISI mı olduğunu belirle. DDoS "
    "akışları genellikle çok kısa sürer, paket boyutları neredeyse aynıdır (standart sapma "
    "sıfıra yakın) ve tek tip bayrak (örneğin SYN) tekrar eder. NORMAL trafikte ise paket "
    "boyutları daha değişkendir (standart sapma yüksek), akış daha uzun sürebilir ve "
    "protokol/boyut çeşitliliği daha fazladır. SADECE tek kelimeyle yanıt ver: 'Normal' veya 'Saldiri'."
)
SISTEM_TR_SADE = (
    "Aşağıdaki ağ akışının NORMAL trafik mi yoksa bir DDoS SALDIRISI mı olduğunu belirle. "
    "SADECE tek kelimeyle yanıt ver: 'Normal' veya 'Saldiri'."
)
PROMPTLAR = {"P2_TR_zengin": SISTEM_TR_ZENGIN, "P1_TR_sade": SISTEM_TR_SADE}


def yanit_coz(metin: str) -> int:
    m = (metin or "").strip().lower()
    if "sald" in m or "attack" in m:
        return 1
    if "normal" in m or "benign" in m:
        return 0
    return 1


def ollama_var() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        return True
    except Exception:
        return False


def sinifla(sistem: str, satir) -> int:
    istem = ortak.akis_metni(satir) + "\n\nBu bağlantı Normal mi yoksa Saldiri mı? Tek kelime."
    veri = json.dumps({
        "model": MODEL, "system": sistem, "prompt": istem, "stream": False,
        "options": {"temperature": 0.0, "num_predict": 8},
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=veri, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return yanit_coz(json.loads(r.read().decode("utf-8")).get("response", ""))
    except Exception as e:
        print("  istek hatası:", type(e).__name__, str(e)[:80])
        return 1


def dengeli_ornek(te, n, rng):
    n_yari = n // 2
    nidx = te.index[te["ikili"] == 0].to_numpy()
    sidx = te.index[te["ikili"] == 1].to_numpy()
    sec = np.concatenate([rng.choice(nidx, n_yari, replace=False),
                          rng.choice(sidx, n - n_yari, replace=False)])
    rng.shuffle(sec)
    return te.loc[sec].reset_index(drop=True)


def main():
    ortak.dizinleri_hazirla()
    if not ollama_var():
        print("[ATLANDI] Ollama servisi (localhost:11434) erişilemez. "
              "`ollama serve` çalıştırın ve `ollama pull " + MODEL + "` yapın.")
        return

    _, te = ortak.egitim_test_yukle()
    rng = np.random.default_rng(ortak.SEED)
    ornek = dengeli_ornek(te, ORNEK_SAYISI, rng)
    y = ornek["ikili"].to_numpy()

    satirlar = []
    for ad, sistem in PROMPTLAR.items():
        print(f"{MODEL} ile {len(ornek)} akış ({ad})...")
        tah = np.array([sinifla(sistem, ornek.iloc[i]) for i in range(len(ornek))])
        m = {"model": MODEL, "aile": "Meta Llama", "prompt": ad,
             "dogruluk": round(accuracy_score(y, tah), 4),
             "f1_makro": round(f1_score(y, tah, average="macro", zero_division=0), 4)}
        satirlar.append(m)
        print(f"  doğruluk={m['dogruluk']} F1={m['f1_makro']}")
    df = pd.DataFrame(satirlar)
    df.to_csv(ortak.SONUC_DIZIN / "ucuncu_llm.csv", index=False)
    (ortak.SONUC_DIZIN / "ucuncu_llm.json").write_text(
        json.dumps({"model": MODEL, "ornek_sayisi": int(len(ornek)),
                    "kayitlar": satirlar}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nyazıldı: ucuncu_llm.csv")


if __name__ == "__main__":
    main()
