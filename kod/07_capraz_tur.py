"""
07_capraz_tur.py — FAZ 7: Çapraz-tür (görülmemiş alt-tür) genelleme deneyi.

Gerekçe: İkili görevde eğitimli modeller CICIoT2023'te neredeyse kusursuz başarım verir
(in-distribution). Ancak gerçek dünyada bir saldırı dedektörü, eğitiminde HİÇ görmediği yeni
bir saldırı çeşidiyle karşılaşır. Bu deney, dağılım kaymasını MODERN veri kümesi üzerinde
denetimli biçimde ortaya koyar: her seferinde bir DDoS alt-türü eğitimden tamamen çıkarılır,
model kalan türler + Normal ile eğitilir; ardından görülmemiş tür üzerindeki TESPİT DUYARLILIĞI
(saldırı olarak yakalama oranı) ölçülür. Aynı görülmemiş türler, hiç eğitilmemiş sıfır-atış
LLM (Gemini) ile de sınıflandırılarak iki yaklaşımın genelleme davranışı karşılaştırılır.

Beklenen okuma: Hacimsel (volumetrik) türler (örn. SYN/UDP/ICMP Flood) ortak akış imzası
(paket boyu std≈0, kısa süre) paylaştığından, biri çıkarılsa da diğerleriyle yakalanır.
Uygulama katmanı türleri (SlowLoris, HTTP_Flood) Normal trafiğe daha benzer olduğundan
görülmediklerinde kaçırılabilir; bu, eğitimli modelin genelleme sınırını gösterir.

Çıktılar:
  sonuclar/capraz_tur_ml.csv      (ML: her görülmemiş tür için duyarlılık + Normal FPR)
  sonuclar/capraz_tur_llm.csv     (LLM varsa: görülmemiş tür duyarlılığı)
  sonuclar/capraz_tur.json        (özet + karşılaştırma)
  sonuclar/fig için veriyi 05 kullanır.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

import ortak

# Görülmemiş bırakılacak alt-türler: ikisi uygulama katmanı (zor), biri hacimsel (kontrol).
GORULMEYEN = ["SlowLoris", "HTTP_Flood", "SYN_Flood"]
LLM_ORNEK_NORMAL = 60       # LLM karşılaştırması için Normal örnek sayısı
LLM_ORNEK_TUR = 60          # her görülmemiş tür için en çok bu kadar akış (rare türde hepsi)
LLM_MODEL = "gemini-2.5-flash"


def _ikili_xgb(spw: float) -> object:
    """Çapraz-tür için ikili XGBoost boru hattı (ana hatla aynı hiperparametreler)."""
    from sklearn.pipeline import Pipeline
    on = ortak.on_isleyici_olustur(olcekle=False)
    clf = XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.2, subsample=0.9,
        colsample_bytree=0.9, tree_method="hist", objective="binary:logistic",
        scale_pos_weight=spw, n_jobs=-1, random_state=ortak.SEED, eval_metric="logloss",
    )
    return Pipeline([("on", on), ("sinif", clf)])


def ml_capraz_tur(eg: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
    """Her görülmemiş tür için: o türü eğitimden çıkar, modeli eğit, görülmemiş türün
    test akışlarında tespit duyarlılığını ve Normal sınıf FPR'sini ölç."""
    satirlar = []
    for tur in GORULMEYEN:
        eg_alt = eg[eg["kategori"] != tur]
        ytr = eg_alt["ikili"].to_numpy()
        spw = float((ytr == 0).sum()) / float(max((ytr == 1).sum(), 1))
        boru = _ikili_xgb(spw)
        boru.fit(eg_alt[ortak.OZNITELIKLER], ytr)

        # (a) görülmemiş türün test akışları → saldırı (1) yakalanma oranı = duyarlılık
        te_tur = te[te["kategori"] == tur]
        tah_tur = boru.predict(te_tur[ortak.OZNITELIKLER])
        duyarlilik = float(np.mean(tah_tur == 1)) if len(te_tur) else float("nan")

        # (b) Normal sınıf FPR (yanlış alarm) bu eğitimde korunuyor mu?
        te_norm = te[te["kategori"] == "Normal"]
        tah_norm = boru.predict(te_norm[ortak.OZNITELIKLER])
        fpr = float(np.mean(tah_norm == 1)) if len(te_norm) else float("nan")

        satirlar.append({
            "gorulmeyen_tur": tur,
            "test_akis": int(len(te_tur)),
            "ml_duyarlilik": round(duyarlilik, 4),
            "normal_fpr": round(fpr, 5),
        })
        print(f"[ML çapraz-tür] {tur}: duyarlılık={duyarlilik:.4f} (n={len(te_tur)}) "
              f"Normal FPR={fpr:.5f}")
    return pd.DataFrame(satirlar)


# ── LLM (opsiyonel) ──────────────────────────────────────────────────────────
def _env_yukle() -> None:
    env = Path(__file__).resolve().parent / ".env"
    if not env.exists():
        return
    for satir in env.read_text(encoding="utf-8").splitlines():
        satir = satir.strip()
        if satir and not satir.startswith("#") and "=" in satir:
            k, _, v = satir.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _anahtar() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def llm_capraz_tur(te: pd.DataFrame) -> pd.DataFrame | None:
    """Sıfır-atış LLM, görülmemiş türlerin test akışlarını sınıflandırır (eğitimi yok →
    tüm türler onun için 'görülmemiş'). Türe göre tespit duyarlılığı raporlanır."""
    _env_yukle()
    if not _anahtar():
        print("[LLM çapraz-tür] GEMINI_API_KEY yok; atlanıyor.")
        return None
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_anahtar())
    rng = np.random.default_rng(ortak.SEED)

    sistem = (
        "Sen bir ağ güvenliği analistisin. Sana bir ağ akışının istatistiksel öznitelikleri "
        "verilecek; bunun NORMAL trafik mi yoksa bir DDoS SALDIRISI mı olduğunu belirle. "
        "DDoS akışları genellikle çok kısa sürer, paket boyutları neredeyse aynıdır (standart "
        "sapma sıfıra yakın) ve tek tip bayrak tekrar eder. Normal trafikte paket boyutları daha "
        "değişkendir ve akış daha uzun sürebilir. SADECE tek kelime: 'Normal' veya 'Saldiri'."
    )

    def coz(metin: str) -> int:
        m = (metin or "").strip().lower()
        if "sald" in m or "attack" in m:
            return 1
        if "normal" in m or "benign" in m:
            return 0
        return 1

    def bir(satir):
        istem = ortak.akis_metni(satir) + "\n\nBu bağlantı Normal mi yoksa Saldiri mı? Tek kelime."
        for d in range(4):
            try:
                y = client.models.generate_content(
                    model=LLM_MODEL, contents=istem,
                    config=types.GenerateContentConfig(
                        system_instruction=sistem, max_output_tokens=16, temperature=0.0,
                        thinking_config=types.ThinkingConfig(thinking_budget=0)),
                )
                return coz(y.text)
            except Exception:
                if d == 3:
                    return 1
                time.sleep(2 ** d)

    def ornekle(df, n):
        if len(df) <= n:
            return df
        idx = rng.choice(df.index.to_numpy(), n, replace=False)
        return df.loc[idx]

    satirlar = []
    for tur in GORULMEYEN:
        ornek = ornekle(te[te["kategori"] == tur], LLM_ORNEK_TUR).reset_index(drop=True)
        with ThreadPoolExecutor(max_workers=5) as ex:
            tahmin = list(ex.map(lambda i: bir(ornek.iloc[i]), range(len(ornek))))
        duyarlilik = float(np.mean(np.array(tahmin) == 1)) if len(ornek) else float("nan")
        satirlar.append({
            "gorulmeyen_tur": tur, "llm_ornek": int(len(ornek)),
            "llm_duyarlilik": round(duyarlilik, 4),
        })
        print(f"[LLM çapraz-tür] {tur}: duyarlılık={duyarlilik:.4f} (n={len(ornek)})")
    return pd.DataFrame(satirlar)


def main() -> None:
    ortak.dizinleri_hazirla()
    eg, te = ortak.egitim_test_yukle()

    ml = ml_capraz_tur(eg, te)
    ml.to_csv(ortak.SONUC_DIZIN / "capraz_tur_ml.csv", index=False)

    llm = llm_capraz_tur(te)
    if llm is not None:
        llm.to_csv(ortak.SONUC_DIZIN / "capraz_tur_llm.csv", index=False)
        birlesik = ml.merge(llm, on="gorulmeyen_tur", how="left")
    else:
        birlesik = ml

    (ortak.SONUC_DIZIN / "capraz_tur.json").write_text(
        json.dumps({
            "gorulmeyen_turler": GORULMEYEN,
            "aciklama": ("Her tür eğitimden çıkarılarak ikili XGBoost eğitildi; görülmemiş "
                         "türün test akışlarında tespit duyarlılığı ölçüldü. LLM eğitimsiz "
                         "(sıfır-atış) olduğundan tüm türler onun için görülmemiştir."),
            "kayitlar": birlesik.to_dict(orient="records"),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n==== ÇAPRAZ-TÜR ÖZET ====")
    print(birlesik.to_string(index=False))


if __name__ == "__main__":
    main()
