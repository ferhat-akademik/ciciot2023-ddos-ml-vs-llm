"""
main.py — Ağ Saldırı Tespiti canlı web servisi (FastAPI).

Uç noktalar:
  GET  /api/health           — sağlık kontrolü
  GET  /api/meta             — öznitelik açıklamaları, kategorik seçenekler, örnek akışlar
  POST /api/predict          — eğitimli ML modeliyle ikili + çok-sınıflı tahmin
  POST /api/llm-compare      — aynı akış için ML vs Gemini (sıfır-atış) canlı karşılaştırma
  GET  /api/metrics          — kaydedilmiş test metrikleri (varsa)
  /                          — statik web arayüzü (static/)

Yerel:      uvicorn main:app --reload --port 8000
Cloud Run:  PORT ortam değişkenini dinler (Dockerfile CMD).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import ortak

HERE = Path(__file__).resolve().parent
IKILI = joblib.load(HERE / "model" / "ikili_rf.pkl")
COK = joblib.load(HERE / "model" / "cok_rf.pkl")
TABAN = json.loads((HERE / "taban.json").read_text(encoding="utf-8"))
ORNEKLER = json.loads((HERE / "ornekler.json").read_text(encoding="utf-8"))

LLM_MODEL = "gemini-2.5-flash"
SISTEM = (
    "Sen bir ağ güvenliği analistisin. Sana bir ağ akışının istatistiksel "
    "öznitelikleri verilecek; bunun NORMAL trafik mi yoksa bir DDoS SALDIRISI mı "
    "olduğunu belirle. DDoS akışları genellikle çok kısa sürer, paket boyutları "
    "neredeyse aynıdır (standart sapma sıfıra yakın) ve tek tip bayrak (örneğin SYN) "
    "tekrar eder. NORMAL trafikte ise paket boyutları daha değişkendir (standart sapma "
    "yüksek), akış daha uzun sürebilir ve protokol/boyut çeşitliliği daha fazladır. "
    "Kararını verilen sayısal değerleri bu ipuçlarıyla karşılaştırarak ver. "
    "SADECE tek kelimeyle yanıt ver: 'Normal' veya 'Saldiri'. Başka hiçbir şey yazma."
)

app = FastAPI(title="Ağ Saldırı Tespiti API", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Akis(BaseModel):
    ozellikler: dict = {}


def _gemini_key() -> str | None:
    env = HERE / ".env"
    if env.exists() and not os.environ.get("GEMINI_API_KEY"):
        for s in env.read_text(encoding="utf-8").splitlines():
            if s.strip().startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = s.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _tam_satir(girdi: dict) -> pd.DataFrame:
    """Kullanıcı girdisini taban satırla birleştirip tam öznitelik vektörü kurar."""
    satir = dict(TABAN)
    satir.update(girdi or {})
    return pd.DataFrame([satir])[ortak.OZNITELIKLER]


def _yanit_coz(metin: str) -> int:
    m = (metin or "").strip().lower()
    if "sald" in m or "attack" in m:
        return 1
    if "normal" in m or "benign" in m:
        return 0
    return 1


@app.get("/api/health")
def health():
    return {"durum": "ok", "model": "Rastgele Orman (ikili) + XGBoost (çok-sınıflı)",
            "llm_hazir": bool(_gemini_key())}


@app.get("/api/meta")
def meta():
    sec_dosya = HERE / "secenekler.json"
    if sec_dosya.exists():
        secenekler = json.loads(sec_dosya.read_text(encoding="utf-8"))
    else:
        secenekler = {k: sorted({str(o[k]) for o in ORNEKLER.values()} |
                                {str(TABAN[k])}) for k in ortak.KATEGORIK}
    return {
        "oznitelik_aciklama": ortak.OZNITELIK_ACIKLAMA,
        "kategorik": ortak.KATEGORIK,
        "taban": TABAN,
        "ornekler": ORNEKLER,
        "kategorik_secenekler": secenekler,
    }


@app.post("/api/predict")
def predict(akis: Akis):
    X = _tam_satir(akis.ozellikler)
    t = time.perf_counter()
    ik = int(IKILI.predict(X)[0])
    olas = float(IKILI.predict_proba(X)[0, 1])
    kat_kod = int(COK.predict(X)[0])
    sure = (time.perf_counter() - t) * 1000
    return {
        "ikili": ik,
        "ikili_ad": ortak.IKILI_AD[ik],
        "saldiri_olasilik": round(olas, 4),
        "kategori": ortak.KATEGORI_SIRA[kat_kod],
        "gecikme_ms": round(sure, 2),
    }


@app.post("/api/llm-compare")
def llm_compare(akis: Akis):
    X = _tam_satir(akis.ozellikler)
    ik = int(IKILI.predict(X)[0])
    olas = float(IKILI.predict_proba(X)[0, 1])

    key = _gemini_key()
    if not key:
        return {
            "ml": {"ikili": ik, "ad": ortak.IKILI_AD[ik], "olasilik": round(olas, 4)},
            "llm": None,
            "uyari": "GEMINI_API_KEY ayarlı değil; LLM karşılaştırması devre dışı.",
        }

    from google import genai
    from google.genai import types

    istem = ortak.akis_metni(X.iloc[0]) + "\n\nBu bağlantı Normal mi yoksa Saldiri mı? Tek kelime."
    client = genai.Client(api_key=key)
    t = time.perf_counter()
    try:
        yanit = client.models.generate_content(
            model=LLM_MODEL, contents=istem,
            config=types.GenerateContentConfig(
                system_instruction=SISTEM, max_output_tokens=16, temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0)),
        )
        gec = (time.perf_counter() - t) * 1000
        llm_tah = _yanit_coz(yanit.text)
        return {
            "ml": {"ikili": ik, "ad": ortak.IKILI_AD[ik], "olasilik": round(olas, 4)},
            "llm": {
                "ikili": llm_tah, "ad": ortak.IKILI_AD[llm_tah],
                "ham_yanit": (yanit.text or "").strip(),
                "gecikme_ms": round(gec, 1),
            },
            "uyusma": ik == llm_tah,
        }
    except Exception as e:
        return {"ml": {"ikili": ik, "ad": ortak.IKILI_AD[ik], "olasilik": round(olas, 4)},
                "llm": None, "uyari": f"LLM hatası: {type(e).__name__}"}


@app.get("/api/metrics")
def metrics():
    m = HERE / "model_metrics.csv"
    llm = HERE / "llm_karsilastirma.json"
    cikti = {}
    if m.exists():
        kayitlar = pd.read_csv(m).to_dict(orient="records")
        for r in kayitlar:  # NaN (ör. çok-sınıflı roc_auc) -> null, JSON uyumu için
            for k, v in r.items():
                if isinstance(v, float) and v != v:
                    r[k] = None
        cikti["modeller"] = kayitlar
    if llm.exists():
        cikti["llm"] = json.loads(llm.read_text(encoding="utf-8"))
    return cikti or {"uyari": "Metrik dosyaları paketlenmemiş."}


# ── Senaryo karşılaştırma sayfaları (demo karşılaştırması için) ──────────
SENARYO = {
    "normal": ("Tipik Normal", "Normal", "Normal"),
    "syn_flood": ("SYN Flood", "Saldırı", "SYN_Flood"),
    "udp_flood": ("UDP Flood", "Saldırı", "UDP_Flood"),
    "icmp_flood": ("ICMP Flood", "Saldırı", "ICMP_Flood"),
}

_KART_CSS = """
:root{--mavi:#2c7fb8;--turuncu:#d95f0e;--yesil:#2e8b57;--kirmizi:#c0392b;--cizgi:#dfe6ee}
*{box-sizing:border-box;font-family:-apple-system,'Segoe UI',Arial,sans-serif}
body{margin:0;background:#eef2f6;color:#1c2733;padding:22px}
h1{font-size:20px;margin:0 0 4px}.sub{color:#5b6b7b;font-size:13px;margin:0 0 18px}
.kart{background:#fff;border:1px solid var(--cizgi);border-radius:14px;padding:16px 18px;
 box-shadow:0 4px 14px rgba(20,40,70,.07);margin-bottom:16px}
.kbas{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--cizgi);
 padding-bottom:8px;margin-bottom:10px}
.kbas .ad{font-weight:700;font-size:16px}.kbas .dogru{font-size:12px;color:#5b6b7b}
.oz{font-size:11.5px;color:#5b6b7b;margin-bottom:12px;font-family:ui-monospace,Menlo,monospace}
.ikili{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.mdl{border:1px solid var(--cizgi);border-radius:10px;padding:12px 14px}
.mdl .mad{font-size:12px;color:#5b6b7b;margin-bottom:6px}
.tah{font-size:19px;font-weight:800;margin-bottom:6px}
.norm{color:var(--mavi)}.sald{color:var(--turuncu)}
.det{font-size:11.5px;color:#5b6b7b;margin-bottom:8px}
.bar{height:7px;background:#eef2f6;border-radius:5px;overflow:hidden;margin:6px 0}
.bar>i{display:block;height:100%;background:var(--turuncu)}
.isaret{font-size:12px;font-weight:700}.dg{color:var(--yesil)}.yn{color:var(--kirmizi)}
.uyus{margin-top:10px;font-size:13px;font-weight:700;text-align:center}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.topnav{margin-bottom:14px;font-size:13px}.topnav a{color:var(--mavi);text-decoration:none;font-weight:600}
"""


def _kart_html(slug: str) -> str:
    ornek_key, dogru_ad, dogru_kat = SENARYO[slug]
    satir = dict(TABAN)
    satir.update(ORNEKLER.get(ornek_key, {}))
    X = pd.DataFrame([satir])[ortak.OZNITELIKLER]
    ik = int(IKILI.predict(X)[0])
    olas = float(IKILI.predict_proba(X)[0, 1])
    ml_ad = ortak.IKILI_AD[ik]
    s = satir
    oz = (f"Protocol={s['Protocol Type']} · Rate={float(s['Rate']):.1f} · "
          f"Tot size={float(s['Tot size']):.1f} · Std={float(s['Std']):.2f} · "
          f"syn_count={s['syn_count']} · flow_duration={float(s['flow_duration']):.2f}")

    def kutu(ad, tah_ad, det, dogru):
        cls = "sald" if tah_ad == "Saldırı" else "norm"
        isaret = ("<span class='isaret dg'>✓ Doğru</span>" if tah_ad == dogru_ad
                  else "<span class='isaret yn'>✗ Yanlış</span>")
        return (f"<div class='mdl'><div class='mad'>{ad}</div>"
                f"<div class='tah {cls}'>{tah_ad}</div><div class='det'>{det}</div>{isaret}</div>")

    ml_kutu = kutu("Eğitilmiş Model — Rastgele Orman", ml_ad,
                   f"Saldırı olasılığı %{olas*100:.1f}<div class='bar'><i style='width:{olas*100:.0f}%'></i></div>", dogru_ad)
    llm = _gemini_sinifla(X.iloc[0])
    if llm:
        llm_kutu = kutu("Büyük Dil Modeli — Gemini (sıfır-atış)", llm["ad"],
                        f"Yanıt: \"{llm['ham']}\" · {llm['gecikme']} ms", dogru_ad)
        uyus = ("<div class='uyus dg'>✓ İki model uyuştu</div>" if llm["ad"] == ml_ad
                else "<div class='uyus yn'>✗ Modeller ayrıştı</div>")
    else:
        llm_kutu = "<div class='mdl'><div class='mad'>Büyük Dil Modeli</div><div class='det'>LLM kullanılamıyor (anahtar yok)</div></div>"
        uyus = ""
    return (f"<div class='kart'><div class='kbas'><span class='ad'>Senaryo: {ornek_key}</span>"
            f"<span class='dogru'>Gerçek etiket: <b>{dogru_ad}</b> ({dogru_kat})</span></div>"
            f"<div class='oz'>{oz}</div><div class='ikili'>{ml_kutu}{llm_kutu}</div>{uyus}</div>")


def _gemini_sinifla(satir):
    key = _gemini_key()
    if not key:
        return None
    from google import genai
    from google.genai import types
    istem = ortak.akis_metni(satir) + "\n\nBu bağlantı Normal mi yoksa Saldiri mı? Tek kelime."
    t = time.perf_counter()
    try:
        client = genai.Client(api_key=key)
        y = client.models.generate_content(
            model=LLM_MODEL, contents=istem,
            config=types.GenerateContentConfig(
                system_instruction=SISTEM, max_output_tokens=16, temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0)))
        return {"ikili": _yanit_coz(y.text), "ad": ortak.IKILI_AD[_yanit_coz(y.text)],
                "ham": (y.text or "").strip(), "gecikme": round((time.perf_counter()-t)*1000)}
    except Exception:
        return None


@app.get("/senaryo/{slug}", response_class=HTMLResponse)
def senaryo(slug: str):
    if slug not in SENARYO:
        return HTMLResponse(f"Bilinmeyen senaryo. Seçenekler: {list(SENARYO)}", status_code=404)
    return HTMLResponse(
        f"<!doctype html><html lang='tr'><head><meta charset='utf-8'><style>{_KART_CSS}</style></head>"
        f"<body><div class='topnav'><a href='/'>← Canlı Demo</a> · <a href='/senaryolar'>Tüm Senaryolar</a></div>"
        f"<h1>🛡️ Ağ Saldırı Tespiti — Senaryo Karşılaştırması</h1>"
        f"<p class='sub'>Eğitilmiş model (Rastgele Orman) ile büyük dil modelinin (Gemini, sıfır-atış) aynı akış üzerindeki kararı · CICIoT2023</p>"
        f"{_kart_html(slug)}</body></html>")


@app.get("/senaryolar", response_class=HTMLResponse)
def senaryolar():
    from google import genai  # noqa: F401  (modül yoksa kart yine LLM'siz çizilir)
    kartlar = "".join(_kart_html(s) for s in SENARYO)
    return HTMLResponse(
        f"<!doctype html><html lang='tr'><head><meta charset='utf-8'><style>{_KART_CSS}</style></head>"
        f"<body><div class='topnav'><a href='/'>← Canlı Demoya dön</a></div>"
        f"<h1>🛡️ Ağ Saldırı Tespiti — Örnek Senaryolar</h1>"
        f"<p class='sub'>Dört senaryoda eğitilmiş model (Rastgele Orman) ile büyük dil modelinin (Gemini, sıfır-atış) "
        f"karşılaştırması. CICIoT2023 veri kümesi (DDoS odağı).</p>"
        f"<div class='grid'>{kartlar}</div></body></html>")


# Statik arayüz (API yollarından SONRA bağlanır)
app.mount("/", StaticFiles(directory=str(HERE / "static"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
