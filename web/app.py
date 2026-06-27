"""
app.py — Ağ Saldırı Tespiti için Streamlit web paneli.

ortak.py (tek kaynak modül) içe aktarılır; eğitimli boru hattı (model/ikili_rf.pkl)
ile canlı tahmin yapılır. Sekmeler: Canlı Tahmin, Model Karşılaştırması, LLM vs ML.

Çalıştırma:
  streamlit run web/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# kod/ dizinini içe aktarma yoluna ekle (ortak.py oradadır)
KOD = Path(__file__).resolve().parent.parent / "kod"
sys.path.insert(0, str(KOD))
import ortak  # noqa: E402

st.set_page_config(page_title="Ağ Saldırı Tespiti", page_icon="🛡️", layout="wide")


@st.cache_resource
def modelleri_yukle():
    ik = ortak.MODEL_DIZIN / "ikili_rf.pkl"
    ck = ortak.MODEL_DIZIN / "cok_rf.pkl"
    return (
        joblib.load(ik) if ik.exists() else None,
        joblib.load(ck) if ck.exists() else None,
    )


@st.cache_data
def veri_yukle():
    eg, te = ortak.egitim_test_yukle()
    return eg, te


@st.cache_data
def taban_satir(_eg: pd.DataFrame) -> dict:
    """Tüm öznitelikler için makul varsayılan değerler (sayısal=medyan, kategorik=mod)."""
    taban = {}
    for s in ortak.OZNITELIKLER:
        if s in ortak.KATEGORIK:
            taban[s] = _eg[s].mode().iloc[0]
        else:
            taban[s] = float(_eg[s].median())
    return taban


ikili_model, cok_model = modelleri_yukle()
eg, te = veri_yukle()

st.title("🛡️ Yapay Zekâ Tabanlı Ağ Saldırı Tespiti")
st.caption(
    "NSL-KDD veri seti · Lojistik Regresyon / Rastgele Orman / XGBoost · "
    "LLM karşılaştırması. Veri İletişimi ve Bilgisayar Ağları dönem çalışması."
)

if ikili_model is None:
    st.error("Model bulunamadı. Önce `python kod/03_model_egitim.py` çalıştırın.")
    st.stop()

sekme1, sekme2, sekme3 = st.tabs(
    ["🔎 Canlı Tahmin", "📊 Model Karşılaştırması", "🤖 LLM vs Klasik ML"]
)

# ── SEKME 1: CANLI TAHMİN ────────────────────────────────────────────────────
with sekme1:
    st.subheader("Bir ağ akışının özniteliklerini girin")

    # Hazır örnekler (gerçek kayıtlardan)
    ornekler = {"— Manuel —": None, "Tipik Normal": "normal"}
    for tur in ["neptune", "satan", "guess_passwd"]:
        if (eg["label"] == tur).any():
            ornekler[f"Örnek: {tur} ({ortak.SALDIRI_KATEGORI.get(tur)})"] = tur
    secim = st.selectbox("Hazır örnek yükle (opsiyonel)", list(ornekler.keys()))

    taban = dict(taban_satir(eg))
    if ornekler[secim] is not None:
        ornek_satir = eg[eg["label"] == ornekler[secim]].iloc[0]
        for s in ortak.OZNITELIKLER:
            taban[s] = ornek_satir[s]

    c1, c2, c3 = st.columns(3)
    with c1:
        protocol = st.selectbox("protocol_type", sorted(eg["protocol_type"].unique()),
                                index=sorted(eg["protocol_type"].unique()).index(taban["protocol_type"]))
        service = st.selectbox("service (hedef servis)", sorted(eg["service"].unique()),
                               index=sorted(eg["service"].unique()).index(taban["service"]))
        flag = st.selectbox("flag (durum)", sorted(eg["flag"].unique()),
                            index=sorted(eg["flag"].unique()).index(taban["flag"]))
        logged_in = st.selectbox("logged_in (oturum)", [0, 1], index=int(taban["logged_in"]))
    with c2:
        src_bytes = st.number_input("src_bytes", value=float(taban["src_bytes"]), step=100.0)
        dst_bytes = st.number_input("dst_bytes", value=float(taban["dst_bytes"]), step=100.0)
        duration = st.number_input("duration (sn)", value=float(taban["duration"]), step=1.0)
        count = st.number_input("count", value=float(taban["count"]), step=1.0)
    with c3:
        serror_rate = st.slider("serror_rate", 0.0, 1.0, float(taban["serror_rate"]))
        same_srv_rate = st.slider("same_srv_rate", 0.0, 1.0, float(taban["same_srv_rate"]))
        dst_host_srv_count = st.number_input("dst_host_srv_count", value=float(taban["dst_host_srv_count"]), step=1.0)
        dst_host_same_srv_rate = st.slider("dst_host_same_srv_rate", 0.0, 1.0, float(taban["dst_host_same_srv_rate"]))

    # Kullanıcı girdilerini taban satıra işle
    taban.update({
        "protocol_type": protocol, "service": service, "flag": flag,
        "logged_in": logged_in, "src_bytes": src_bytes, "dst_bytes": dst_bytes,
        "duration": duration, "count": count, "serror_rate": serror_rate,
        "same_srv_rate": same_srv_rate, "dst_host_srv_count": dst_host_srv_count,
        "dst_host_same_srv_rate": dst_host_same_srv_rate,
    })

    if st.button("🔍 Tahmin Et", type="primary"):
        X = pd.DataFrame([taban])[ortak.OZNITELIKLER]
        tahmin = int(ikili_model.predict(X)[0])
        olasilik = float(ikili_model.predict_proba(X)[0, 1])
        k1, k2 = st.columns(2)
        with k1:
            if tahmin == 1:
                st.error(f"### 🚨 SALDIRI\nSaldırı olasılığı: **%{olasilik*100:.1f}**")
            else:
                st.success(f"### ✅ NORMAL\nSaldırı olasılığı: **%{olasilik*100:.1f}**")
        with k2:
            if cok_model is not None:
                kat_kod = {i: k for i, k in enumerate(ortak.KATEGORI_SIRA)}
                kt = int(cok_model.predict(X)[0])
                st.info(f"### Kategori tahmini\n**{kat_kod.get(kt, '?')}**")
        st.progress(olasilik, text=f"Saldırı olasılığı %{olasilik*100:.1f}")

# ── SEKME 2: MODEL KARŞILAŞTIRMASI ───────────────────────────────────────────
with sekme2:
    st.subheader("Test seti başarımı")
    mpath = ortak.SONUC_DIZIN / "model_metrics.csv"
    if mpath.exists():
        st.dataframe(pd.read_csv(mpath), width="stretch")
    for fig in ["fig_model_f1.png", "fig_roc.png", "fig_genelleme_acigi.png",
                "fig_confusion_ikili.png", "fig_oznitelik_onem.png"]:
        fpath = ortak.SONUC_DIZIN / fig
        if fpath.exists():
            st.image(str(fpath), width="stretch")

# ── SEKME 3: LLM vs KLASİK ML ────────────────────────────────────────────────
with sekme3:
    st.subheader("LLM (sıfır-atış) vs eğitimli klasik model")
    lpath = ortak.SONUC_DIZIN / "llm_karsilastirma.json"
    if lpath.exists():
        d = json.loads(lpath.read_text(encoding="utf-8"))
        k1, k2, k3 = st.columns(3)
        k1.metric("Klasik ML doğruluk", f"%{d['dogruluk']['Klasik ML']*100:.1f}")
        k2.metric("LLM doğruluk", f"%{d['dogruluk']['LLM (zero-shot)']*100:.1f}")
        k3.metric("LLM gecikme (akış başına)", f"{d['gecikme_sn']['LLM (zero-shot)']:.2f} sn")
        st.json(d)
        fpath = ortak.SONUC_DIZIN / "fig_llm_karsilastirma.png"
        if fpath.exists():
            st.image(str(fpath), width="stretch")
    else:
        st.info(
            "LLM karşılaştırması henüz çalıştırılmadı. "
            "`kod/.env` içine GEMINI_API_KEY ekleyip "
            "`python kod/04_llm_karsilastirma.py` çalıştırın."
        )
