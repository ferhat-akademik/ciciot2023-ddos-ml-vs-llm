"""
06_shap_analizi.py — FAZ 6: SHAP ile açıklanabilirlik (küresel + örnek düzeyi).

Yapılanlar:
  1. En iyi ikili model (RF) için küresel SHAP önemi (ortalama |SHAP|) ve bir saldırı
     akışı için yerel katkı çizilir.
  2. ÖRNEK DÜZEYİ KARŞILAŞTIRMA: doğru sınıflandırılan bir saldırı akışı ile yanlış
     sınıflandırılan bir akış yan yana çizilir. RF ikili görevde hatasız olduğundan
     (F1=1.0), hatalı örnek üretebilmek için aynı hiperparametrelerle hızlı bir ikili
     XGBoost eğitilir; bu model birkaç akışı yanlış sınıflar ve SHAP ile karşılaştırılır.

Çıktılar:
  sonuclar/fig_shap_ozet.png, sonuclar/fig_shap_yerel.png
  sonuclar/fig_shap_ornek_karsilastirma.png
  sonuclar/shap_ozet.csv, sonuclar/shap_ornekler.csv
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import ortak

plt.rcParams.update({"figure.dpi": 220, "savefig.dpi": 220, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})


def temiz_ad(ad: str) -> str:
    return ad.replace("say__", "").replace("kat__", "")


def _yerel_bar(ax, adlar, katki, baslik):
    sirali = np.argsort(np.abs(katki))[::-1][:12]
    sirali = sirali[np.argsort(katki[sirali])]
    renkler = [ortak.RENK["saldiri"] if katki[i] > 0 else ortak.RENK["normal"] for i in sirali]
    ax.barh([adlar[i] for i in sirali], [katki[i] for i in sirali], color=renkler)
    ax.axvline(0, color=ortak.RENK["gri"], lw=0.8)
    ax.set_title(baslik, fontsize=10)
    ax.set_xlabel("SHAP katkısı")


def main() -> None:
    ortak.dizinleri_hazirla()
    boru = joblib.load(ortak.MODEL_DIZIN / "ikili_rf.pkl")
    on = boru.named_steps["on"]
    clf = boru.named_steps["sinif"]

    _, te = ortak.egitim_test_yukle()
    ornek = te.iloc[:2000].reset_index(drop=True)
    X = on.transform(ornek[ortak.OZNITELIKLER])
    adlar = [temiz_ad(a) for a in on.get_feature_names_out()]

    import shap as shaplib
    explainer = shaplib.TreeExplainer(clf)
    sv = np.array(explainer.shap_values(X, check_additivity=False))
    if sv.ndim == 3:
        sv = sv[1] if sv.shape[0] == 2 else (sv[:, :, 1] if sv.shape[-1] == 2 else sv[..., -1])
    shap = sv

    # ── Küresel önem ────────────────────────────────────────────────────────
    mean_abs = np.abs(shap).mean(0)
    df = pd.DataFrame({"oznitelik": adlar, "onem": mean_abs}).sort_values("onem", ascending=False)
    df.head(20).to_csv(ortak.SONUC_DIZIN / "shap_ozet.csv", index=False)

    top = df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.barh(top["oznitelik"], top["onem"], color=ortak.RENK["vurgu"])
    ax.set_xlabel("Ortalama |SHAP| (saldırı sınıfı katkısı)")
    ax.set_title(f"SHAP ile küresel öznitelik önemi ({clf.__class__.__name__}, ikili)")
    fig.tight_layout()
    fig.savefig(ortak.SONUC_DIZIN / "fig_shap_ozet.png", bbox_inches="tight")
    plt.close(fig)
    print("yazıldı: fig_shap_ozet.png")

    # ── Yerel açıklama (bir saldırı akışı) ──────────────────────────────────
    saldiri_mask = (ornek["label"] == "DDoS-SYN_Flood").to_numpy()
    idx = int(np.where(saldiri_mask)[0][0]) if saldiri_mask.any() else int(np.argmax(shap.sum(1)))
    fig, ax = plt.subplots(figsize=(7.2, 5))
    _yerel_bar(ax, adlar, shap[idx], f"Tek bir akış için SHAP katkıları "
                                     f"(gerçek etiket: {ornek.iloc[idx]['label']})")
    ax.set_xlabel("SHAP katkısı  (sağ/turuncu → saldırı, sol/mavi → normal)")
    fig.tight_layout()
    fig.savefig(ortak.SONUC_DIZIN / "fig_shap_yerel.png", bbox_inches="tight")
    plt.close(fig)
    print("yazıldı: fig_shap_yerel.png")

    # ── Örnek düzeyi: DOĞRU vs YANLIŞ sınıflandırma (XGBoost ile) ─────────────
    eg, _ = ortak.egitim_test_yukle()
    ytr = eg["ikili"].to_numpy()
    spw = float((ytr == 0).sum()) / float(max((ytr == 1).sum(), 1))
    xgb_boru = Pipeline([
        ("on", ortak.on_isleyici_olustur(olcekle=False)),
        ("sinif", XGBClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.2, subsample=0.9,
            colsample_bytree=0.9, tree_method="hist", objective="binary:logistic",
            scale_pos_weight=spw, n_jobs=-1, random_state=ortak.SEED, eval_metric="logloss")),
    ])
    xgb_boru.fit(eg[ortak.OZNITELIKLER], ytr)
    yte = te["ikili"].to_numpy()
    tah = xgb_boru.predict(te[ortak.OZNITELIKLER])

    dogru_saldiri = np.where((yte == 1) & (tah == 1))[0]
    yanlis = np.where(yte != tah)[0]
    xgb_clf = xgb_boru.named_steps["sinif"]
    xgb_on = xgb_boru.named_steps["on"]
    xgb_adlar = [temiz_ad(a) for a in xgb_on.get_feature_names_out()]
    xgb_exp = shaplib.TreeExplainer(xgb_clf)

    if len(dogru_saldiri) and len(yanlis):
        i_dogru = int(dogru_saldiri[0])
        # En "öğretici" hata: gerçek saldırı olup Normal denen (kaçırılan) varsa onu seç
        kacirilan = np.where((yte == 1) & (tah == 0))[0]
        i_yanlis = int(kacirilan[0]) if len(kacirilan) else int(yanlis[0])

        Xi = xgb_on.transform(te.iloc[[i_dogru, i_yanlis]][ortak.OZNITELIKLER])
        sv2 = np.array(xgb_exp.shap_values(Xi, check_additivity=False))
        if sv2.ndim == 3:
            sv2 = sv2[1] if sv2.shape[0] == 2 else (sv2[:, :, 1] if sv2.shape[-1] == 2 else sv2[..., -1])

        def aciklama(i, sira):
            g = te.iloc[i]["ikili"]; p = tah[i]
            durum = "DOĞRU" if g == p else "YANLIŞ"
            return (f"{durum}: gerçek={ortak.IKILI_AD[g]}, tahmin={ortak.IKILI_AD[p]} "
                    f"({te.iloc[i]['label']})")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        _yerel_bar(axes[0], xgb_adlar, sv2[0], aciklama(i_dogru, 0))
        _yerel_bar(axes[1], xgb_adlar, sv2[1], aciklama(i_yanlis, 1))
        fig.suptitle("Örnek düzeyi SHAP: doğru vs yanlış sınıflandırılan akış (XGBoost, ikili)",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(ortak.SONUC_DIZIN / "fig_shap_ornek_karsilastirma.png", bbox_inches="tight")
        plt.close(fig)
        print("yazıldı: fig_shap_ornek_karsilastirma.png")

        pd.DataFrame([
            {"rol": "dogru_saldiri", "indeks": i_dogru, "gercek": int(yte[i_dogru]),
             "tahmin": int(tah[i_dogru]), "label": te.iloc[i_dogru]["label"]},
            {"rol": "yanlis", "indeks": i_yanlis, "gercek": int(yte[i_yanlis]),
             "tahmin": int(tah[i_yanlis]), "label": te.iloc[i_yanlis]["label"]},
        ]).to_csv(ortak.SONUC_DIZIN / "shap_ornekler.csv", index=False)
    else:
        print("Uyarı: XGBoost ikili görevde doğru/yanlış örnek çifti bulunamadı (atlandı).")

    print("\nEn etkili 8 öznitelik (SHAP):")
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
