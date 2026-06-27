"""
03_model_egitim.py — FAZ 3: Model eğitimi, değerlendirme ve istatistiksel doğrulama.

Yapılanlar:
  1. Üç model eğitilir: Lojistik Regresyon (taban), Rastgele Orman, XGBoost.
  2. İki görev: ikili (Normal/DDoS) ve çok-sınıflı (Normal + DDoS alt-türleri).
  3. CICIoT2023 katmanlı eğitim/test bölmesi (SEED) üzerinde eğitilir ve değerlendirilir.
  4. Sınıf dengesizliği ele alınır: class_weight='balanced' (LogReg/RF), scale_pos_weight
     (XGBoost ikili) ve dengeli sample_weight (XGBoost çok-sınıflı).
  5. METRİKLER: doğruluk, makro kesinlik/duyarlılık/F1, ağırlıklı F1, ROC-AUC,
     YANLIŞ POZİTİF ORANI (FPR) ve MATTHEWS KORELASYON KATSAYISI (MCC).
  6. Sınıf bazlı duyarlılık raporu (çok-sınıflı; nadir sınıflar için kritik).
  7. HİPERPARAMETRE DUYARLILIK ARAMASI (ızgara): seçilen değerlerin gerekçesi.
  8. İSTATİSTİKSEL ANLAMLILIK: McNemar (model çiftleri, ikili test) + Wilcoxon
     işaretli sıralı testi (5-katlı CV kat skorları).
  9. 5-katlı çapraz doğrulama (ikili, kat skorları saklanır).
  10. Karışıklık matrisleri, ROC eğrisi verileri, öznitelik önemi ve en iyi modeller.

Çıktılar:
  model/ikili_rf.pkl, model/cok_rf.pkl, model/best_model.txt
  sonuclar/model_metrics.csv          (FPR + MCC sütunları dahil)
  sonuclar/cv_sonuc.csv, sonuclar/cv_kat_skorlari.csv
  sonuclar/confusion_ikili.csv, sonuclar/confusion_cok.csv
  sonuclar/sinif_bazli_rapor_cok.csv  (çok-sınıflı, sınıf bazlı)
  sonuclar/hiperparametre_duyarlilik.csv
  sonuclar/istatistik_testler.json    (McNemar + Wilcoxon)
  sonuclar/roc_data.json, sonuclar/oznitelik_onem.csv
  sonuclar/test_tahmin_ikili.csv
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import ortak

MODELLER = ["Lojistik Regresyon", "Rastgele Orman", "XGBoost"]


def model_kur(ad: str, n_sinif: int, spw: float | None = None, **uyarla) -> Pipeline:
    """Verilen ad için ön işleme + sınıflandırıcı boru hattını döndürür.
    `uyarla` ile hiperparametre duyarlılık aramasında değer geçersiz kılınabilir."""
    if ad == "Lojistik Regresyon":
        sinif = LogisticRegression(
            C=uyarla.get("C", 1.0),
            max_iter=2000, random_state=ortak.SEED, class_weight="balanced",
        )
        on = ortak.on_isleyici_olustur(olcekle=True)
    elif ad == "Rastgele Orman":
        sinif = RandomForestClassifier(
            n_estimators=uyarla.get("n_estimators", 200),
            max_features=uyarla.get("max_features", "sqrt"),
            n_jobs=-1, random_state=ortak.SEED, class_weight="balanced",
        )
        on = ortak.on_isleyici_olustur(olcekle=False)
    elif ad == "XGBoost":
        sinif = XGBClassifier(
            n_estimators=uyarla.get("n_estimators", 300),
            max_depth=uyarla.get("max_depth", 8),
            learning_rate=uyarla.get("learning_rate", 0.2),
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            objective="binary:logistic" if n_sinif == 2 else "multi:softprob",
            num_class=None if n_sinif == 2 else n_sinif,
            scale_pos_weight=spw if n_sinif == 2 else None,
            n_jobs=-1, random_state=ortak.SEED, eval_metric="logloss",
        )
        on = ortak.on_isleyici_olustur(olcekle=False)
    else:
        raise ValueError(ad)
    return Pipeline([("on", on), ("sinif", sinif)])


def _fpr_ikili(yte, tahmin) -> float:
    """Yanlış pozitif oranı (FPR) = FP / (FP + TN), pozitif=saldırı(1) iken
    Normal sınıfının yanlışlıkla saldırı işaretlenme oranı (yanlış alarm oranı)."""
    tn, fp, fn, tp = confusion_matrix(yte, tahmin, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


def degerlendir(ad, gorev, boru, Xtr, ytr, Xte, yte, sample_weight=None):
    """Modeli eğitir, test üzerinde değerlendirir; (metrik, tahmin, roc) döndürür."""
    t0 = time.perf_counter()
    fit_kw = {"sinif__sample_weight": sample_weight} if sample_weight is not None else {}
    boru.fit(Xtr, ytr, **fit_kw)
    egitim_sure = time.perf_counter() - t0

    t1 = time.perf_counter()
    tahmin = boru.predict(Xte)
    tahmin_sure = time.perf_counter() - t1

    metrik = {
        "model": ad,
        "gorev": gorev,
        "dogruluk": round(accuracy_score(yte, tahmin), 4),
        "kesinlik_makro": round(precision_score(yte, tahmin, average="macro", zero_division=0), 4),
        "duyarlilik_makro": round(recall_score(yte, tahmin, average="macro", zero_division=0), 4),
        "f1_makro": round(f1_score(yte, tahmin, average="macro", zero_division=0), 4),
        "f1_agirlikli": round(f1_score(yte, tahmin, average="weighted", zero_division=0), 4),
        "mcc": round(matthews_corrcoef(yte, tahmin), 4),
        "egitim_sure_sn": round(egitim_sure, 2),
        "tahmin_sure_sn": round(tahmin_sure, 3),
    }

    if gorev == "ikili":
        metrik["fpr"] = round(_fpr_ikili(yte, tahmin), 5)
        olasilik = boru.predict_proba(Xte)[:, 1]
        metrik["roc_auc"] = round(roc_auc_score(yte, olasilik), 4)
        fpr, tpr, _ = roc_curve(yte, olasilik)
        return metrik, tahmin, (fpr, tpr)
    return metrik, tahmin, None


def hiperparametre_duyarlilik(Xtr, ytr_ik, Xte, yte_ik, spw_ik) -> pd.DataFrame:
    """Her model için küçük bir ızgara taranır; ikili test makro-F1/FPR raporlanır.
    Amaç: hiperparametre seçimini gerekçelendirmek (duyarlılık tablosu)."""
    izgaralar = {
        "Lojistik Regresyon": [{"C": c} for c in (0.1, 1.0, 10.0)],
        "Rastgele Orman": [{"n_estimators": n} for n in (100, 200, 400)],
        "XGBoost": [
            {"n_estimators": 200, "max_depth": 6},
            {"n_estimators": 300, "max_depth": 8},
            {"n_estimators": 500, "max_depth": 10},
        ],
    }
    secili = {  # raporlanan (seçilen) yapılandırma
        "Lojistik Regresyon": {"C": 1.0},
        "Rastgele Orman": {"n_estimators": 200},
        "XGBoost": {"n_estimators": 300, "max_depth": 8},
    }
    satirlar = []
    for ad, kombinasyonlar in izgaralar.items():
        for kw in kombinasyonlar:
            boru = model_kur(ad, n_sinif=2, spw=spw_ik, **kw)
            t0 = time.perf_counter()
            boru.fit(Xtr, ytr_ik)
            sure = time.perf_counter() - t0
            tah = boru.predict(Xte)
            satirlar.append({
                "model": ad,
                "yapilandirma": ", ".join(f"{k}={v}" for k, v in kw.items()),
                "f1_makro": round(f1_score(yte_ik, tah, average="macro", zero_division=0), 4),
                "fpr": round(_fpr_ikili(yte_ik, tah), 5),
                "egitim_sure_sn": round(sure, 2),
                "secili": kw == secili[ad],
            })
            print(f"  [duyarlılık] {ad} {satirlar[-1]['yapilandirma']}: "
                  f"F1={satirlar[-1]['f1_makro']} FPR={satirlar[-1]['fpr']}")
    return pd.DataFrame(satirlar)


def mcnemar(y_dogru, tah_a, tah_b) -> dict:
    """İki modelin ikili tahminleri arasında McNemar testi (exact, binom).
    b = A doğru & B yanlış, c = A yanlış & B doğru. p = binom(b; b+c, 0.5)."""
    a_dogru = tah_a == y_dogru
    b_dogru = tah_b == y_dogru
    b = int(np.sum(a_dogru & ~b_dogru))
    c = int(np.sum(~a_dogru & b_dogru))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_deger": 1.0, "anlamli_05": False}
    p = float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    return {"b": b, "c": c, "p_deger": round(p, 6), "anlamli_05": p < 0.05}


def main() -> None:
    ortak.dizinleri_hazirla()
    eg, te = ortak.egitim_test_yukle()
    Xtr, Xte = eg[ortak.OZNITELIKLER], te[ortak.OZNITELIKLER]

    tum_metrik = []
    roc_data = {}

    # ── İKİLİ GÖREV ────────────────────────────────────────────────────────
    ytr_ik, yte_ik = eg["ikili"].to_numpy(), te["ikili"].to_numpy()
    spw_ik = float((ytr_ik == 0).sum()) / float(max((ytr_ik == 1).sum(), 1))
    ikili_tahminler = {}              # McNemar için
    en_iyi_ikili, en_iyi_f1 = None, -1.0
    for ad in MODELLER:
        boru = model_kur(ad, n_sinif=2, spw=spw_ik)
        metrik, tahmin, roc = degerlendir(ad, "ikili", boru, Xtr, ytr_ik, Xte, yte_ik)
        tum_metrik.append(metrik)
        ikili_tahminler[ad] = tahmin
        roc_data[ad] = {"fpr": roc[0].tolist(), "tpr": roc[1].tolist(), "auc": metrik["roc_auc"]}
        print(f"[ikili] {ad}: F1={metrik['f1_makro']} AUC={metrik['roc_auc']} "
              f"FPR={metrik['fpr']} MCC={metrik['mcc']} Doğruluk={metrik['dogruluk']}")
        if metrik["f1_makro"] > en_iyi_f1:
            en_iyi_f1, en_iyi_ikili = metrik["f1_makro"], (ad, boru, tahmin)

    ad_iy, boru_iy, tahmin_iy = en_iyi_ikili
    cm = confusion_matrix(yte_ik, tahmin_iy, labels=[0, 1])
    pd.DataFrame(cm, index=["Normal", "Saldırı"], columns=["Normal", "Saldırı"]).to_csv(
        ortak.SONUC_DIZIN / "confusion_ikili.csv"
    )
    pd.DataFrame({
        "gercek": yte_ik, "tahmin": tahmin_iy, "kategori": te["kategori"].to_numpy(),
    }).to_csv(ortak.SONUC_DIZIN / "test_tahmin_ikili.csv", index=False)
    joblib.dump(boru_iy, ortak.MODEL_DIZIN / "ikili_rf.pkl")

    # ── ÇOK-SINIFLI GÖREV ──────────────────────────────────────────────────
    kat_kod = {k: i for i, k in enumerate(ortak.KATEGORI_SIRA)}
    ytr_ck = eg["kategori"].map(kat_kod).to_numpy()
    yte_ck = te["kategori"].map(kat_kod).to_numpy()
    en_iyi_cok, en_iyi_cf1 = None, -1.0
    for ad in MODELLER:
        boru = model_kur(ad, n_sinif=len(ortak.KATEGORI_SIRA))
        sw = compute_sample_weight("balanced", ytr_ck) if ad == "XGBoost" else None
        metrik, tahmin, _ = degerlendir(
            ad, "cok-sinifli", boru, Xtr, ytr_ck, Xte, yte_ck, sample_weight=sw
        )
        tum_metrik.append(metrik)
        print(f"[çok]   {ad}: F1={metrik['f1_makro']} MCC={metrik['mcc']} "
              f"Doğruluk={metrik['dogruluk']}")
        if metrik["f1_makro"] > en_iyi_cf1:
            en_iyi_cf1, en_iyi_cok = metrik["f1_makro"], (ad, boru, tahmin)

    ad_ck, boru_ck, tahmin_ck = en_iyi_cok
    cm_ck = confusion_matrix(yte_ck, tahmin_ck, labels=range(len(ortak.KATEGORI_SIRA)))
    pd.DataFrame(cm_ck, index=ortak.KATEGORI_SIRA, columns=ortak.KATEGORI_SIRA).to_csv(
        ortak.SONUC_DIZIN / "confusion_cok.csv"
    )
    # Sınıf bazlı rapor (nadir sınıf duyarlılığı görünür olsun)
    rapor = classification_report(
        yte_ck, tahmin_ck, labels=range(len(ortak.KATEGORI_SIRA)),
        target_names=ortak.KATEGORI_SIRA, output_dict=True, zero_division=0,
    )
    sb = pd.DataFrame({
        k: {"kesinlik": round(v["precision"], 4), "duyarlilik": round(v["recall"], 4),
            "f1": round(v["f1-score"], 4), "destek": int(v["support"])}
        for k, v in rapor.items() if k in ortak.KATEGORI_SIRA
    }).T
    sb.index.name = "kategori"
    sb.to_csv(ortak.SONUC_DIZIN / "sinif_bazli_rapor_cok.csv")
    joblib.dump(boru_ck, ortak.MODEL_DIZIN / "cok_rf.pkl")

    # ── ÇAPRAZ DOĞRULAMA (ikili, F1-makro; kat skorları saklanır) ────────────
    print("\nÇapraz doğrulama (5-katlı, ikili)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=ortak.SEED)
    cv_satir, cv_kat = [], {}
    for ad in MODELLER:
        boru = model_kur(ad, n_sinif=2, spw=spw_ik)
        skor = cross_val_score(boru, Xtr, ytr_ik, cv=skf, scoring="f1_macro", n_jobs=-1)
        cv_kat[ad] = skor
        cv_satir.append({
            "model": ad,
            "cv_f1_ort": round(float(skor.mean()), 4),
            "cv_f1_std": round(float(skor.std()), 4),
        })
        print(f"  {ad}: {skor.mean():.4f} ± {skor.std():.4f}")
    pd.DataFrame(cv_satir).to_csv(ortak.SONUC_DIZIN / "cv_sonuc.csv", index=False)
    pd.DataFrame(cv_kat).to_csv(ortak.SONUC_DIZIN / "cv_kat_skorlari.csv", index=False)

    # ── HİPERPARAMETRE DUYARLILIK ARAMASI ───────────────────────────────────
    print("\nHiperparametre duyarlılık araması (ikili)...")
    dz = hiperparametre_duyarlilik(Xtr, ytr_ik, Xte, yte_ik, spw_ik)
    dz.to_csv(ortak.SONUC_DIZIN / "hiperparametre_duyarlilik.csv", index=False)

    # ── İSTATİSTİKSEL ANLAMLILIK TESTLERİ ────────────────────────────────────
    print("\nİstatistiksel anlamlılık testleri...")
    ciftler = [("Lojistik Regresyon", "Rastgele Orman"),
               ("Lojistik Regresyon", "XGBoost"),
               ("Rastgele Orman", "XGBoost")]
    mcnemar_sonuc, wilcoxon_sonuc = {}, {}
    for a, b in ciftler:
        anahtar = f"{a} vs {b}"
        mc = mcnemar(yte_ik, ikili_tahminler[a], ikili_tahminler[b])
        mcnemar_sonuc[anahtar] = mc
        print(f"  McNemar {anahtar}: b={mc['b']} c={mc['c']} p={mc['p_deger']} "
              f"anlamlı={mc['anlamli_05']}")
        # Wilcoxon (CV kat skorları); özdeş skorlarda test tanımsız → güvenli yakala
        try:
            sa, sb_ = cv_kat[a], cv_kat[b]
            if np.allclose(sa, sb_):
                w = {"istatistik": 0.0, "p_deger": 1.0, "anlamli_05": False, "not": "özdeş skorlar"}
            else:
                res = stats.wilcoxon(sa, sb_)
                w = {"istatistik": round(float(res.statistic), 4),
                     "p_deger": round(float(res.pvalue), 6),
                     "anlamli_05": bool(res.pvalue < 0.05)}
        except Exception as e:
            w = {"istatistik": None, "p_deger": None, "anlamli_05": None, "not": str(e)[:80]}
        wilcoxon_sonuc[anahtar] = w
        print(f"  Wilcoxon {anahtar}: {w}")
    (ortak.SONUC_DIZIN / "istatistik_testler.json").write_text(
        json.dumps({"mcnemar": mcnemar_sonuc, "wilcoxon": wilcoxon_sonuc,
                    "not": "McNemar: ikili test (45.000 örnek); Wilcoxon: 5-katlı CV kat skorları."},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── ÖZNİTELİK ÖNEMİ (en iyi ağaç tabanlı ikili model) ───────────────────
    try:
        on = boru_iy.named_steps["on"]
        sinif = boru_iy.named_steps["sinif"]
        adlar = on.get_feature_names_out()
        if hasattr(sinif, "feature_importances_"):
            onem = pd.DataFrame({"oznitelik": adlar, "onem": sinif.feature_importances_}) \
                .sort_values("onem", ascending=False).head(20)
            onem.to_csv(ortak.SONUC_DIZIN / "oznitelik_onem.csv", index=False)
            print("\nEn önemli 5 öznitelik:\n", onem.head())
    except Exception as e:
        print("Öznitelik önemi çıkarılamadı:", e)

    # ── METRİKLERİ KAYDET ───────────────────────────────────────────────────
    df_metrik = pd.DataFrame(tum_metrik)
    df_metrik.to_csv(ortak.SONUC_DIZIN / "model_metrics.csv", index=False)
    (ortak.SONUC_DIZIN / "roc_data.json").write_text(
        json.dumps(roc_data, ensure_ascii=False), encoding="utf-8"
    )
    (ortak.MODEL_DIZIN / "best_model.txt").write_text(
        f"ikili={ad_iy} (F1={en_iyi_f1:.4f}); cok={ad_ck} (F1={en_iyi_cf1:.4f})\n",
        encoding="utf-8",
    )

    print("\n==== TÜM METRİKLER ====")
    print(df_metrik.to_string(index=False))
    print("\nEn iyi ikili:", ad_iy, "| En iyi çok-sınıflı:", ad_ck)


if __name__ == "__main__":
    main()
