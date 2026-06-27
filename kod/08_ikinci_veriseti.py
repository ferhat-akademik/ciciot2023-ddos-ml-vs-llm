"""
08_ikinci_veriseti.py — FAZ 8: İkinci veri kümesi üzerinde kısa doğrulama (NSL-KDD).

Gerekçe: Ana değerlendirme tek bir güncel kümeyle (CICIoT2023) yürütülmüştür.
Yöntemin başka bir kıyaslama kümesine taşınabilirliğini ve veri kümesi zorluğunun başarıma
etkisini göstermek amacıyla, aynı ön işleme + XGBoost hattı klasik NSL-KDD kümesinin resmi
eğitim/test bölmelerinde (KDDTrain+ / KDDTest+) yeniden çalıştırılır.

Beklenen okuma: NSL-KDD'nin eğitim ve test bölmeleri arasında bilinen bir dağılım farkı
bulunduğundan, aynı modelin burada CICIoT2023'tekinden belirgin biçimde düşük (≈0.75-0.80
makro-F1) başarım vermesi beklenir. Bu kontrast, CICIoT2023'teki neredeyse kusursuz başarımın
modelden değil kümenin ayrılabilirliğinden kaynaklandığı yorumunu güçlendirir.

Çıktı: sonuclar/ikinci_veriseti.csv
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

import ortak  # yalnız SEED ve SONUC_DIZIN için

KOD = ortak.KOD_DIZIN
EGITIM = KOD / "data" / "KDDTrain+.txt"
TEST = KOD / "data" / "KDDTest+.txt"

SUTUN = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]
KATEGORIK = ["protocol_type", "service", "flag"]
OZNITELIK = SUTUN[:-2]
SAYISAL = [s for s in OZNITELIK if s not in KATEGORIK]


def yukle(dosya):
    df = pd.read_csv(dosya, header=None, names=SUTUN)
    df["ikili"] = (df["label"] != "normal").astype(int)
    return df


def main():
    ortak.dizinleri_hazirla()
    eg, te = yukle(EGITIM), yukle(TEST)
    Xtr, Xte = eg[OZNITELIK], te[OZNITELIK]
    ytr, yte = eg["ikili"].to_numpy(), te["ikili"].to_numpy()

    # Ön işleme: kategorik one-hot (bilinmeyen kategoriler test'te güvenle yoksayılır)
    on = ColumnTransformer([
        ("kat", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
        ("say", "passthrough", SAYISAL),
    ])
    spw = float((ytr == 0).sum()) / float(max((ytr == 1).sum(), 1))
    clf = XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.2, subsample=0.9,
        colsample_bytree=0.9, tree_method="hist", objective="binary:logistic",
        scale_pos_weight=spw, n_jobs=-1, random_state=ortak.SEED, eval_metric="logloss")
    boru = Pipeline([("on", on), ("sinif", clf)])
    boru.fit(Xtr, ytr)
    tah = boru.predict(Xte)
    olas = boru.predict_proba(Xte)[:, 1]

    tn, fp, fn, tp = confusion_matrix(yte, tah, labels=[0, 1]).ravel()
    satir = {
        "veri_kumesi": "NSL-KDD (KDDTest+)",
        "model": "XGBoost (ikili)",
        "egitim_kayit": int(len(eg)),
        "test_kayit": int(len(te)),
        "dogruluk": round(accuracy_score(yte, tah), 4),
        "f1_makro": round(f1_score(yte, tah, average="macro", zero_division=0), 4),
        "kesinlik_makro": round(precision_score(yte, tah, average="macro", zero_division=0), 4),
        "duyarlilik_makro": round(recall_score(yte, tah, average="macro", zero_division=0), 4),
        "mcc": round(matthews_corrcoef(yte, tah), 4),
        "fpr": round(fp / (fp + tn) if (fp + tn) else 0.0, 5),
        "roc_auc": round(roc_auc_score(yte, olas), 4),
    }
    pd.DataFrame([satir]).to_csv(ortak.SONUC_DIZIN / "ikinci_veriseti.csv", index=False)
    print("NSL-KDD ikili (KDDTest+):")
    for k, v in satir.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
