"""
05_figurler.py — FAZ 5: Makale figürlerinin üretimi.

03/04/07 adımlarının kaydettiği CSV/JSON sonuçlarından tüm figürleri üretir.
Tüm figürler 220 DPI, Türkçe etiketli ve ortak.RENK paletindedir.

Çıktılar (sonuclar/):
  fig_kategori_dagilim, fig_model_f1, fig_genelleme_acigi, fig_confusion_ikili,
  fig_confusion_cok, fig_roc, fig_oznitelik_onem, fig_fpr, fig_capraz_tur,
  fig_llm_karsilastirma, fig_llm_kategori, fig_prompt_ablasyon, fig_fewshot
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ortak

plt.rcParams.update({"figure.dpi": 220, "savefig.dpi": 220, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})
S = ortak.SONUC_DIZIN


def kaydet(fig, ad: str) -> None:
    fig.tight_layout()
    fig.savefig(S / ad, bbox_inches="tight")
    plt.close(fig)
    print("yazıldı:", ad)


def _var(ad: str) -> bool:
    return (S / ad).exists()


def fig_kategori_dagilim() -> None:
    df = pd.read_csv(S / "kategori_dagilim.csv", index_col="kategori")
    x = np.arange(len(df)); g = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(x - g / 2, df["egitim"], g, label="Eğitim", color=ortak.RENK["normal"])
    ax.bar(x + g / 2, df["test"], g, label="Test", color=ortak.RENK["saldiri"])
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(df.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Kayıt sayısı (log)")
    ax.set_title("CICIoT2023 DDoS sınıf dağılımı (eğitim vs test)")
    ax.legend()
    kaydet(fig, "fig_kategori_dagilim.png")


def fig_model_f1() -> None:
    m = pd.read_csv(S / "model_metrics.csv")
    ik = m[m["gorev"] == "ikili"].set_index("model")["f1_makro"]
    ck = m[m["gorev"] == "cok-sinifli"].set_index("model")["f1_makro"]
    modeller = ik.index.tolist(); x = np.arange(len(modeller)); g = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - g / 2, ik.values, g, label="İkili", color=ortak.RENK["normal"])
    ax.bar(x + g / 2, ck.reindex(modeller).values, g, label="Çok sınıflı", color=ortak.RENK["vurgu"])
    for i, v in enumerate(ik.values):
        ax.text(i - g / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    for i, v in enumerate(ck.reindex(modeller).values):
        ax.text(i + g / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(modeller, rotation=10)
    ax.set_ylim(0, 1.08); ax.set_ylabel("F1-makro (test)")
    ax.set_title("Modellerin test başarımı (F1-makro)")
    ax.legend()
    kaydet(fig, "fig_model_f1.png")


def fig_genelleme_acigi() -> None:
    cv = pd.read_csv(S / "cv_sonuc.csv").set_index("model")["cv_f1_ort"]
    m = pd.read_csv(S / "model_metrics.csv")
    test = m[m["gorev"] == "ikili"].set_index("model")["f1_makro"]
    modeller = cv.index.tolist(); x = np.arange(len(modeller)); g = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - g / 2, cv.values, g, label="Çapraz doğrulama (eğitim)", color=ortak.RENK["gri"])
    ax.bar(x + g / 2, test.reindex(modeller).values, g, label="Test (CICIoT2023)",
           color=ortak.RENK["saldiri"])
    ax.set_xticks(x); ax.set_xticklabels(modeller, rotation=10)
    ax.set_ylim(0, 1.08); ax.set_ylabel("F1-makro")
    ax.set_title("Çapraz doğrulama (eğitim) vs test başarımı (in-distribution)")
    ax.legend()
    kaydet(fig, "fig_genelleme_acigi.png")


def _confusion(dosya: str, baslik: str, cikti: str) -> None:
    df = pd.read_csv(S / dosya, index_col=0)
    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(df.values, cmap="Blues")
    ax.set_xticks(range(len(df.columns))); ax.set_xticklabels(df.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(df.index))); ax.set_yticklabels(df.index)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(baslik)
    enb = df.values.max()
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > enb * 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    kaydet(fig, cikti)


def fig_confusion() -> None:
    _confusion("confusion_ikili.csv", "Karışıklık matrisi (ikili, en iyi model)",
               "fig_confusion_ikili.png")
    _confusion("confusion_cok.csv", "Karışıklık matrisi (çok-sınıflı, en iyi model)",
               "fig_confusion_cok.png")


def fig_roc() -> None:
    roc = json.loads((S / "roc_data.json").read_text(encoding="utf-8"))
    renkler = [ortak.RENK["normal"], ortak.RENK["saldiri"], ortak.RENK["mor"]]
    fig, ax = plt.subplots(figsize=(6, 5))
    for (ad, d), c in zip(roc.items(), renkler):
        ax.plot(d["fpr"], d["tpr"], label=f"{ad} (AUC={d['auc']:.3f})", color=c, lw=2)
    ax.plot([0, 1], [0, 1], "--", color=ortak.RENK["gri"], lw=1)
    ax.set_xlabel("Yanlış Pozitif Oranı"); ax.set_ylabel("Doğru Pozitif Oranı")
    ax.set_title("ROC eğrileri (ikili sınıflandırma)")
    ax.legend(loc="lower right")
    kaydet(fig, "fig_roc.png")


def fig_oznitelik_onem() -> None:
    df = pd.read_csv(S / "oznitelik_onem.csv").head(15).iloc[::-1]
    adlar = (df["oznitelik"].str.replace("kat__", "", regex=False)
             .str.replace("say__", "", regex=False))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(adlar, df["onem"], color=ortak.RENK["vurgu"])
    ax.set_xlabel("Önem (Gini)")
    ax.set_title("En önemli 15 öznitelik (en iyi ikili model)")
    kaydet(fig, "fig_oznitelik_onem.png")


def fig_fpr() -> None:
    """İkili görevde model başına yanlış pozitif oranı (FPR) — yanlış alarm."""
    m = pd.read_csv(S / "model_metrics.csv")
    ik = m[m["gorev"] == "ikili"]
    if "fpr" not in ik.columns:
        print("atlandı: fpr sütunu yok (03 yeniden çalışmalı)")
        return
    modeller = ik["model"].tolist()
    fpr = ik["fpr"].to_numpy() * 100  # yüzde
    x = np.arange(len(modeller))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x, fpr, 0.5, color=ortak.RENK["saldiri"])
    for i, v in enumerate(fpr):
        ax.text(i, v + max(fpr) * 0.02 + 0.001, f"%{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(modeller, rotation=10)
    ax.set_ylabel("Yanlış Pozitif Oranı (%)")
    ax.set_title("İkili görevde yanlış alarm oranı (FPR) — düşük = iyi")
    kaydet(fig, "fig_fpr.png")


def fig_capraz_tur() -> None:
    """Çapraz-tür: görülmemiş alt-tür tespit duyarlılığı (ML vs LLM) + Normal FPR."""
    yol = S / "capraz_tur_ml.csv"
    if not yol.exists():
        print("atlandı: capraz_tur_ml.csv yok (07 çalışmadı)")
        return
    df = pd.read_csv(yol)
    llm_yol = S / "capraz_tur_llm.csv"
    if llm_yol.exists():
        df = df.merge(pd.read_csv(llm_yol), on="gorulmeyen_tur", how="left")
    turler = df["gorulmeyen_tur"].tolist()
    x = np.arange(len(turler))
    var_llm = "llm_duyarlilik" in df.columns
    g = 0.38 if var_llm else 0.5
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.bar(x - (g / 2 if var_llm else 0), df["ml_duyarlilik"], g,
           label="Eğitimli ML (tür görülmemiş)", color=ortak.RENK["normal"])
    if var_llm:
        ax.bar(x + g / 2, df["llm_duyarlilik"], g, label="Sıfır-atış LLM",
               color=ortak.RENK["saldiri"])
    for i, v in enumerate(df["ml_duyarlilik"]):
        ax.text(i - (g / 2 if var_llm else 0), v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    if var_llm:
        for i, v in enumerate(df["llm_duyarlilik"]):
            ax.text(i + g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(turler, rotation=10)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Tespit duyarlılığı (saldırı yakalama)")
    ax.set_title("Çapraz-tür genelleme: görülmemiş DDoS alt-türünün tespiti")
    ax.legend(loc="lower left")
    kaydet(fig, "fig_capraz_tur.png")


def fig_llm_karsilastirma() -> None:
    yol = S / "llm_karsilastirma.json"
    if not yol.exists():
        print("atlandı: llm_karsilastirma.json yok"); return
    d = json.loads(yol.read_text(encoding="utf-8"))
    yontemler = list(d["dogruluk"].keys())
    dog = [d["dogruluk"][y] for y in yontemler]
    f1 = [d["f1_makro"][y] for y in yontemler]
    # CI varsa hata çubuğu
    ci = d.get("dogruluk_ci95", {})
    err = None
    if ci:
        err = np.array([[dog[i] - ci[y][0] for i, y in enumerate(yontemler)],
                        [ci[y][1] - dog[i] for i, y in enumerate(yontemler)]])
    x = np.arange(len(yontemler)); g = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.bar(x - g / 2, dog, g, label="Doğruluk", color=ortak.RENK["normal"],
           yerr=err, capsize=4, error_kw={"ecolor": ortak.RENK["gri"]})
    ax.bar(x + g / 2, f1, g, label="F1-makro", color=ortak.RENK["saldiri"])
    for i, v in enumerate(dog):
        ax.text(i - g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(f1):
        ax.text(i + g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(yontemler, rotation=8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Skor (aynı örneklem, %95 CI)")
    ax.set_title("LLM vs klasik ML (ikili, dengeli test örneklemi)")
    ax.legend()
    kaydet(fig, "fig_llm_karsilastirma.png")


def fig_llm_kategori() -> None:
    yol = S / "llm_tahminler.csv"
    if not yol.exists():
        print("atlandı: llm_tahminler.csv yok"); return
    df = pd.read_csv(yol)
    df["ml_dogru"] = (df["klasik"] == df["gercek"]).astype(int)
    df["llm_dogru"] = (df["llm"] == df["gercek"]).astype(int)
    g = df.groupby("kategori")[["ml_dogru", "llm_dogru"]].mean()
    adet = df["kategori"].value_counts()
    sira = [k for k in ortak.KATEGORI_SIRA if k in g.index]
    g = g.reindex(sira)
    etiket = [f"{k}\n(n={adet[k]})" for k in sira]
    x = np.arange(len(g)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x - w / 2, g["ml_dogru"], w, label="Klasik ML", color=ortak.RENK["normal"])
    ax.bar(x + w / 2, g["llm_dogru"], w, label="LLM (Gemini)", color=ortak.RENK["saldiri"])
    ax.set_xticks(x); ax.set_xticklabels(etiket, fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Doğru sınıflandırma oranı")
    ax.set_title("Kategori bazında doğru tespit (örneklem): ML vs LLM")
    ax.legend()
    kaydet(fig, "fig_llm_kategori.png")


def fig_prompt_ablasyon() -> None:
    yol = S / "llm_prompt_ablasyon.csv"
    if not yol.exists():
        print("atlandı: llm_prompt_ablasyon.csv yok"); return
    df = pd.read_csv(yol)
    x = np.arange(len(df)); g = 0.38
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.bar(x - g / 2, df["dogruluk"], g, label="Doğruluk", color=ortak.RENK["normal"])
    ax.bar(x + g / 2, df["f1_makro"], g, label="F1-makro", color=ortak.RENK["vurgu"])
    for i, v in enumerate(df["dogruluk"]):
        ax.text(i - g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(df["f1_makro"]):
        ax.text(i + g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.prompt}\n({r.dil})" for r in df.itertuples()], fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Skor (ablasyon örneklemi)")
    ax.set_title("Sıfır-atış LLM: istem/dil varyasyonlarının etkisi")
    ax.legend()
    kaydet(fig, "fig_prompt_ablasyon.png")


def fig_fewshot() -> None:
    yol = S / "llm_fewshot.csv"
    if not yol.exists():
        print("atlandı: llm_fewshot.csv yok"); return
    df = pd.read_csv(yol)
    x = np.arange(len(df)); g = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x - g / 2, df["dogruluk"], g, label="Doğruluk", color=ortak.RENK["normal"])
    ax.bar(x + g / 2, df["f1_makro"], g, label="F1-makro", color=ortak.RENK["saldiri"])
    for i, v in enumerate(df["dogruluk"]):
        ax.text(i - g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(df["f1_makro"]):
        ax.text(i + g / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(df["yaklasim"], fontsize=9)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Skor (ablasyon örneklemi)")
    ax.set_title("Sıfır-atış vs az-atış (few-shot) LLM başarımı")
    ax.legend()
    kaydet(fig, "fig_fewshot.png")


def main() -> None:
    fig_kategori_dagilim()
    fig_model_f1()
    fig_genelleme_acigi()
    fig_confusion()
    fig_roc()
    fig_oznitelik_onem()
    fig_fpr()
    fig_capraz_tur()
    fig_llm_karsilastirma()
    fig_llm_kategori()
    fig_prompt_ablasyon()
    fig_fewshot()
    print("\nTüm figürler sonuclar/ altına yazıldı.")


if __name__ == "__main__":
    main()
