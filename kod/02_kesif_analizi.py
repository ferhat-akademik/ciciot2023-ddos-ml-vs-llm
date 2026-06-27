"""
02_kesif_analizi.py — FAZ 2: Keşifsel veri analizi (EDA).

Yapılanlar:
  1. Eğitim ve test setlerinde saldırı kategorilerinin dağılımı çıkarılır.
  2. En sık görülen DDoS alt-türleri ve protokol göstergeleri listelenir.
  3. Seçilmiş sayısal özniteliklerin Normal vs Saldırı için özet istatistikleri alınır.
  4. Sınıf dengesizliği oranı hesaplanır.

Çıktılar:
  sonuclar/kategori_dagilim.csv
  sonuclar/saldiri_turleri.csv
  sonuclar/protokol_dagilim.csv
  sonuclar/oznitelik_karsilastirma.csv
  sonuclar/kesif_ozeti.json
"""

from __future__ import annotations

import json

import pandas as pd

import ortak


def main() -> None:
    ortak.dizinleri_hazirla()
    eg, te = ortak.egitim_test_yukle()

    # 1) Kategori dağılımı (eğitim + test) tek tabloda
    kat = pd.DataFrame(
        {
            "egitim": eg["kategori"].value_counts(),
            "test": te["kategori"].value_counts(),
        }
    ).reindex(ortak.KATEGORI_SIRA).fillna(0).astype(int)
    kat["egitim_oran"] = (kat["egitim"] / kat["egitim"].sum()).round(4)
    kat.index.name = "kategori"
    kat.to_csv(ortak.SONUC_DIZIN / "kategori_dagilim.csv")

    # 2) En sık 15 saldırı (DDoS alt-tür) türü (eğitim)
    saldiri = eg.loc[eg["kategori"] != "Normal", "label"].value_counts().head(15)
    saldiri.index.name = "saldiri_turu"
    saldiri.to_frame("adet").to_csv(ortak.SONUC_DIZIN / "saldiri_turleri.csv")

    # 3) Protokol göstergeleri (CICIoT2023 ikili bayrak sütunları): toplam görülme
    protokoller = [
        p for p in ["TCP", "UDP", "ICMP", "ARP", "HTTP", "HTTPS", "DNS", "DHCP",
                    "SSH", "Telnet", "SMTP", "IRC", "LLC", "IPv"]
        if p in eg.columns
    ]
    protokol = eg[protokoller].sum().sort_values(ascending=False).astype(int)
    protokol.index.name = "protokol"
    protokol.to_frame("adet").to_csv(ortak.SONUC_DIZIN / "protokol_dagilim.csv")

    # 4) Seçilmiş öznitelikler için Normal vs Saldırı ortalama karşılaştırması
    secili = [
        "flow_duration", "Rate", "Srate", "Header_Length", "Tot size", "AVG",
        "Std", "syn_count", "rst_count", "IAT",
    ]
    karsilastirma = eg.groupby("ikili")[secili].mean().T
    karsilastirma.columns = [ortak.IKILI_AD[c] for c in karsilastirma.columns]
    karsilastirma = karsilastirma.round(3)
    karsilastirma.index.name = "oznitelik"
    karsilastirma.to_csv(ortak.SONUC_DIZIN / "oznitelik_karsilastirma.csv")

    # 5) Özet JSON
    en_buyuk = int(kat["egitim"].max())
    en_kucuk = int(kat["egitim"].drop("Normal").min())
    ozet = {
        "sinif_dengesizligi_orani": round(en_buyuk / max(en_kucuk, 1), 1),
        "en_nadir_kategori": kat["egitim"].drop("Normal").idxmin(),
        "en_yaygin_saldiri_turu": saldiri.index[0],
        "protokol_sayisi": len(protokoller),
        "egitim_benzersiz_saldiri_turu": int(
            eg.loc[eg["kategori"] != "Normal", "label"].nunique()
        ),
    }
    (ortak.SONUC_DIZIN / "kesif_ozeti.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Kategori dağılımı:\n", kat, "\n")
    print("Öznitelik karşılaştırması (Normal vs Saldırı ortalama):\n", karsilastirma, "\n")
    print("Keşif özeti:", json.dumps(ozet, ensure_ascii=False))


if __name__ == "__main__":
    main()
