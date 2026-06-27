"""
01_veri_hazirlik.py — FAZ 1: Veri hazırlık ve bütünlük kontrolü.

Yapılanlar:
  1. CICIoT2023 (DDoS odağı) katmanlı eğitim/test bölünmeleri okunur.
  2. Veri bütünlüğü kontrol edilir (eksik değer, sütun sayısı, sabit sütunlar).
  3. İkili (Normal/DDoS) ve çok-sınıflı (Normal + DDoS alt-türleri) etiketler kurulur.
  4. Özet istatistikler JSON olarak yazılır.

Çıktılar:
  sonuclar/veri_ozeti.json
"""

from __future__ import annotations

import json

import ortak


def main() -> None:
    ortak.dizinleri_hazirla()
    eg, te = ortak.egitim_test_yukle()

    # Bütünlük: eksik değer ve sabit (varyanssız) sütunlar
    eksik = int(eg[ortak.OZNITELIKLER].isna().sum().sum())
    sabit_sutunlar = [s for s in ortak.SAYISAL if eg[s].nunique() <= 1]

    ozet = {
        "egitim_satir": int(len(eg)),
        "test_satir": int(len(te)),
        "oznitelik_sayisi": len(ortak.OZNITELIKLER),
        "kategorik_oznitelik": ortak.KATEGORIK,
        "sayisal_oznitelik_sayisi": len(ortak.SAYISAL),
        "eksik_deger": eksik,
        "sabit_sutunlar": sabit_sutunlar,
        "egitim_ikili_dagilim": {
            ortak.IKILI_AD[k]: int(v)
            for k, v in eg["ikili"].value_counts().items()
        },
        "test_ikili_dagilim": {
            ortak.IKILI_AD[k]: int(v)
            for k, v in te["ikili"].value_counts().items()
        },
        "egitim_kategori_dagilim": {
            k: int(v) for k, v in eg["kategori"].value_counts().items()
        },
        "test_kategori_dagilim": {
            k: int(v) for k, v in te["kategori"].value_counts().items()
        },
        # Protokol göstergeleri (CICIoT2023 ikili bayraklar): eğitimde ortalama paylar
        "protokol_paylari": {
            p: round(float(eg[p].mean()), 4)
            for p in ["TCP", "UDP", "ICMP", "ARP", "HTTP", "HTTPS", "DNS"]
            if p in eg.columns
        },
        # İkili dengesizlik: DDoS / Normal oranı (eğitim)
        "ikili_dengesizlik_orani": round(
            float((eg["ikili"] == 1).sum()) / float(max((eg["ikili"] == 0).sum(), 1)), 1
        ),
        "ornek_boyut": int(ortak.ORNEK_BOYUT),
        "test_payi": ortak.TEST_PAYI,
        "seed": ortak.SEED,
    }

    cikti = ortak.SONUC_DIZIN / "veri_ozeti.json"
    cikti.write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Veri özeti yazıldı:", cikti)
    print(json.dumps(ozet, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
