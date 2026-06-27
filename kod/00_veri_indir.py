"""
00_veri_indir.py — CICIoT2023 veri kümesini Kaggle üzerinden indirir ve şema özetini yazar.

Kullanım (Kaggle token'ı yapılandırıldıktan SONRA):
    .venv/bin/python kod/00_veri_indir.py
    .venv/bin/python kod/00_veri_indir.py --slug akashdogra/cic-iot-2023   # alternatif kaynak

Kaggle token'ı iki yoldan biriyle verilir:
  1) ~/.kaggle/kaggle.json  (Kaggle hesabı → Settings → "Create New Token")
  2) Ortam değişkenleri: KAGGLE_USERNAME ve KAGGLE_KEY

Bu betik yalnızca veri kümesini indirir, açar ve sütun adları + etiket
dağılımını ekrana basar. Ön işleme/etiketleme mantığı kod/ortak.py içindedir.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

KOD_DIZIN = Path(__file__).resolve().parent
HEDEF = KOD_DIZIN / "data" / "ciciot2023"

# Önerilen birincil kaynak: temizlenmiş/parquet sürüm (yinelenenler ayıklanmış, dtype düzeltilmiş).
# Erişilemezse alternatifler --slug ile denenir.
VARSAYILAN_SLUG = "dhoogla/ciciot2023"
ALTERNATIF_SLUGLAR = [
    "akashdogra/cic-iot-2023",            # tam CSV mirror (169 dosya)
    "madhavmalhotra/unb-cic-iot-dataset",  # UNB CSV mirror
]


def kaggle_hazir_mi() -> bool:
    has_json = (Path.home() / ".kaggle" / "kaggle.json").exists()
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    return has_json or has_env


def kaggle_cli_var_mi() -> bool:
    try:
        subprocess.run(["kaggle", "--version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def indir(slug: str) -> None:
    HEDEF.mkdir(parents=True, exist_ok=True)
    print(f"[indir] Kaggle dataset: {slug}  →  {HEDEF}")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", str(HEDEF), "--unzip"],
        check=True,
    )


def sema_ozeti() -> None:
    """İndirilen dosyaların şemasını (sütunlar + etiket dağılımı) örnekleyerek yazar."""
    import pandas as pd

    dosyalar = sorted([*HEDEF.rglob("*.csv"), *HEDEF.rglob("*.parquet")])
    if not dosyalar:
        print(f"[uyarı] {HEDEF} altında CSV/parquet bulunamadı.")
        return
    print(f"\n[şema] {len(dosyalar)} veri dosyası bulundu. İlk dosya: {dosyalar[0].name}")
    ilk = dosyalar[0]
    df = pd.read_parquet(ilk) if ilk.suffix == ".parquet" else pd.read_csv(ilk, low_memory=False, nrows=200_000)
    df.columns = df.columns.str.strip()
    print(f"[şema] Sütun sayısı: {len(df.columns)}")
    print("[şema] Sütunlar:", list(df.columns))
    etiket_sutun = next((c for c in df.columns if c.lower() == "label"), df.columns[-1])
    print(f"\n[şema] Etiket sütunu: '{etiket_sutun}' — değer dağılımı (ilk dosya, örnek):")
    print(df[etiket_sutun].astype(str).str.strip().value_counts().to_string())
    print(
        "\nSonraki adım: bu sütun/etiket adlarını kod/ortak.py (CICIoT2023) ile eşleştir, "
        "DDoS odaklı ikili/çok-sınıflı türetmeyi doğrula, sonra 01→02→03→06→04→05 çalıştır."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="CICIoT2023 indir + şema özeti")
    ap.add_argument("--slug", default=VARSAYILAN_SLUG, help="Kaggle dataset slug")
    ap.add_argument("--ozet-atla", action="store_true", help="İndirmeden yalnız şema özeti")
    args = ap.parse_args()

    if not args.ozet_atla:
        if not kaggle_cli_var_mi():
            print("[hata] 'kaggle' CLI yok. Kur: .venv/bin/python -m pip install kaggle", file=sys.stderr)
            return 2
        if not kaggle_hazir_mi():
            print(
                "[hata] Kaggle token'ı yapılandırılmamış.\n"
                "  ~/.kaggle/kaggle.json koy VEYA KAGGLE_USERNAME/KAGGLE_KEY ortam değişkenlerini ver.",
                file=sys.stderr,
            )
            return 2
        try:
            indir(args.slug)
        except subprocess.CalledProcessError as e:
            print(f"[hata] '{args.slug}' indirilemedi ({e}). Alternatifler: {ALTERNATIF_SLUGLAR}", file=sys.stderr)
            return 1

    sema_ozeti()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
