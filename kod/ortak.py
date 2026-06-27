"""
ortak.py — Ağ Saldırı Tespiti (CICIoT2023, DDoS odağı) için ortak yardımcılar.

Bu modül; CICIoT2023 veri kümesinin okunması, DDoS odaklı filtreleme/etiketleme,
öznitelik tanımları, ölçekleme (ön işleme boru hattı), ikili/çok-sınıflı etiketleme ve
bir ağ akışının LLM'e verilecek metinsel betimine dönüştürülmesi mantığının TEK kaynağıdır.

Hem eğitim/analiz boru hattı (kod/0X_*.py) hem Streamlit aracı (web/app.py) hem de LLM
karşılaştırma betiği (kod/04_*.py) bu modülü içe aktarır; böylece kod tekrarı önlenir ve
tanımlar ile araçtaki davranış birebir aynı kalır.

Veri: CICIoT2023 birleşik dosyası (`data/ciciot2023/IoT_Intrusion.csv`, 46 öznitelik + `label`).
Çalışma DDoS saldırı ailesine daraltılmıştır: yalnızca `DDoS-*` ve `BenignTraffic` satırları
kullanılır. Doğal bir gün-bölmesi olmadığından eğitim/test, SEED ile katmanlı (stratified)
ayrılır. Tüm rastgele işlemlerde tohum (seed) sabittir; fonksiyonlar deterministiktir.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────
# Sabitler ve yollar
# ─────────────────────────────────────────────────────────────────────────
SEED = 42

KOD_DIZIN = Path(__file__).resolve().parent
PROJE_DIZIN = KOD_DIZIN.parent
VERI_DIZIN = KOD_DIZIN / "data" / "ciciot2023"
MODEL_DIZIN = PROJE_DIZIN / "model"
SONUC_DIZIN = PROJE_DIZIN / "sonuclar"

# CICIoT2023 birleşik dosyası (subhajournal/iotintrusion); yoksa klasördeki ilk csv.
VERI_DOSYA = VERI_DIZIN / "IoT_Intrusion.csv"

# Tüm veri kümesi büyük (~1M satır). Tekrarlanabilir, katmanlı bir alt-örneklem ile
# çalışılır (oranlar korunur → doğal dengesizlik korunur). SEED ile sabittir.
ORNEK_BOYUT = 150_000

# Eğitim/test ayrımı oranı (test payı)
TEST_PAYI = 0.30

# Makale ve figürlerde kullanılan tutarlı renk paleti
RENK = {
    "normal": "#2c7fb8",   # mavi  — normal trafik
    "saldiri": "#d95f0e",  # turuncu — saldırı
    "vurgu": "#31a354",    # yeşil — vurgu
    "gri": "#636363",      # gri  — nötr
    "mor": "#756bb1",      # mor  — üçüncü model
}

# ─────────────────────────────────────────────────────────────────────────
# CICIoT2023 öznitelikleri (46 akış özniteliği; CSV başlığıyla birebir, boşluk/yazım dahil)
# ─────────────────────────────────────────────────────────────────────────
OZNITELIKLER = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate",
    "Drate", "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count",
    "fin_count", "urg_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP",
    "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IPv", "LLC", "Tot sum", "Min",
    "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius",
    "Covariance", "Variance", "Weight",
]

# CICIoT2023'te kategorik öznitelik yoktur (Protocol Type sayısal koddur). Tümü sayısaldır.
KATEGORIK: list[str] = []
SAYISAL = list(OZNITELIKLER)

# ─────────────────────────────────────────────────────────────────────────
# Etiketleme (DDoS odağı)
#   ikili    : DDoS=1, Normal(BenignTraffic)=0
#   kategori : DDoS alt-türü (label'dan "DDoS-" atılmış hâli) veya "Normal"
# ─────────────────────────────────────────────────────────────────────────
def _kategori(etiket: str) -> str:
    e = str(etiket).strip()
    if e.upper().startswith("BENIGN"):
        return "Normal"
    # "DDoS-SYN_Flood" -> "SYN_Flood";  "DDoS-RSTFINFlood" -> "RSTFINFlood"
    return e.split("-", 1)[1] if "-" in e else e


# Çok-sınıflı modelde sabit sınıf sırası (CICIoT2023 DDoS alt-türleri + Normal).
KATEGORI_SIRA = [
    "Normal", "ICMP_Flood", "UDP_Flood", "TCP_Flood", "PSHACK_Flood", "SYN_Flood",
    "RSTFINFlood", "SynonymousIP_Flood", "ICMP_Fragmentation", "ACK_Fragmentation",
    "UDP_Fragmentation", "HTTP_Flood", "SlowLoris",
]

# İkili sınıf adları (1 = DDoS saldırısı)
IKILI_AD = {0: "Normal", 1: "Saldırı"}

# Varsa atılacak kimlik sütunları (temiz birleşik sürümde genelde yoktur; güvenlik için).
KIMLIK = [
    "Flow ID", "Source IP", "Destination IP", "Source Port", "Destination Port",
    "Timestamp", "Unnamed: 0",
]

# ─────────────────────────────────────────────────────────────────────────
# Öznitelik açıklamaları (web paneli ve LLM betimlemesi için, Türkçe).
# Yalnızca DDoS için en ayırt edici ~15 akış özniteliği (jeton tasarrufu).
# ─────────────────────────────────────────────────────────────────────────
OZNITELIK_ACIKLAMA = {
    "Protocol Type": "Protokol kodu (6=TCP, 17=UDP, 1=ICMP)",
    "flow_duration": "Akış süresi",
    "Header_Length": "Toplam başlık uzunluğu",
    "Rate": "Saniyedeki paket hızı (toplam)",
    "Srate": "Kaynaktan paket hızı",
    "syn_flag_number": "SYN bayrağı var mı (0/1)",
    "ack_flag_number": "ACK bayrağı var mı (0/1)",
    "rst_count": "RST bayrağı sayacı",
    "syn_count": "SYN bayrağı sayacı",
    "IAT": "Paketler arası varış süresi",
    "Tot size": "Toplam paket boyu",
    "AVG": "Ortalama paket boyu",
    "Std": "Paket boyu standart sapması (DDoS'ta çoğu kez ~0)",
    "Min": "En küçük paket boyu",
    "Magnitue": "Akış büyüklüğü ölçütü",
}


# ─────────────────────────────────────────────────────────────────────────
# Veri okuma ve etiketleme
# ─────────────────────────────────────────────────────────────────────────
def _veri_dosyasi() -> Path:
    if VERI_DOSYA.exists():
        return VERI_DOSYA
    adaylar = sorted([*VERI_DIZIN.rglob("*.csv"), *VERI_DIZIN.rglob("*.parquet")])
    if not adaylar:
        raise FileNotFoundError(
            f"CICIoT2023 verisi bulunamadı: {VERI_DIZIN}. Önce 'python 00_veri_indir.py' çalıştırın."
        )
    return adaylar[0]


def veri_oku() -> pd.DataFrame:
    """CICIoT2023 birleşik dosyasını okur; DDoS odağıyla filtreler; ikili/kategori türetir."""
    yol = _veri_dosyasi()
    df = pd.read_parquet(yol) if yol.suffix == ".parquet" else pd.read_csv(yol, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in KIMLIK if c in df.columns], errors="ignore")

    etk = next((c for c in df.columns if c.lower() == "label"), None)
    if etk is None:
        raise ValueError("Etiket sütunu ('label') bulunamadı.")
    df = df.rename(columns={etk: "label"})
    df["label"] = df["label"].astype(str).str.strip()

    # DDoS odağı: yalnızca DDoS-* ve BenignTraffic satırları
    maske = df["label"].str.upper().str.startswith(("DDOS", "BENIGN"))
    df = df[maske].copy()

    # Sonsuz/eksik değer temizliği (yalnız öznitelik sütunlarında)
    var_oznitelik = [c for c in OZNITELIKLER if c in df.columns]
    df[var_oznitelik] = df[var_oznitelik].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=var_oznitelik)

    df["kategori"] = df["label"].map(_kategori)
    df["ikili"] = (df["kategori"] != "Normal").astype(int)
    # Yalnız bilinen kategori sırasındaki sınıfları tut (beklenmeyen nadir alt-tür olursa)
    df = df[df["kategori"].isin(KATEGORI_SIRA)].reset_index(drop=True)
    return df


def egitim_test_yukle() -> tuple[pd.DataFrame, pd.DataFrame]:
    """CICIoT2023'ü okur, katmanlı alt-örneklem alır ve katmanlı eğitim/test böler.

    Doğal gün-bölmesi olmadığından SEED ile katmanlı (stratified) ayrım yapılır; oranlar
    korunur (doğal sınıf dengesizliği korunur). Deterministiktir: her çağrıda aynı bölme.
    """
    from sklearn.model_selection import train_test_split

    df = veri_oku()
    if len(df) > ORNEK_BOYUT:
        df, _ = train_test_split(
            df, train_size=ORNEK_BOYUT, stratify=df["kategori"], random_state=SEED
        )
        df = df.reset_index(drop=True)

    eg, te = train_test_split(
        df, test_size=TEST_PAYI, stratify=df["kategori"], random_state=SEED
    )
    return eg.reset_index(drop=True), te.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────
# Ön işleme boru hattı (ColumnTransformer)
# ─────────────────────────────────────────────────────────────────────────
def on_isleyici_olustur(olcekle: bool = True):
    """Sayısal özniteliklere (isteğe bağlı) standart ölçekleme uygulayan ColumnTransformer.

    olcekle=True  -> doğrusal modeller (LogisticRegression) için.
    olcekle=False -> ağaç tabanlı modeller (RF/XGBoost) ölçeklemeye duyarsızdır.
    CICIoT2023'te kategorik öznitelik yoktur; yalnız sayısal dönüşüm uygulanır.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler

    sayisal_donusum = StandardScaler() if olcekle else "passthrough"
    return ColumnTransformer(
        transformers=[("say", sayisal_donusum, SAYISAL)],
        remainder="drop",
    )


# ─────────────────────────────────────────────────────────────────────────
# LLM için: bir ağ akışını insan-okur metne çevir
# ─────────────────────────────────────────────────────────────────────────
def akis_metni(satir: pd.Series) -> str:
    """Tek bir ağ akışı kaydını, LLM'in sınıflandırması için Türkçe/teknik özet metne
    dönüştürür. Yalnızca en ayırt edici öznitelikler kullanılır (token tasarrufu)."""
    p = []
    for ad, acik in OZNITELIK_ACIKLAMA.items():
        if ad in satir.index:
            deger = satir[ad]
            if isinstance(deger, float):
                deger = round(deger, 4)
            p.append(f"- {acik} [{ad}]: {deger}")
    return "\n".join(p)


def llm_istem(satir: pd.Series) -> str:
    """LLM'e gönderilecek tam sınıflandırma istemini (prompt) üretir."""
    return (
        "Aşağıda bir ağ akışının istatistiksel öznitelikleri verilmiştir. "
        "Bu akışın NORMAL trafik mi yoksa bir DDoS SALDIRISI mı olduğunu belirle.\n\n"
        f"{akis_metni(satir)}\n\n"
        "Yalnızca tek kelimeyle yanıt ver: 'Normal' veya 'Saldiri'."
    )


# ─────────────────────────────────────────────────────────────────────────
# Yardımcı: çıktı dizinlerini hazırla
# ─────────────────────────────────────────────────────────────────────────
def dizinleri_hazirla() -> None:
    for d in (MODEL_DIZIN, SONUC_DIZIN):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Hızlı kendini-test: veriyi oku ve özet yazdır.
    eg, te = egitim_test_yukle()
    print("Eğitim:", eg.shape, "| Test:", te.shape)
    print("Öznitelik sayısı:", len(OZNITELIKLER), "| Kategorik:", KATEGORIK)
    print("\nEğitim ikili dağılım:\n", eg["ikili"].value_counts())
    print("\nEğitim kategori dağılımı:\n", eg["kategori"].value_counts())
