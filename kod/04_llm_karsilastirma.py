"""
04_llm_karsilastirma.py — FAZ 4: Sıfır-atış LLM tespiti, klasik ML ile karşılaştırma + ablasyon.

Eğitimli klasik bir model (RF/XGBoost) ile hiç eğitilmemiş bir büyük dil modelinin (Google
Gemini) sıfır-atış (zero-shot) DDoS tespitini AYNI test örneklemi üzerinde karşılaştırır ve
ek istatistiksel ve ablasyon analizlerini yürütür:

  1. ANA KARŞILAŞTIRMA (Tablo 2): SEED ile sabit, dengeli örneklem üzerinde ML vs sıfır-atış
     LLM — doğruluk, makro-F1, FPR, gecikme (ort±std), jeton/maliyet ve %95 BOOTSTRAP CI.
  2. PROMPT ABLASYONU (≥3 Türkçe varyasyon + 1 İngilizce): istem tasarımının/dilin başarımı
     nasıl etkilediği (prompt duyarlılığı) nicel gösterilir.
  3. AZ-ATIŞ (few-shot) vs SIFIR-ATIŞ: eğitim kümesinden seçilen birkaç etiketli örnekle
     few-shot istem, sıfır-atış ile karşılaştırılır.
  4. GECİKME KARARLILIĞI: küçük sabit bir küme birden çok oturumda ölçülerek oturumlar arası
     ortalama ± standart sapma raporlanır (tek ölçümün değişkenliği belgelenir).

Gereksinim: GEMINI_API_KEY (ortam değişkeni veya kod/.env). Anahtar yoksa düzgünce çıkar.

Çıktılar:
  sonuclar/llm_karsilastirma.json     (ana karşılaştırma + CI + gecikme std + maliyet)
  sonuclar/llm_tahminler.csv          (ana örneklem: gercek/klasik/llm/kategori)
  sonuclar/llm_prompt_ablasyon.csv    (prompt/dil varyasyonları)
  sonuclar/llm_fewshot.csv            (zero-shot vs few-shot)
  sonuclar/llm_gecikme_oturum.csv     (oturumlar arası gecikme)
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import ortak

# ── Ayarlar ─────────────────────────────────────────────────────────────────
ORNEK_SAYISI = 200           # ana karşılaştırma örneklemi (dengeli)
ABLASYON_SAYISI = 100        # prompt/few-shot ablasyon alt kümesi (dengeli)
GECIKME_SAYISI = 25          # gecikme oturumu başına akış
GECIKME_OTURUM = 3           # oturum sayısı
BOOTSTRAP = 2000             # bootstrap yeniden örnekleme sayısı
LLM_MODEL = "gemini-2.5-flash"
ESZAMANLI = 5
FIYAT = {"giris": 0.30 / 1_000_000, "cikis": 2.50 / 1_000_000}
USD_TL = 34.0

# ── İngilizce öznitelik betimi (prompt-dili ablasyonu için) ──────────────────
OZNITELIK_ACIKLAMA_EN = {
    "Protocol Type": "Protocol code (6=TCP, 17=UDP, 1=ICMP)",
    "flow_duration": "Flow duration",
    "Header_Length": "Total header length",
    "Rate": "Packet rate per second (total)",
    "Srate": "Source packet rate",
    "syn_flag_number": "SYN flag present (0/1)",
    "ack_flag_number": "ACK flag present (0/1)",
    "rst_count": "RST flag counter",
    "syn_count": "SYN flag counter",
    "IAT": "Inter-arrival time between packets",
    "Tot size": "Total packet size",
    "AVG": "Average packet size",
    "Std": "Packet-size standard deviation (often ~0 in DDoS)",
    "Min": "Minimum packet size",
    "Magnitue": "Flow magnitude measure",
}


def akis_metni_en(satir: pd.Series) -> str:
    p = []
    for ad, acik in OZNITELIK_ACIKLAMA_EN.items():
        if ad in satir.index:
            deger = satir[ad]
            if isinstance(deger, float):
                deger = round(deger, 4)
            p.append(f"- {acik} [{ad}]: {deger}")
    return "\n".join(p)


# ── İstem (prompt) varyasyonları ─────────────────────────────────────────────
SISTEM_TR_ZENGIN = (  # P2: alan ipuçlu (ana istem)
    "Sen bir ağ güvenliği analistisin. Sana bir ağ akışının istatistiksel öznitelikleri "
    "verilecek; bunun NORMAL trafik mi yoksa bir DDoS SALDIRISI mı olduğunu belirle. DDoS "
    "akışları genellikle çok kısa sürer, paket boyutları neredeyse aynıdır (standart sapma "
    "sıfıra yakın) ve tek tip bayrak (örneğin SYN) tekrar eder. NORMAL trafikte ise paket "
    "boyutları daha değişkendir (standart sapma yüksek), akış daha uzun sürebilir ve "
    "protokol/boyut çeşitliliği daha fazladır. Kararını verilen sayısal değerleri bu "
    "ipuçlarıyla karşılaştırarak ver. SADECE tek kelimeyle yanıt ver: 'Normal' veya 'Saldiri'."
)
SISTEM_TR_SADE = (  # P1: alan ipucu yok (çıplak istem)
    "Aşağıdaki ağ akışının NORMAL trafik mi yoksa bir DDoS SALDIRISI mı olduğunu belirle. "
    "SADECE tek kelimeyle yanıt ver: 'Normal' veya 'Saldiri'."
)
SISTEM_TR_KISA_IPUCU = (  # P3: kısa ipuçlu, farklı ifade
    "Bir ağ akışını DDoS saldırısı ya da normal trafik olarak sınıflandır. İpucu: saldırı "
    "akışları kısa sürelidir ve paket boyutu standart sapması düşüktür. Yanıtın yalnızca tek "
    "kelime olsun: 'Normal' ya da 'Saldiri'."
)
SISTEM_EN_ZENGIN = (  # P4: İngilizce (P2 karşılığı)
    "You are a network security analyst. You will be given the statistical features of a "
    "network flow; decide whether it is NORMAL traffic or a DDoS ATTACK. DDoS flows are "
    "usually very short, packet sizes are nearly identical (standard deviation near zero), and "
    "a single flag type (e.g. SYN) repeats. Normal traffic has more variable packet sizes "
    "(higher standard deviation), longer flows and more protocol/size diversity. Decide by "
    "comparing the given numbers with these cues. Answer with ONLY one word: 'Normal' or 'Attack'."
)

PROMPTLAR = {
    "P1_TR_sade": {"sistem": SISTEM_TR_SADE, "dil": "TR"},
    "P2_TR_zengin": {"sistem": SISTEM_TR_ZENGIN, "dil": "TR"},
    "P3_TR_kisa": {"sistem": SISTEM_TR_KISA_IPUCU, "dil": "TR"},
    "P4_EN_zengin": {"sistem": SISTEM_EN_ZENGIN, "dil": "EN"},
}
ANA_PROMPT = "P2_TR_zengin"  # ana karşılaştırmada kullanılan istem


def env_yukle() -> None:
    env = Path(__file__).resolve().parent / ".env"
    if not env.exists():
        return
    for satir in env.read_text(encoding="utf-8").splitlines():
        satir = satir.strip()
        if satir and not satir.startswith("#") and "=" in satir:
            k, _, v = satir.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def api_anahtari() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def yanit_coz(metin: str) -> int:
    m = (metin or "").strip().lower()
    if "sald" in m or "attack" in m or "anomali" in m:
        return 1
    if "normal" in m or "benign" in m or "temiz" in m:
        return 0
    return 1


def istem_kur(satir: pd.Series, dil: str, fewshot: str = "") -> str:
    metin = akis_metni_en(satir) if dil == "EN" else ortak.akis_metni(satir)
    if dil == "EN":
        soru = "\n\nIs this flow Normal or Attack? One word."
    else:
        soru = "\n\nBu bağlantı Normal mi yoksa Saldiri mı? Tek kelime."
    return f"{fewshot}{metin}{soru}"


def tek_sinifla(client, types, satir, sistem, dil, fewshot="") -> tuple[int, int, int, float]:
    istem = istem_kur(satir, dil, fewshot)
    t0 = time.perf_counter()
    for deneme in range(5):
        try:
            yanit = client.models.generate_content(
                model=LLM_MODEL, contents=istem,
                config=types.GenerateContentConfig(
                    system_instruction=sistem, max_output_tokens=16, temperature=0.0,
                    thinking_config=types.ThinkingConfig(thinking_budget=0)),
            )
            gec = time.perf_counter() - t0
            um = yanit.usage_metadata
            return (yanit_coz(yanit.text),
                    int(getattr(um, "prompt_token_count", 0) or 0),
                    int(getattr(um, "candidates_token_count", 0) or 0), gec)
        except Exception as e:
            if deneme == 4:
                print("  istek hatası:", type(e).__name__, str(e)[:100])
                return 1, 0, 0, time.perf_counter() - t0
            time.sleep(2 ** deneme)


def toplu_sinifla(client, types, ornek, sistem, dil, fewshot="", isci=ESZAMANLI):
    """Örneklemi paralel sınıflandırır → (tahminler, gecikmeler, giris_jeton, cikis_jeton)."""
    sonuc = [None] * len(ornek)

    def is_(i):
        return i, tek_sinifla(client, types, ornek.iloc[i], sistem, dil, fewshot)

    gec, gj, cj = [0.0] * len(ornek), 0, 0
    with ThreadPoolExecutor(max_workers=isci) as ex:
        for i, (tah, g, c, gg) in ex.map(is_, range(len(ornek))):
            sonuc[i], gec[i], gj, cj = tah, gg, gj + g, cj + c
    return np.array(sonuc), np.array(gec), gj, cj


def dengeli_ornek(te, n, rng):
    n_yari = n // 2
    nidx = te.index[te["ikili"] == 0].to_numpy()
    sidx = te.index[te["ikili"] == 1].to_numpy()
    sec = np.concatenate([rng.choice(nidx, n_yari, replace=False),
                          rng.choice(sidx, n - n_yari, replace=False)])
    rng.shuffle(sec)
    return te.loc[sec].reset_index(drop=True)


def metr(y_gercek, y):
    return {
        "dogruluk": round(accuracy_score(y_gercek, y), 4),
        "kesinlik_makro": round(precision_score(y_gercek, y, average="macro", zero_division=0), 4),
        "duyarlilik_makro": round(recall_score(y_gercek, y, average="macro", zero_division=0), 4),
        "f1_makro": round(f1_score(y_gercek, y, average="macro", zero_division=0), 4),
    }


def bootstrap_ci(y_gercek, y_tah, B, rng, alpha=0.05):
    n = len(y_gercek)
    dogru = (np.asarray(y_gercek) == np.asarray(y_tah)).astype(float)
    skor = [dogru[rng.integers(0, n, n)].mean() for _ in range(B)]
    lo, hi = np.percentile(skor, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(lo), 4), round(float(hi), 4)


def fewshot_blok(eg, rng) -> str:
    """Eğitim kümesinden 2 Normal + 2 Saldırı örnekle few-shot bloğu (sızıntısız)."""
    nidx = eg.index[eg["ikili"] == 0].to_numpy()
    sidx = eg.index[eg["ikili"] == 1].to_numpy()
    sec = [*rng.choice(nidx, 2, replace=False), *rng.choice(sidx, 2, replace=False)]
    bloklar = ["Aşağıda örnek sınıflandırmalar verilmiştir:"]
    for i in sec:
        satir = eg.loc[i]
        etik = "Saldiri" if satir["ikili"] == 1 else "Normal"
        bloklar.append(f"Örnek akış:\n{ortak.akis_metni(satir)}\nDoğru yanıt: {etik}\n")
    bloklar.append("Şimdi yeni akışı sınıflandır:\n")
    return "\n".join(bloklar)


def main() -> None:
    env_yukle()
    ortak.dizinleri_hazirla()
    if not api_anahtari():
        print("\n[ATLANDI] GEMINI_API_KEY bulunamadı. kod/.env içine GEMINI_API_KEY=... ekleyin.\n")
        return

    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_anahtari())

    eg, te = ortak.egitim_test_yukle()
    rng = np.random.default_rng(ortak.SEED)
    boru = joblib.load(ortak.MODEL_DIZIN / "ikili_rf.pkl")

    # ════════════════════════════════════════════════════════════════════════
    # 1) ANA KARŞILAŞTIRMA (Tablo 2)
    # ════════════════════════════════════════════════════════════════════════
    ornek = dengeli_ornek(te, ORNEK_SAYISI, rng)
    y_gercek = ornek["ikili"].to_numpy()

    # ML (aynı örneklem; gecikme CPU başına)
    t0 = time.perf_counter()
    y_klasik = boru.predict(ornek[ortak.OZNITELIKLER])
    ml_gecikme = (time.perf_counter() - t0) / len(ornek)

    print(f"ANA: LLM ({LLM_MODEL}) ile {len(ornek)} akış (istem={ANA_PROMPT})...")
    P = PROMPTLAR[ANA_PROMPT]
    y_llm, gecikmeler, gj, cj = toplu_sinifla(client, types, ornek, P["sistem"], P["dil"])

    klasik_m, llm_m = metr(y_gercek, y_klasik), metr(y_gercek, y_llm)
    tn = int(((y_gercek == 0) & (y_llm == 0)).sum()); fp = int(((y_gercek == 0) & (y_llm == 1)).sum())
    llm_fpr = fp / (fp + tn) if (fp + tn) else 0.0
    k_lo, k_hi = bootstrap_ci(y_gercek, y_klasik, BOOTSTRAP, rng)
    l_lo, l_hi = bootstrap_ci(y_gercek, y_llm, BOOTSTRAP, rng)
    maliyet_usd = gj * FIYAT["giris"] + cj * FIYAT["cikis"]

    sonuc = {
        "ornek_sayisi": int(len(ornek)),
        "llm_model": LLM_MODEL,
        "ana_prompt": ANA_PROMPT,
        "dogruluk": {"Klasik ML": klasik_m["dogruluk"], "LLM (zero-shot)": llm_m["dogruluk"]},
        "f1_makro": {"Klasik ML": klasik_m["f1_makro"], "LLM (zero-shot)": llm_m["f1_makro"]},
        "klasik_metrik": klasik_m,
        "llm_metrik": llm_m,
        "llm_fpr": round(llm_fpr, 5),
        "dogruluk_ci95": {"Klasik ML": [k_lo, k_hi], "LLM (zero-shot)": [l_lo, l_hi]},
        "gecikme_sn": {
            "Klasik ML": round(ml_gecikme, 6),
            "LLM (zero-shot)": round(float(np.mean(gecikmeler)), 3),
        },
        "gecikme_std_sn": {"LLM (zero-shot)": round(float(np.std(gecikmeler)), 3)},
        "hizlanma_kat": int(round(float(np.mean(gecikmeler)) / max(ml_gecikme, 1e-9))),
        "llm_giris_jeton": int(gj), "llm_cikis_jeton": int(cj),
        "llm_tahmini_maliyet_usd": round(maliyet_usd, 5),
        "llm_tahmini_maliyet_tl": round(maliyet_usd * USD_TL, 4),
    }
    (ortak.SONUC_DIZIN / "llm_karsilastirma.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"gercek": y_gercek, "klasik": y_klasik, "llm": y_llm,
                  "kategori": ornek["kategori"].to_numpy()}).to_csv(
        ortak.SONUC_DIZIN / "llm_tahminler.csv", index=False)
    print(f"  ML doğ={klasik_m['dogruluk']} | LLM doğ={llm_m['dogruluk']} "
          f"CI95={[l_lo, l_hi]} | gecikme={sonuc['gecikme_sn']['LLM (zero-shot)']}s "
          f"±{sonuc['gecikme_std_sn']['LLM (zero-shot)']}")

    # ════════════════════════════════════════════════════════════════════════
    # 2) PROMPT / DİL ABLASYONU
    # ════════════════════════════════════════════════════════════════════════
    print("\nPROMPT ABLASYONU...")
    ablasyon = dengeli_ornek(te, ABLASYON_SAYISI, rng)
    ya = ablasyon["ikili"].to_numpy()
    abl_satir = []
    for ad, P in PROMPTLAR.items():
        y, gec, _, _ = toplu_sinifla(client, types, ablasyon, P["sistem"], P["dil"])
        m = metr(ya, y)
        abl_satir.append({"prompt": ad, "dil": P["dil"], "dogruluk": m["dogruluk"],
                          "f1_makro": m["f1_makro"], "gecikme_ort_sn": round(float(np.mean(gec)), 3)})
        print(f"  {ad} ({P['dil']}): doğ={m['dogruluk']} F1={m['f1_makro']}")
    pd.DataFrame(abl_satir).to_csv(ortak.SONUC_DIZIN / "llm_prompt_ablasyon.csv", index=False)

    # ════════════════════════════════════════════════════════════════════════
    # 3) AZ-ATIŞ (few-shot) vs SIFIR-ATIŞ
    # ════════════════════════════════════════════════════════════════════════
    print("\nFEW-SHOT vs ZERO-SHOT...")
    fs = fewshot_blok(eg, rng)
    P = PROMPTLAR[ANA_PROMPT]
    y_zs, _, _, _ = toplu_sinifla(client, types, ablasyon, P["sistem"], P["dil"])
    y_fs, _, _, _ = toplu_sinifla(client, types, ablasyon, P["sistem"], P["dil"], fewshot=fs)
    fs_satir = [
        {"yaklasim": "Sıfır-atış (zero-shot)", **metr(ya, y_zs)},
        {"yaklasim": "Az-atış (few-shot, k=4)", **metr(ya, y_fs)},
    ]
    pd.DataFrame(fs_satir).to_csv(ortak.SONUC_DIZIN / "llm_fewshot.csv", index=False)
    for r in fs_satir:
        print(f"  {r['yaklasim']}: doğ={r['dogruluk']} F1={r['f1_makro']}")

    # ════════════════════════════════════════════════════════════════════════
    # 4) GECİKME KARARLILIĞI (oturumlar arası)
    # ════════════════════════════════════════════════════════════════════════
    print("\nGECİKME OTURUMLARI...")
    gkume = dengeli_ornek(te, GECIKME_SAYISI, rng)
    P = PROMPTLAR[ANA_PROMPT]
    oturum_satir = []
    for o in range(GECIKME_OTURUM):
        _, gec, _, _ = toplu_sinifla(client, types, gkume, P["sistem"], P["dil"], isci=3)
        oturum_satir.append({"oturum": o + 1, "ort_gecikme_sn": round(float(np.mean(gec)), 3),
                             "std_gecikme_sn": round(float(np.std(gec)), 3)})
        print(f"  oturum {o+1}: {oturum_satir[-1]['ort_gecikme_sn']}s "
              f"±{oturum_satir[-1]['std_gecikme_sn']}")
    df_g = pd.DataFrame(oturum_satir)
    df_g.to_csv(ortak.SONUC_DIZIN / "llm_gecikme_oturum.csv", index=False)
    oturum_ort = df_g["ort_gecikme_sn"].to_numpy()
    sonuc["gecikme_oturumlar_arasi"] = {
        "ort_sn": round(float(oturum_ort.mean()), 3),
        "std_sn": round(float(oturum_ort.std()), 3),
        "oturum_sayisi": GECIKME_OTURUM,
    }
    (ortak.SONUC_DIZIN / "llm_karsilastirma.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n==== ÖZET ====")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
