# Canlı Web Sitesi — Dağıtım Kılavuzu

Bu uygulama iki parçadan oluşur:
- **Arka uç (`web/backend/`)** — FastAPI; eğitimli ML modeliyle tahmin + Gemini ile canlı
  karşılaştırma. **Cloud Run** üzerinde çalışır (Python gerektirir).
- **Ön yüz** — `web/backend/static/` içindeki HTML/CSS/JS; arka uç tarafından servis edilir.
- **Firebase Hosting** — isteğe bağlı; tüm istekleri Cloud Run servisine yönlendirir (güzel
  bir alan adı + CDN için).

> Firebase Hosting tek başına Python çalıştıramaz; bu yüzden canlı ML/LLM için Cloud Run gerekir.

---

## 0. Yerelde çalıştır (dağıtımdan önce)

```bash
cd web/backend
echo 'GEMINI_API_KEY=AIza...' > .env          # LLM için (opsiyonel)
../../.venv/bin/uvicorn main:app --reload --port 8000
# Tarayıcı: http://localhost:8000
```

---

## 1. Ön koşullar

- Google Cloud / Firebase projesi (**faturalandırma açık** — 100 TL krediniz yeterli).
- [gcloud CLI](https://cloud.google.com/sdk/docs/install) ve (opsiyonel) [firebase CLI](https://firebase.google.com/docs/cli).
- Giriş:
  ```bash
  gcloud auth login
  gcloud config set project AG_SALDIRI_TESPITI_PROJE_ID
  ```

> İpucu: Komutları bu Claude oturumunda `! gcloud auth login` şeklinde çalıştırırsanız çıktısı
> doğrudan sohbete gelir.

## 2. Arka ucu Cloud Run'a dağıt (tek komut)

```bash
gcloud run deploy ag-saldiri-tespiti \
  --source web/backend \
  --region europe-west1 \
  --allow-unauthenticated \
  --memory 512Mi \
  --set-env-vars GEMINI_API_KEY=AIza...      # Gemini anahtarınız
```

- `--source` ile Cloud Build, `Dockerfile`'ı kullanarak imajı sizin yerinize derler
  (yerel Docker gerekmez).
- Komut bittiğinde **herkese açık bir HTTPS URL** verir → site canlıdır. 🎉
- Anahtarı daha güvenli saklamak için Secret Manager kullanabilirsiniz:
  ```bash
  echo -n "AIza..." | gcloud secrets create gemini-key --data-file=-
  gcloud run deploy ag-saldiri-tespiti --source web/backend --region europe-west1 \
    --allow-unauthenticated --update-secrets GEMINI_API_KEY=gemini-key:latest
  ```

## 3. (Opsiyonel) Firebase Hosting'i öne koy

`firebase.json` ve `.firebaserc` hazır (servis adı `ag-saldiri-tespiti`, bölge
`europe-west1`). Proje kimliğinizi `.firebaserc` içinde güncelleyin, sonra:

```bash
firebase login
firebase deploy --only hosting
```

Artık `https://PROJE_ID.web.app` adresi tüm istekleri Cloud Run servisinize yönlendirir.

---

## Mimarisi

```
Tarayıcı ──▶ Firebase Hosting (CDN, opsiyonel) ──▶ Cloud Run (FastAPI)
                                                       ├─ /            → static/ (arayüz)
                                                       ├─ /api/predict → XGBoost modeli
                                                       └─ /api/llm-compare → Gemini (canlı)
```

## Maliyet

- Cloud Run: yalnızca istek geldiğinde çalışır; demo trafiğinde aylık birkaç kuruş.
- Gemini: akış başına ~0,005 TL (`gemini-2.5-flash`, thinking kapalı).
- 100 TL krediniz bu demo için fazlasıyla yeterlidir.

## Güncelleme

Model veya `ortak.py` değişirse `web/backend/` içindeki kopyaları tazeleyin:

```bash
cp kod/ortak.py web/backend/ortak.py
cp model/*.pkl web/backend/model/
cp sonuclar/model_metrics.csv web/backend/
# (LLM çalıştıysa) cp sonuclar/llm_karsilastirma.json web/backend/
```
Ardından 2. adımı tekrar çalıştırın.
