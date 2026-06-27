// DDoS Saldırı Tespiti — ön yüz mantığı (CICIoT2023; form /api/meta'dan veriye-bağlı kurulur)
let META = null;
let ALANLAR = [];
let aktifSatir = {};

const $ = (id) => document.getElementById(id);

async function api(yol, govde) {
  const opt = govde
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(govde) }
    : {};
  const r = await fetch(yol, opt);
  if (!r.ok) throw new Error("API " + r.status);
  return r.json();
}

// Görünür akış öznitelikleri (ortak.OZNITELIK_ACIKLAMA) için sayısal giriş alanları kur
function formKur() {
  const grid = $("alanlar");
  grid.innerHTML = "";
  ALANLAR = Object.keys(META.oznitelik_aciklama);
  ALANLAR.forEach((ad) => {
    const label = document.createElement("label");
    const baslik = document.createElement("span");
    baslik.innerHTML = `${META.oznitelik_aciklama[ad]} <span class="alt">[${ad}]</span>`;
    const inp = document.createElement("input");
    inp.type = "number"; inp.step = "any"; inp.dataset.ad = ad;
    label.appendChild(baslik);
    label.appendChild(inp);
    grid.appendChild(label);
  });
}

// Tam akış satırını (46 öznitelik) sakla; görünür alanlara değerlerini yaz
function satirYukle(satir) {
  aktifSatir = { ...satir };
  document.querySelectorAll('#alanlar input[data-ad]').forEach((inp) => {
    const v = satir[inp.dataset.ad];
    inp.value = (v === undefined || v === null) ? 0 : v;
  });
}

// Tahmin için tam vektör: aktif satır + kullanıcının görünür alanlarda yaptığı düzenlemeler
function girdiTopla() {
  const g = { ...aktifSatir };
  document.querySelectorAll('#alanlar input[data-ad]').forEach((inp) => {
    if (inp.value !== "") g[inp.dataset.ad] = parseFloat(inp.value);
  });
  return g;
}

function rozetAyarla(el, ikili, ad) {
  el.textContent = (ikili === 1 ? "🚨 " : "✅ ") + ad;
  el.className = "rozet " + (ikili === 1 ? "saldiri" : "normal");
}

async function tahminEt(llmDe) {
  const sonucKart = $("sonucKart");
  sonucKart.hidden = false;
  $("btnML").disabled = true; $("btnLLM").disabled = true;
  $("llmKutu").style.display = llmDe ? "block" : "none";
  try {
    const govde = { ozellikler: girdiTopla() };
    if (!llmDe) {
      const d = await api("/api/predict", govde);
      rozetAyarla($("mlRozet"), d.ikili, d.ikili_ad);
      $("mlBar").style.width = (d.saldiri_olasilik * 100).toFixed(1) + "%";
      $("mlDetay").textContent =
        `Saldırı olasılığı %${(d.saldiri_olasilik * 100).toFixed(1)} · Kategori: ${d.kategori} · ${d.gecikme_ms} ms`;
      $("uyusma").textContent = "";
    } else {
      $("llmRozet").textContent = "⏳ Gemini düşünüyor…";
      $("llmRozet").className = "rozet";
      const d = await api("/api/llm-compare", govde);
      rozetAyarla($("mlRozet"), d.ml.ikili, d.ml.ad);
      $("mlBar").style.width = (d.ml.olasilik * 100).toFixed(1) + "%";
      $("mlDetay").textContent = `Saldırı olasılığı %${(d.ml.olasilik * 100).toFixed(1)}`;
      if (d.llm) {
        rozetAyarla($("llmRozet"), d.llm.ikili, d.llm.ad);
        $("llmDetay").textContent = `Ham yanıt: "${d.llm.ham_yanit}" · ${d.llm.gecikme_ms} ms`;
        const u = $("uyusma");
        u.textContent = d.uyusma ? "✓ İki model AYNI sonuçta uyuştu" : "✗ Modeller FARKLI sonuç verdi";
        u.className = "uyusma " + (d.uyusma ? "evet" : "hayir");
      } else {
        $("llmRozet").textContent = "⚠️ LLM yok";
        $("llmRozet").className = "rozet";
        $("llmDetay").textContent = d.uyari || "LLM kullanılamıyor.";
        $("uyusma").textContent = "";
      }
    }
  } catch (e) {
    alert("Hata: " + e.message);
  } finally {
    $("btnML").disabled = false; $("btnLLM").disabled = false;
  }
}

async function metrikYukle() {
  try {
    const d = await api("/api/metrics");
    if (!d.modeller) { $("metrik").textContent = d.uyari || "Metrik yok."; return; }
    const ik = d.modeller.filter((m) => m.gorev === "ikili");
    let enIyi = Math.max(...ik.map((m) => m.f1_makro));
    let h = "<table><tr><th>Model</th><th>Görev</th><th>Doğruluk</th><th>F1-makro</th>" +
      "<th>MCC</th><th>FPR</th><th>ROC-AUC</th></tr>";
    d.modeller.forEach((m) => {
      const iyi = m.gorev === "ikili" && m.f1_makro === enIyi;
      h += `<tr class="${iyi ? "iyi" : ""}"><td>${m.model}</td><td>${m.gorev}</td>` +
        `<td>${(m.dogruluk * 100).toFixed(1)}%</td><td>${m.f1_makro.toFixed(3)}</td>` +
        `<td>${m.mcc != null ? m.mcc.toFixed(3) : "—"}</td>` +
        `<td>${m.fpr != null ? "%" + (m.fpr * 100).toFixed(2) : "—"}</td>` +
        `<td>${m.roc_auc ? m.roc_auc.toFixed(3) : "—"}</td></tr>`;
    });
    h += "</table>";
    if (d.llm) {
      const ci = d.llm.dogruluk_ci95 ? d.llm.dogruluk_ci95["LLM (zero-shot)"] : null;
      const ciMetin = ci ? ` (%95 GA: %${(ci[0] * 100).toFixed(0)}–%${(ci[1] * 100).toFixed(0)})` : "";
      h += `<p class="alt" style="margin-top:.8rem">Sıfır-atış LLM karşılaştırması (${d.llm.ornek_sayisi} akış): ` +
        `Klasik %${(d.llm.dogruluk["Klasik ML"] * 100).toFixed(1)} · ` +
        `LLM %${(d.llm.dogruluk["LLM (zero-shot)"] * 100).toFixed(1)}${ciMetin} · ` +
        `LLM ~${d.llm.hizlanma_kat ? d.llm.hizlanma_kat.toLocaleString("tr-TR") + "× daha yavaş" : "yavaş"}, ` +
        `≈${d.llm.llm_tahmini_maliyet_tl ? d.llm.llm_tahmini_maliyet_tl.toFixed(2) : "?"} TL/200 akış</p>`;
    }
    $("metrik").innerHTML = h;
  } catch (e) { $("metrik").textContent = "Metrik yüklenemedi."; }
}

async function basla() {
  META = await api("/api/meta");
  formKur();
  const sel = $("ornek");
  Object.keys(META.ornekler).forEach((ad) => {
    const o = document.createElement("option"); o.value = ad; o.textContent = ad; sel.appendChild(o);
  });
  sel.onchange = () => satirYukle({ ...META.taban, ...META.ornekler[sel.value] });
  satirYukle({ ...META.taban, ...META.ornekler[sel.value] });
  $("btnML").onclick = () => tahminEt(false);
  $("btnLLM").onclick = () => tahminEt(true);
  metrikYukle();
}

basla();
