import { renderGpuFeasibilityChart, renderLadderChart, renderVramStream } from "/static/charts.js";
import {
  GLOSSARY,
  MATH_MODELS,
  STARTER_SCENARIOS,
  WORKFLOW_STEPS,
  dickmanRhoApprox,
  estimateVramModel,
  explainRungPlain,
} from "/static/guide.js?v=3";

const state = {
  rungs: [],
  params: [],
  polys: [],
  jobs: [],
  selectedBasamak: "c230",
  selectedPolyPath: null,
  activeView: "ladder",
  sortKey: "basamak",
  sortAsc: true,
  telemetryPaused: false,
  gpuSamples: [],
  activeJobId: null,
  activeInspect: null,
  journal: null,
};

const SVG_PASS = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M2.5 6.2L5 8.7L9.5 3.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const SVG_FAIL = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M3 3l6 6M9 3L3 9" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>';
const SVG_RUN = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><circle cx="6" cy="6" r="4" stroke="currentColor" stroke-width="1.6"/></svg>';

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtCompact(n) {
  if (!n) return "—";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}G`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`;
  return String(n);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

/* ---------------- Theme Management ---------------- */
function initTheme() {
  const btn = $("theme-toggle-btn");
  const saved = localStorage.getItem("gnfs_lab_theme") || "system";
  applyTheme(saved);
  btn.addEventListener("click", () => {
    const order = ["system", "dark", "light"];
    const cur = localStorage.getItem("gnfs_lab_theme") || "system";
    const next = order[(order.indexOf(cur) + 1) % order.length];
    localStorage.setItem("gnfs_lab_theme", next);
    applyTheme(next);
    rerenderCharts();
  });
}

function applyTheme(mode) {
  const root = document.documentElement;
  if (mode === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", mode);
  const labels = { system: "Tema: Sistem", dark: "Tema: Koyu", light: "Tema: Açık" };
  $("theme-toggle-btn").textContent = labels[mode] || "Tema";
}

/* ---------------- Navigation Views ---------------- */
function initNavigation() {
  const btns = [...document.querySelectorAll(".nav-btn[data-view]")];
  const views = {
    ladder: $("view-ladder"),
    poly: $("view-poly"),
    sampling: $("view-sampling"),
    params: $("view-params"),
    math: $("view-math"),
    journal: $("view-journal"),
  };
  btns.forEach((b) => {
    b.addEventListener("click", () => {
      const target = b.dataset.view;
      state.activeView = target;
      btns.forEach((x) => {
        if (x === b) x.setAttribute("aria-current", "page");
        else x.removeAttribute("aria-current");
      });
      b.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" });
      Object.entries(views).forEach(([k, sec]) => {
        sec.hidden = k !== target;
      });
      window.scrollTo({ top: 0, behavior: "instant" });
      rerenderCharts();
    });
  });
}

/* ---------------- Accessible Rail Sub-tabs ---------------- */
function initInspectorTabs() {
  const tabs = [...document.querySelectorAll('.rail .tablist [role="tab"]')];
  const panels = {
    "tab-summary": $("panel-summary"),
    "tab-glas": $("panel-glas"),
    "tab-logs": $("panel-logs"),
  };
  function selectTab(tab) {
    tabs.forEach((t) => {
      const active = t === tab;
      t.setAttribute("aria-selected", active ? "true" : "false");
      const pnl = panels[t.id];
      if (pnl) {
        pnl.hidden = !active;
        if (active) pnl.setAttribute("tabindex", "0");
        else pnl.removeAttribute("tabindex");
      }
    });
  }
  tabs.forEach((t, idx) => {
    t.addEventListener("click", () => selectTab(t));
    t.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        const nextIdx = (idx + (ev.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
        tabs[nextIdx].focus();
        selectTab(tabs[nextIdx]);
      }
    });
  });
}

/* ---------------- Modal Dialog (+ closedby light-dismiss fallback) ---------------- */
function attachDialogDismiss(dlg) {
  dlg.addEventListener("close", () => {
    dlg.returnValue = "";
  });
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let downOut = false;
    dlg.addEventListener("pointerdown", (e) => { downOut = outside(e); });
    dlg.addEventListener("pointerup", (e) => { if (downOut && outside(e)) dlg.close(); });
  }
}

function initDialog() {
  attachDialogDismiss($("detail-dialog"));
  attachDialogDismiss($("guide-dialog"));
}

/* ---------------- Built-in Handbook & Glossary ---------------- */
function switchGuideTab(tabId) {
  const tabs = [...document.querySelectorAll('#guide-dialog [role="tab"]')];
  const panels = {
    "gtab-workflow": $("gpanel-workflow"),
    "gtab-glossary": $("gpanel-glossary"),
    "gtab-starter": $("gpanel-starter"),
  };
  tabs.forEach((t) => {
    const active = t.id === tabId;
    t.setAttribute("aria-selected", active ? "true" : "false");
    const pnl = panels[t.id];
    if (pnl) {
      pnl.hidden = !active;
      if (active) pnl.setAttribute("tabindex", "0");
      else pnl.removeAttribute("tabindex");
    }
  });
}

function renderGlossary(filter = "") {
  const q = filter.trim().toLocaleLowerCase("tr-TR");
  const matches = GLOSSARY.filter((g) => !q || g.term.toLocaleLowerCase("tr-TR").includes(q) || g.short.toLocaleLowerCase("tr-TR").includes(q) || g.analogy.toLocaleLowerCase("tr-TR").includes(q));
  if (!matches.length) {
    $("glossary-list").innerHTML = `<span style="color:var(--ink-secondary);font-size:13px;">Eşleşen terim bulunamadı.</span>`;
    return;
  }
  $("glossary-list").innerHTML = matches.map((g) => `
    <article class="guide-card">
      <div class="guide-card-head">
        <h3>${escapeHtml(g.term)}</h3>
        <span class="badge badge-info">${escapeHtml(g.direction)}</span>
      </div>
      <p><strong>Ne demek?</strong> ${escapeHtml(g.short)}</p>
      <p style="color:var(--ink-secondary)"><strong>Sezgi:</strong> ${escapeHtml(g.analogy)}</p>
      <p class="mono" style="font-size:12px;color:var(--accent-gpu)">Örnek: ${escapeHtml(g.example)}</p>
    </article>`).join("");
}

function openGlossaryTerm(termQuery = "") {
  $("guide-dialog").showModal();
  switchGuideTab("gtab-glossary");
  $("glossary-search").value = termQuery;
  renderGlossary(termQuery);
  $("glossary-search").focus();
}

function navigateToView(viewKey) {
  const btn = document.querySelector(`.nav-btn[data-view="${viewKey}"]`);
  if (btn) btn.click();
}

function initGuide() {
  $("gpanel-workflow").innerHTML = `
    <div class="guide-list">
      ${WORKFLOW_STEPS.map((s) => `
        <article class="guide-card">
          <div class="guide-card-head">
            <h2>${escapeHtml(s.step)}. ${escapeHtml(s.title)}</h2>
            <button type="button" class="btn btn-sm" data-guide-goto="${escapeHtml(s.view)}">Ekrana Git</button>
          </div>
          <p>${escapeHtml(s.what)}</p>
          <p><strong>Neye bakacaksınız?</strong> ${escapeHtml(s.lookAt)}</p>
          <p><strong>Ne yapmalısınız?</strong> ${escapeHtml(s.action)}</p>
          <p style="color:var(--ink-secondary)"><strong>Ne görmelisiniz?</strong> ${escapeHtml(s.expect)}</p>
          <p style="color:var(--status-warn);font-size:12px;"><strong>Dikkat:</strong> ${escapeHtml(s.watchOut)}</p>
        </article>`).join("")}
    </div>`;

  $("gpanel-starter").innerHTML = `
    <div class="guide-list">
      ${STARTER_SCENARIOS.map((sc) => `
        <article class="guide-card">
          <div class="guide-card-head">
            <h3>${escapeHtml(sc.title)}</h3>
            <span class="badge badge-pass">${escapeHtml(sc.duration)}</span>
          </div>
          <p>${escapeHtml(sc.desc)}</p>
          <div style="margin-top:8px;">
            <button type="button" class="btn btn-sm btn-primary" data-scenario="${escapeHtml(sc.id)}">${escapeHtml(sc.buttonText)}</button>
          </div>
        </article>`).join("")}
    </div>`;

  renderGlossary("");

  const gTabs = [...document.querySelectorAll('#guide-dialog [role="tab"]')];
  gTabs.forEach((t, idx) => {
    t.addEventListener("click", () => switchGuideTab(t.id));
    t.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        const next = gTabs[(idx + (ev.key === "ArrowRight" ? 1 : -1) + gTabs.length) % gTabs.length];
        next.focus();
        switchGuideTab(next.id);
      }
    });
  });

  $("open-guide-btn").addEventListener("click", () => {
    $("guide-dialog").showModal();
    switchGuideTab("gtab-workflow");
  });

  $("glossary-search").addEventListener("input", (ev) => renderGlossary(ev.target.value));

  $("gpanel-workflow").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-guide-goto]");
    if (!btn) return;
    $("guide-dialog").close();
    navigateToView(btn.dataset.guideGoto);
  });

  $("gpanel-starter").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-scenario]");
    if (!btn) return;
    const sc = STARTER_SCENARIOS.find((x) => x.id === btn.dataset.scenario);
    if (!sc) return;
    $("guide-dialog").close();
    navigateToView(sc.view);
    if (sc.basamak) selectRung(sc.basamak);
    if (sc.polyName) {
      const match = state.polys.find((p) => p.name === sc.polyName);
      if (match) {
        if (sc.view === "poly") {
          inspectPoly(match.path);
          $("me-poly-select").value = match.path;
        } else if (sc.view === "sampling") {
          $("qs-poly").value = match.path;
        }
      }
    }
    if (sc.preset) {
      $("qs-preset").value = sc.preset;
      syncQsPresetLambdas();
    }
    if (sc.nq) $("qs-nq").value = sc.nq;
  });

  document.addEventListener("click", (ev) => {
    const tBtn = ev.target.closest("[data-glossary]");
    if (tBtn) openGlossaryTerm(tBtn.dataset.glossary);
  });

  $("guide-open-math-btn").addEventListener("click", () => {
    $("guide-dialog").close();
    navigateToView("math");
  });
}

/* ---------------- View 5: Matematik & Modeller ---------------- */
function updateRhoLab() {
  const dx = Number($("math-digits-x").value);
  const db = Number($("math-digits-b").value);
  $("math-digits-x-val").textContent = String(dx);
  $("math-digits-b-val").textContent = String(db);
  $("math-b-approx").textContent = `10^${db}`;

  const u = dx / db;
  const rho = dickmanRhoApprox(u);
  const inv = rho > 1e-12 ? Math.round(1 / rho) : null;
  const pct = (rho * 100);
  const pctText = pct >= 0.01 ? `%${pct.toFixed(2)}` : `%${pct.toExponential(2)}`;

  $("math-rho-result").innerHTML = `
    <div class="lab-stat"><div class="lab-stat-k">Logaritma Oranı (u = X / B basamak)</div><div class="lab-stat-v mono">${u.toFixed(2)}</div></div>
    <div class="lab-stat"><div class="lab-stat-k">Dickman ρ(u) Olasılığı</div><div class="lab-stat-v mono" style="color:var(--accent-gpu)">${pctText}</div></div>
    <div class="lab-stat"><div class="lab-stat-k">Ortalama Kaç Adayda 1 Pürüzsüz?</div><div class="lab-stat-v mono">${inv ? `~${inv.toLocaleString("tr-TR")}` : "Çok nadir"}</div></div>`;

  $("math-rho-takeaway").textContent = u <= 3.5
    ? "u küçük olduğu için (≤ 3.5) aday sayılar çok yüksek oranda küçük asallara bölünüyor — eleme çok hızlı sonuç verir."
    : (u <= 6.5
      ? "Orta zorluk: her basamak azalışı verimi katlar. İyi bir polinom ve Ropt ile u'yu 0.5 düşürmek bile hızı birkaç kat artırır."
      : "u çok büyük (> 6.5): rastgele sayıların neredeyse hiçbiri pürüzsüz değil. Bu yüzden iyi polinom + yüksek lim sınırı şarttır.");
}

function updateVramLab() {
  const m0 = Number($("math-lim0").value);
  const m1 = Number($("math-lim1").value);
  $("math-lim0-val").textContent = m0 >= 1000 ? `${(m0 / 1000).toFixed(2)}G` : `${m0}M`;
  $("math-lim1-val").textContent = m1 >= 1000 ? `${(m1 / 1000).toFixed(2)}G` : `${m1}M`;

  const est = estimateVramModel(m0 * 1e6, m1 * 1e6);
  const totalPrimesM = (est.totalEntries / 1e6).toFixed(1);
  $("math-vram-result").innerHTML = `
    <div class="lab-stat"><div class="lab-stat-k">Asal Sayı Toplamı π(lim0)+π(lim1)</div><div class="lab-stat-v mono">${totalPrimesM} M</div></div>
    <div class="lab-stat"><div class="lab-stat-k">FB + Context Tahmini</div><div class="lab-stat-v mono">${est.fbGb.toFixed(2)} GiB</div></div>
    <div class="lab-stat"><div class="lab-stat-k">En Küçük 1 Slot + Toplam</div><div class="lab-stat-v mono" style="color:${est.fits.g8 ? "var(--status-pass)" : "var(--status-fail)"}">${est.minSlotGb.toFixed(2)} / ${est.totalMinGb.toFixed(2)} GiB</div></div>`;

  const pill = (ok, label) => `<span class="badge ${ok ? "badge-pass" : "badge-fail"}" style="margin-right:6px;">${ok ? SVG_PASS : SVG_FAIL}${label}</span>`;
  $("math-vram-fits").innerHTML =
    pill(est.fits.g8, "RTX 5060 (8 GB)") +
    pill(est.fits.g24, "RTX 4090 (24 GB)") +
    pill(est.fits.g48, "L40S (48 GB)") +
    pill(est.fits.g80, "A100/H100 (80 GB)");
}

function initMathView() {
  $("math-jump-pills").innerHTML = MATH_MODELS.map((m) =>
    `<a href="#math-step-${escapeHtml(m.id)}" class="btn btn-sm" style="text-decoration:none;">${m.step}. ${escapeHtml(m.title.split(":")[0])}</a>`
  ).join("");

  $("math-models-list").innerHTML = MATH_MODELS.map((m) => `
    <article id="math-step-${escapeHtml(m.id)}" class="math-step-card">
      <div class="math-step-head">
        <h2 class="math-step-title">${m.step}. ${escapeHtml(m.title)}</h2>
        <button type="button" class="btn btn-sm" data-math-goto="${escapeHtml(m.targetView)}">Uygulamada Gör</button>
      </div>
      <p style="margin:0;font-size:13.5px;line-height:1.55;">${escapeHtml(m.highSchoolIdea)}</p>
      <div class="math-formula-box">
        <div class="math-formula">${escapeHtml(m.formula)}</div>
        <div class="math-formula-plain">${escapeHtml(m.formulaPlain)}</div>
      </div>
      <div>
        <div style="font-size:12px;font-weight:600;color:var(--ink-secondary);margin-bottom:4px;">Küçük Sayılarla Örnek &amp; Somut Kanıt</div>
        <pre class="math-example mono">${escapeHtml(m.workedExample)}</pre>
      </div>
      <p style="margin:0;font-size:12.5px;color:var(--ink-secondary);"><strong>Bu arayüzdeki karşılığı:</strong> ${escapeHtml(m.appMapping)}</p>
    </article>`).join("");

  $("math-models-list").addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-math-goto]");
    if (b) navigateToView(b.dataset.mathGoto);
  });

  $("math-open-glossary-btn").addEventListener("click", () => openGlossaryTerm(""));
  $("math-digits-x").addEventListener("input", updateRhoLab);
  $("math-digits-b").addEventListener("input", updateRhoLab);
  $("math-lim0").addEventListener("input", updateVramLab);
  $("math-lim1").addEventListener("input", updateVramLab);

  document.querySelectorAll("[data-vram-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [l0, l1] = btn.dataset.vramPreset.split(",").map(Number);
      $("math-lim0").value = String(l0);
      $("math-lim1").value = String(l1);
      updateVramLab();
    });
  });

  updateRhoLab();
  updateVramLab();
}

function openDialog(title, content) {
  $("dialog-title").textContent = title;
  $("dialog-pre").textContent = content;
  $("detail-dialog").showModal();
}

/* ---------------- Live Native RTX 5060 Telemetry ---------------- */
async function pollGpuLive() {
  if (state.telemetryPaused || document.hidden) return;
  try {
    const g = await apiJson("/api/gpu/live");
    const dot = $("gpu-dot");
    if (g.stale) {
      dot.className = "telemetry-dot stale";
      $("gpu-pill-text").textContent = "RTX 5060: veri bayat";
      $("gpu-pill-detail").textContent = g.error || "";
      return;
    }
    dot.className = "telemetry-dot";
    $("gpu-pill-text").textContent = `RTX 5060: ${g.used_mb}/${g.total_mb} MiB`;
    $("gpu-pill-detail").textContent = `${g.temp_c ?? "-"}°C`;
    $("rail-gpu-ts").textContent = g.timestamp || "Canlı";
    $("rail-gpu-temp").textContent = `${g.temp_c ?? "-"}°C`;
    $("rail-gpu-mem").textContent = `${g.used_mb} MiB / ${g.free_mb} MiB boş`;
    $("rail-gpu-power").textContent = `%${g.gpu_util_pct ?? 0} · ${g.power_w ?? "-"} / ${g.power_cap_w ?? "-"} W`;

    state.gpuSamples.push({ used_mb: g.used_mb, free_mb: g.free_mb, ts: g.timestamp });
    if (state.gpuSamples.length > 90) state.gpuSamples.shift();
    renderVramStream($("vram-stream-canvas"), state.gpuSamples, g.total_mb || 8151);
  } catch (err) {
    $("gpu-dot").className = "telemetry-dot stale";
    $("gpu-pill-text").textContent = "RTX 5060: bağlantı yok";
  }
}

function initTelemetryLoop() {
  $("toggle-telemetry-btn").addEventListener("click", () => {
    state.telemetryPaused = !state.telemetryPaused;
    $("toggle-telemetry-btn").textContent = state.telemetryPaused ? "Sürdür" : "Duraklat";
    if (state.telemetryPaused) {
      $("gpu-dot").className = "telemetry-dot paused";
    } else {
      pollGpuLive();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !state.telemetryPaused) pollGpuLive();
  });
  pollGpuLive();
  setInterval(pollGpuLive, 1500);
}

/* ---------------- View 1: Ladder & Inspector ---------------- */
async function loadLadder() {
  const data = await apiJson("/api/ladder");
  state.rungs = data.rungs || [];
  renderMilestones();
  renderLadderTable();
  rerenderCharts();
  if (!state.rungs.some((r) => r.basamak === state.selectedBasamak) && state.rungs.length) {
    state.selectedBasamak = state.rungs[state.rungs.length - 1].basamak;
  }
  if (state.selectedBasamak) {
    selectRung(state.selectedBasamak);
  }
}

function renderMilestones() {
  const passed = state.rungs.filter((r) => r.durum === "PASS");
  const maxPass = passed.length ? passed[passed.length - 1] : null;
  const speedups = state.rungs.map((r) => Number(r.yield_ratio || 0)).filter((v) => v > 0);
  const vramFail = state.rungs.find((r) => (r.fail_sebebi || "").startsWith("VRAM"));

  $("ms-passed").textContent = `${passed.length} / ${state.rungs.length}`;
  $("ms-max-pass").textContent = maxPass ? `${maxPass.basamak} (${maxPass.n_digits}d)` : "—";
  if (maxPass && maxPass.vram_headroom_gb) {
    $("ms-max-pass-note").textContent = `0 overflow · ${maxPass.vram_headroom_gb} GiB boş VRAM`;
  }
  $("ms-speedup").textContent = speedups.length ? `${Math.max(...speedups).toFixed(1)}×` : "—";
  if (vramFail) {
    $("ms-wall").textContent = vramFail.basamak;
    $("ms-wall-note").textContent = `${vramFail.slot_need_gb} GiB slot > ${vramFail.slot_budget_gb} GiB bütçe`;
  } else {
    $("ms-wall").textContent = "Yok";
  }
}

function renderLadderTable() {
  const tbody = $("ladder-tbody");
  const sorted = [...state.rungs].sort((a, b) => {
    const k = state.sortKey;
    let va = a[k] ?? "";
    let vb = b[k] ?? "";
    if (k === "basamak") {
      va = parseInt(String(va).replace(/\D/g, ""), 10) || 0;
      vb = parseInt(String(vb).replace(/\D/g, ""), 10) || 0;
    } else {
      va = Number(va) || -999;
      vb = Number(vb) || -999;
    }
    return state.sortAsc ? va - vb : vb - va;
  });

  tbody.innerHTML = sorted.map((r) => {
    const p = r.params || {};
    const gd = r.glas_detail || {};
    const deg = p.degree || (gd.poly_degrees ? gd.poly_degrees["1"] : "—") || "—";
    const slotText = gd.n_slots ? `${gd.n_slots} × ${gd.slot_gb}G` : (r.slot_need_gb ? `${r.slot_need_gb}G / ${r.slot_budget_gb}G` : "—");
    const ovf = r.overflow_ratio ? `${r.overflow_msgs} (${r.overflow_ratio})` : "—";
    const badge = r.durum === "PASS"
      ? `<span class="badge badge-pass">${SVG_PASS}PASS</span>`
      : `<span class="badge badge-fail">${SVG_FAIL}FAIL</span>`;
    const cls = r.basamak === state.selectedBasamak ? "selected" : "";
    return `
      <tr data-basamak="${escapeHtml(r.basamak)}" class="${cls}">
        <th class="mono">${escapeHtml(r.basamak)}</th>
        <td data-label="Derece" class="mono">${escapeHtml(deg)}</td>
        <td data-label="Overflow" class="mono">${escapeHtml(ovf)}</td>
        <td data-label="GPU Slot" class="mono">${escapeHtml(slotText)}</td>
        <td data-label="Boş VRAM" class="mono">${r.vram_headroom_gb ? `${escapeHtml(r.vram_headroom_gb)} GiB` : "—"}</td>
        <td data-label="CPU ab/s" class="mono">${Number(r.cpu_unique_rels_s || 0) > 0 ? Number(r.cpu_unique_rels_s).toFixed(2) : "atlandı"}</td>
        <td data-label="GPU ab/s" class="mono">${Number(r.gpu_unique_rels_s || 0) > 0 ? Number(r.gpu_unique_rels_s).toFixed(2) : "0"}</td>
        <td data-label="Oran" class="mono">${r.yield_ratio ? `${Number(r.yield_ratio).toFixed(2)}×` : "—"}</td>
        <td data-label="Durum">${badge}</td>
      </tr>`;
  }).join("");

  tbody.querySelectorAll("tr[data-basamak]").forEach((tr) => {
    tr.addEventListener("click", () => selectRung(tr.dataset.basamak));
  });
}

async function selectRung(basamak) {
  state.selectedBasamak = basamak;
  renderLadderTable();
  rerenderCharts();

  const r = state.rungs.find((x) => x.basamak === basamak);
  if (!r) return;
  $("inspector-title").textContent = `Basamak: ${r.basamak}`;
  $("inspector-sub").textContent = `${r.n_digits} basamak · ${r.n_source} N · ${r.poly_source} poly`;

  const p = r.params || {};
  const gd = r.glas_detail || {};
  const nh = r.native_host || {};

  const verdictCls = r.durum === "PASS" ? "verdict-box" : "verdict-box fail";
  $("panel-summary").innerHTML = `
    <div class="${verdictCls}">${escapeHtml(explainRungPlain(r))}</div>
    <div class="kv-list">
      <span class="kv-k">Durum</span><span class="kv-v">${escapeHtml(r.durum)} ${r.fail_sebebi ? `(${escapeHtml(r.fail_sebebi)})` : ""}</span>
      <span class="kv-k">lim0 / lim1</span><span class="kv-v mono">${fmtCompact(Number(p.lim0))} / ${fmtCompact(Number(p.lim1))}</span>
      <span class="kv-k">lpb / mfb</span><span class="kv-v mono">(${escapeHtml(p.lpb0 || "?")},${escapeHtml(p.lpb1 || "?")}) / (${escapeHtml(p.mfb0 || "?")},${escapeHtml(p.mfb1 || "?")})</span>
      <span class="kv-k">GPU ab/s</span><span class="kv-v mono">${escapeHtml(r.gpu_unique_rels_s)}</span>
      <span class="kv-k">CPU ab/s</span><span class="kv-v mono">${escapeHtml(r.cpu_unique_rels_s)}</span>
      <span class="kv-k">WSL Peak / Boş</span><span class="kv-v mono">${gd.vram_peak_mb ? `${gd.vram_peak_mb} / ${gd.vram_min_free_mb} MiB` : "—"}</span>
      <span class="kv-k">Native 1Hz Host</span><span class="kv-v mono">${nh.native_peak_used_mb ? `${nh.native_peak_used_mb} / ${nh.native_min_free_mb} MiB` : "—"}</span>
    </div>`;

  const times = gd.gpu_times_s || {};
  const timesRows = Object.entries(times).map(([k, v]) => `<span class="kv-k">GPU ${escapeHtml(k)}</span><span class="kv-v mono">${v} s</span>`).join("");
  $("panel-glas").innerHTML = `
    <div class="kv-list">
      <span class="kv-k">Slot Düzeni</span><span class="kv-v mono">${gd.n_slots ? `${gd.n_slots} × ${gd.slot_gb} GB (2^${gd.chunk_pow})` : (r.slot_need_gb ? `${r.slot_need_gb} GB / ${r.slot_budget_gb} GB` : "—")}</span>
      <span class="kv-k">İş Parçacığı</span><span class="kv-v mono">${gd.siever_threads ? `${gd.siever_threads} siever / ${gd.worker_threads} worker` : "—"}</span>
      <span class="kv-k">Survivors</span><span class="kv-v mono">${gd.survivors ? `${gd.survivors.toLocaleString("tr-TR")} (facul: ${gd.facul_calls.toLocaleString("tr-TR")})` : "—"}</span>
      ${timesRows}
    </div>`;

  $("panel-logs").innerHTML = `<span style="font-size:12px;color:var(--ink-secondary)">Log yükleniyor...</span>`;
  $("open-full-log-btn").hidden = true;
  try {
    const det = await apiJson(`/api/ladder/${encodeURIComponent(basamak)}/inspect`);
    state.activeInspect = det;
    const gLogs = det.glas?.logs || {};
    const firstLogName = Object.keys(gLogs)[0];
    const logBody = firstLogName ? gLogs[firstLogName] : "Log bulunamadı.";
    const relsSample = (det.glas?.rels_sample || []).slice(0, 8).join("\n");
    $("panel-logs").innerHTML = `<pre class="code-box mono" style="max-height:200px;">${escapeHtml(logBody)}${relsSample ? `\n\n--- İlk İlişkiler ---\n${escapeHtml(relsSample)}` : ""}</pre>`;
    if (firstLogName) {
      $("open-full-log-btn").hidden = false;
      $("open-full-log-btn").onclick = () => openDialog(`${basamak} — ${firstLogName}`, logBody + (relsSample ? `\n\n--- Örnek İlişkiler ---\n${relsSample}` : ""));
    }
  } catch (err) {
    $("panel-logs").innerHTML = `<span class="alert-banner error">${escapeHtml(err.message)}</span>`;
  }
}

/* ---------------- View 2: Polys & Murphy-E ---------------- */
async function loadPolys() {
  const data = await apiJson("/api/polys");
  state.polys = data.polys || [];
  $("poly-tbody").innerHTML = state.polys.map((p) => `
    <tr data-path="${escapeHtml(p.path)}" class="${p.path === state.selectedPolyPath ? "selected" : ""}">
      <th class="mono">${escapeHtml(p.name)}</th>
      <td>${escapeHtml(p.source)}</td>
      <td class="mono">${p.n_digits ?? "—"}</td>
      <td class="mono">${p.degree ?? "—"}</td>
      <td class="mono">${p.skew ? Number(p.skew).toFixed(0) : "—"}</td>
    </tr>`).join("");

  $("poly-tbody").querySelectorAll("tr[data-path]").forEach((tr) => {
    tr.addEventListener("click", () => inspectPoly(tr.dataset.path));
  });

  const opts = state.polys.map((p) => `<option value="${escapeHtml(p.path)}">${escapeHtml(p.name)} (${p.n_digits ?? "?"}d, deg=${p.degree ?? "?"})</option>`).join("");
  $("me-poly-select").innerHTML = opts;
  $("qs-poly").innerHTML = opts;
  const rsa240 = state.polys.find((p) => p.name === "rsa240.poly");
  if (rsa240) $("me-poly-select").value = rsa240.path;
  syncQsPresetLambdas(true);
}

async function inspectPoly(path) {
  state.selectedPolyPath = path;
  $("poly-tbody").querySelectorAll("tr").forEach((tr) => tr.classList.toggle("selected", tr.dataset.path === path));
  $("poly-preview").textContent = "Yükleniyor...";
  try {
    const res = await apiJson(`/api/polys/content?path=${encodeURIComponent(path)}`);
    $("poly-preview").textContent = res.content;
  } catch (err) {
    $("poly-preview").textContent = `Hata: ${err.message}`;
  }
}

function initPolyActions() {
  $("refresh-polys-btn").addEventListener("click", loadPolys);
  $("load-poly-to-murphy-btn").addEventListener("click", () => {
    if (state.selectedPolyPath) $("me-poly-select").value = state.selectedPolyPath;
  });

  $("murphy-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const btn = $("me-submit-btn");
    btn.disabled = true;
    btn.textContent = "Hesaplanıyor...";
    $("me-result").innerHTML = "";
    try {
      const res = await apiJson("/api/murphy-e", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          poly_path: $("me-poly-select").value,
          bf: Number($("me-bf").value),
          bg: Number($("me-bg").value),
          area: Number($("me-area").value),
          samples: Number($("me-samples").value),
        }),
      });
      $("me-result").innerHTML = `
        <div class="job-item">
          <div class="kv-list">
            <span class="kv-k">Murphy-E (Hesaplanan)</span><span class="kv-v mono" style="color:var(--accent-gpu);font-weight:700">${res.murphy_e_computed.toExponential(6)}</span>
            <span class="kv-k">Referans Murphy-E</span><span class="kv-v mono">${res.murphy_e_reference ? res.murphy_e_reference.toExponential(6) : "—"}</span>
            <span class="kv-k">Bağıl Fark</span><span class="kv-v mono">${res.relative_error_pct !== null ? `%${res.relative_error_pct}` : "—"}</span>
            <span class="kv-k">alpha(poly0) / alpha(poly1)</span><span class="kv-v mono">${res.alpha_poly0.toFixed(4)} / ${res.alpha_poly1.toFixed(4)}</span>
            <span class="kv-k">Skew / Süre</span><span class="kv-v mono">${res.skew?.toFixed(2) ?? "—"} · ${res.elapsed_s} s</span>
          </div>
        </div>`;
    } catch (err) {
      $("me-result").innerHTML = `<div class="alert-banner error">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Murphy-E hesapla";
    }
  });

  $("ps-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const job = await apiJson("/api/jobs/polyselect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n: $("ps-n").value.trim() || null,
          digits: Number($("ps-digits").value),
          degree: Number($("ps-degree").value),
          P: Number($("ps-p").value),
          admax: Number($("ps-admax").value),
          save_name: $("ps-name").value.trim() || "lab_custom",
          wall_timeout: Number($("ps-timeout").value),
        }),
      });
      state.activeJobId = job.job_id;
      pollJobs();
    } catch (err) {
      openDialog("Polyselect Hatası", err.message);
    }
  });
}

/* ---------------- View 3: Q-Sampling ---------------- */
function syncQsPresetLambdas(autoPickPoly = true) {
  const csize = $("qs-preset").value;
  const p = state.params.find((x) => x.csize === csize);
  if (!p) return;
  if (autoPickPoly && state.polys.length) {
    const targetName = csize === "c240" ? "rsa240.poly" : `${csize}.poly`;
    const match = state.polys.find((x) => x.name === targetName) || state.polys.find((x) => x.name === `${csize}.poly`);
    if (match) $("qs-poly").value = match.path;
  }
  $("qs-lam0").value = p.lambda0_rec;
  $("qs-lam1").value = p.lambda1_rec;
  const selPoly = state.polys.find((x) => x.path === $("qs-poly").value);
  const degMismatch = selPoly && selPoly.degree && p.degree && selPoly.degree !== p.degree;
  const banner = $("qs-guard-banner");
  let msg = !p.lambda0_explicit
    ? `<span><strong>${escapeHtml(csize)}</strong> dosyasında açık lambda tanımlı değil; <code>glas.cpp (+0.3)</code> taşmasını önlemek için standart <strong>mfb/lpb = (${p.lambda0_rec}, ${p.lambda1_rec})</strong> otomatik uygulandı.</span>`
    : `<span><strong>${escapeHtml(csize)}</strong> açık lambda değerleri: <strong>(${p.lambda0_rec}, ${p.lambda1_rec})</strong>.</span>`;
  if (degMismatch) {
    msg += ` <strong style="color:var(--status-fail)">Uyarı: Seçili polinom deg=${selPoly.degree}, fakat ${escapeHtml(csize)} için deg=${p.degree} beklenir.</strong>`;
  }
  banner.innerHTML = msg;
}

function initQSampling() {
  $("qs-preset").addEventListener("change", () => syncQsPresetLambdas(true));
  $("qs-poly").addEventListener("change", () => syncQsPresetLambdas(false));
  $("qs-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const job = await apiJson("/api/jobs/q-sampling", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          poly_path: $("qs-poly").value,
          csize: $("qs-preset").value,
          siever: $("qs-siever").value,
          n_per_block: Number($("qs-nq").value),
          threads: Number($("qs-threads").value),
          lambda0: $("qs-lam0").value ? Number($("qs-lam0").value) : null,
          lambda1: $("qs-lam1").value ? Number($("qs-lam1").value) : null,
        }),
      });
      state.activeJobId = job.job_id;
      pollJobs();
    } catch (err) {
      openDialog("Görev Başlatılamadı", err.message);
    }
  });
  $("qs-cancel-btn").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
    pollJobs();
  });
}

/* ---------------- View 4: Params & Cloud GPU ---------------- */
async function loadParams() {
  const data = await apiJson("/api/params");
  state.params = data.params || [];
  $("params-matrix-title").textContent = `${state.params.length} CADO Parametre Seti Matrisi`;
  $("qs-preset").innerHTML = state.params.map((p) => `<option value="${escapeHtml(p.csize)}">${escapeHtml(p.csize)} (deg=${p.degree}, lim=${fmtCompact(p.lim0)}/${fmtCompact(p.lim1)})</option>`).join("");
  if (state.params.some((p) => p.csize === "c195")) $("qs-preset").value = "c195";
  syncQsPresetLambdas();
  renderParamsTable();
  rerenderCharts();
}

function renderParamsTable() {
  const q = ($("params-filter").value || "").trim().toLowerCase();
  const rows = state.params.filter((p) => !q || p.csize.toLowerCase().includes(q));
  const check = (ok) => ok ? `<span style="color:var(--status-pass)">✓</span>` : `<span style="color:var(--status-fail)">×</span>`;
  $("params-tbody").innerHTML = rows.map((p) => `
    <tr>
      <th class="mono">${escapeHtml(p.csize)}</th>
      <td data-label="Deg" class="mono">${p.degree}</td>
      <td data-label="lim0 / lim1" class="mono">${fmtCompact(p.lim0)} / ${fmtCompact(p.lim1)}</td>
      <td data-label="lpb / mfb" class="mono">(${p.lpb0},${p.lpb1}) / (${p.mfb0},${p.mfb1})</td>
      <td data-label="Önerilen λ" class="mono">${p.lambda0_rec} / ${p.lambda1_rec}</td>
      <td data-label="Tahmini FB" class="mono">${p.est_fb_gb.toFixed(2)} GiB</td>
      <td data-label="Min Slot" class="mono">${p.est_min_slot_gb.toFixed(2)} GiB</td>
      <td data-label="GPU Uyumu" class="mono">${check(p.fits["8gb"])} / ${check(p.fits["24gb"])} / ${check(p.fits["48gb"])} / ${check(p.fits["80gb"])}</td>
    </tr>`).join("");
}

/* ---------------- Jobs Polling ---------------- */
async function pollJobs() {
  try {
    const data = await apiJson("/api/jobs");
    state.jobs = data.jobs || [];
    renderJobsList();
    if (state.activeJobId) {
      const detail = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}`);
      $("qs-live-meta").textContent = `${detail.title} · ${detail.status} (${detail.elapsed_s ?? 0}s)`;
      $("qs-live-log").textContent = (detail.logs || []).join("\n") || "Çıktı bekleniyor...";
      $("qs-cancel-btn").hidden = detail.status !== "running";
      if (detail.status === "completed" && detail.kind === "polyselect") loadPolys();
      if (detail.status === "completed" && detail.kind === "ladder") loadLadder();
    }
  } catch (_) {}
}

function renderJobsList() {
  const wrap = $("jobs-list");
  if (!state.jobs.length) {
    wrap.innerHTML = `<span style="color:var(--ink-secondary);font-size:12px;">Henüz görev kaydı yok.</span>`;
    return;
  }
  wrap.innerHTML = state.jobs.slice(0, 6).map((j) => {
    const bCls = j.status === "completed" ? "badge-pass" : (j.status === "running" ? "badge-info" : "badge-fail");
    const bIcon = j.status === "completed" ? SVG_PASS : (j.status === "running" ? SVG_RUN : SVG_FAIL);
    return `
      <div class="job-item">
        <div class="job-head">
          <strong style="font-size:12px;">${escapeHtml(j.title)}</strong>
          <span class="badge ${bCls}">${bIcon}${escapeHtml(j.status)}</span>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--ink-secondary);">
          <span class="mono">${j.elapsed_s ?? 0}s</span>
          <div style="display:flex;gap:6px;">
            <button type="button" class="btn btn-sm" data-inspect-job="${escapeHtml(j.job_id)}">Log</button>
            ${j.status === "running" ? `<button type="button" class="btn btn-sm btn-danger" data-cancel-job="${escapeHtml(j.job_id)}">Durdur</button>` : ""}
          </div>
        </div>
      </div>`;
  }).join("");

  wrap.querySelectorAll("[data-inspect-job]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const det = await apiJson(`/api/jobs/${encodeURIComponent(btn.dataset.inspectJob)}`);
      state.activeJobId = det.job_id;
      openDialog(det.title, (det.logs || []).join("\n") || "Log boş.");
    });
  });
  wrap.querySelectorAll("[data-cancel-job]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiJson(`/api/jobs/${encodeURIComponent(btn.dataset.cancelJob)}/cancel`, { method: "POST" });
      pollJobs();
    });
  });
}

/* ---------------- Charts Rerender ---------------- */
function rerenderCharts() {
  const tip = $("chart-tooltip");
  renderLadderChart($("ladder-svg"), state.rungs, state.selectedBasamak, {
    onSelect: (r) => selectRung(r.basamak),
    onHover: (r, ev) => {
      const nh = r.native_host || {};
      const gd = r.glas_detail || {};
      const peak = nh.native_peak_used_mb || gd.vram_peak_mb;
      tip.innerHTML = `<strong>${escapeHtml(r.basamak)}</strong> (${escapeHtml(r.durum)})<br>GPU: ${escapeHtml(r.gpu_unique_rels_s)} ab/s${Number(r.cpu_unique_rels_s || 0) > 0 ? `<br>CPU: ${escapeHtml(r.cpu_unique_rels_s)} ab/s (${escapeHtml(r.yield_ratio)}×)` : ""}${peak ? `<br>Peak VRAM: ${peak} MiB` : ""}${r.fail_sebebi ? `<br>${escapeHtml(r.fail_sebebi)}` : ""}`;
      tip.hidden = false;
      const x = (ev.clientX || 200) + 14;
      const y = (ev.clientY || 200) + 14;
      tip.style.left = `${Math.min(window.innerWidth - 290, x)}px`;
      tip.style.top = `${Math.min(window.innerHeight - 120, y)}px`;
    },
    onLeave: () => { tip.hidden = true; },
  });

  if (state.params.length) {
    renderGpuFeasibilityChart($("feasibility-svg"), state.params, Number($("tier-select").value || 8));
  }
}

/* ---------------- Research Journal ---------------- */
/* ---------------- Research Journal Sub-tabs & Living Paper ---------------- */
function initJournalTabs() {
  const tabs = [...document.querySelectorAll('#journal-tablist [role="tab"]')];
  const panels = {
    "jtab-overview": $("jpanel-overview"),
    "jtab-paper": $("jpanel-paper"),
  };
  function selectTab(tab) {
    tabs.forEach((t) => {
      const active = t === tab;
      t.setAttribute("aria-selected", active ? "true" : "false");
      const pnl = panels[t.id];
      if (pnl) {
        pnl.hidden = !active;
        if (active) pnl.setAttribute("tabindex", "0");
        else pnl.removeAttribute("tabindex");
      }
    });
  }
  tabs.forEach((t, idx) => {
    t.addEventListener("click", () => selectTab(t));
    t.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        const nextIdx = (idx + (ev.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
        tabs[nextIdx].focus();
        selectTab(tabs[nextIdx]);
      }
    });
  });

  const copyBtn = $("copy-paper-btn");
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      const raw = state.journal?.paper?.raw_markdown || "";
      if (!raw) return;
      const lbl = copyBtn.querySelector("span");
      try {
        await navigator.clipboard.writeText(raw);
        if (lbl) lbl.textContent = "Kopyalandı";
      } catch {
        if (lbl) lbl.textContent = "İndir Butonunu Kullanın";
      }
      setTimeout(() => {
        if (lbl) lbl.textContent = "Markdown Kopyala";
      }, 2200);
    });
  }
}

function prettifyMathTex(tex) {
  let s = String(tex || "");
  s = s.replace(/\\text\{([^}]*)\}/g, "$1");
  s = s.replace(/\\mathbb\{F\}/g, "𝔽").replace(/\\mathbb\{([A-Z])\}/g, "$1");
  for (let pass = 0; pass < 3; pass += 1) {
    s = s.replace(/_\{([^{}]+)\}/g, "_$1").replace(/\^\{([^{}]+)\}/g, "^$1");
  }
  for (let pass = 0; pass < 4; pass += 1) {
    s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1) / ($2)");
  }
  s = s
    .replace(/\\qquad/g, "   ")
    .replace(/\\quad/g, "  ")
    .replace(/\\rho/g, "ρ")
    .replace(/\\alpha/g, "α")
    .replace(/\\lambda/g, "λ")
    .replace(/\\approx/g, "≈")
    .replace(/\\ge/g, "≥")
    .replace(/\\le/g, "≤")
    .replace(/\\in/g, "∈")
    .replace(/\\cdot/g, "·")
    .replace(/\\times/g, "×")
    .replace(/\\pmod\{([^}]*)\}/g, "(mod $1)")
    .replace(/\\([a-zA-Z]+)/g, "$1");
  return s.replace(/\s+/g, " ").trim();
}

function formatPaperInline(text) {
  let s = escapeHtml(text);
  s = s.replace(/\$\$([^$]+)\$\$/g, (_, eq) => `<code class="mono">${escapeHtml(prettifyMathTex(eq))}</code>`);
  s = s.replace(/\$([^$\n]+)\$/g, (_, eq) => `<code class="mono">${escapeHtml(prettifyMathTex(eq))}</code>`);
  s = s.replace(/`([^`]+)`/g, '<code class="mono">$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return s;
}

function renderPaperSectionMarkdown(md) {
  const lines = String(md || "").split(/\r?\n/);
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const line = rawLine.trim();
    if (!line || line === "---") {
      i += 1;
      continue;
    }

    if (line.startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(escapeHtml(lines[i]));
        i += 1;
      }
      i += 1;
      out.push(`<pre class="paper-code">${codeLines.join("\n")}</pre>`);
      continue;
    }

    if (line.startsWith("$$")) {
      let eq = line.slice(2);
      if (eq.endsWith("$$")) {
        eq = eq.slice(0, -2);
        i += 1;
      } else {
        const buf = [eq];
        i += 1;
        while (i < lines.length && !lines[i].trim().endsWith("$$")) {
          buf.push(lines[i]);
          i += 1;
        }
        i += 1;
        eq = buf.join(" ");
      }
      out.push(`<div class="paper-formula">${escapeHtml(prettifyMathTex(eq.trim()))}</div>`);
      continue;
    }

    if (line.startsWith("|") && i + 1 < lines.length && /^\|[\s:|-]+\|?$/.test(lines[i + 1].trim())) {
      const splitRow = (row) => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const headers = splitRow(lines[i]);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        bodyRows.push(splitRow(lines[i]));
        i += 1;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${formatPaperInline(h)}</th>`).join("")}</tr></thead>`;
      const tbody = `<tbody>${bodyRows.map((cells) => `<tr>${cells.map((c, idx) => (idx === 0 ? `<th scope="row">${formatPaperInline(c)}</th>` : `<td data-label="${escapeHtml(headers[idx] || "")}">${formatPaperInline(c)}</td>`)).join("")}</tr>`).join("")}</tbody>`;
      out.push(`<div class="table-wrapper responsive-stack"><table class="data-table">${thead}${tbody}</table></div>`);
      continue;
    }

    if (line.startsWith("### ")) {
      out.push(`<h3>${formatPaperInline(line.slice(4))}</h3>`);
      i += 1;
      continue;
    }

    if (line.startsWith("> ")) {
      const q = [];
      while (i < lines.length && lines[i].trim().startsWith("> ")) {
        q.push(formatPaperInline(lines[i].trim().slice(2)));
        i += 1;
      }
      out.push(`<blockquote class="paper-quote">${q.join("<br>")}</blockquote>`);
      continue;
    }

    if (/^-\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^-\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatPaperInline(lines[i].trim().replace(/^-\s+/, ""))}</li>`);
        i += 1;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatPaperInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
        i += 1;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const pLines = [line];
    i += 1;
    while (i < lines.length) {
      const nxt = lines[i].trim();
      if (!nxt || nxt === "---" || nxt.startsWith("#") || nxt.startsWith("> ") || nxt.startsWith("|") || nxt.startsWith("```") || nxt.startsWith("$$") || /^-\s+/.test(nxt) || /^\d+\.\s+/.test(nxt)) {
        break;
      }
      pLines.push(nxt);
      i += 1;
    }
    out.push(`<p>${formatPaperInline(pLines.join(" "))}</p>`);
  }
  return out.join("\n");
}

function renderPaper(paper) {
  if (!paper) return;
  if ($("paper-title")) $("paper-title").textContent = paper.title || "Bilimsel Makale Taslağı";
  if ($("paper-version-badge")) $("paper-version-badge").textContent = paper.version || "Canlı Taslak";
  if ($("paper-meta-line")) {
    const wc = paper.word_count ? `${paper.word_count} kelime` : "—";
    const upd = paper.updated_at || "—";
    $("paper-meta-line").textContent = `${wc} · Son güncelleme: ${upd} · Kaynak: reports/PAPER_DRAFT.md`;
  }
  const sections = paper.sections || [];
  if ($("paper-toc")) {
    $("paper-toc").innerHTML = sections.map((sec) => `<button type="button" class="paper-toc-link" data-paper-target="${escapeHtml(sec.id)}">${escapeHtml(sec.title)}</button>`).join("");
    $("paper-toc").querySelectorAll("[data-paper-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = document.getElementById(btn.dataset.paperTarget);
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }
  if ($("paper-content")) {
    if (!sections.length) {
      $("paper-content").innerHTML = `<p style="color:var(--ink-secondary);">Makale dosyası bulunamadı.</p>`;
      return;
    }
    $("paper-content").innerHTML = sections.map((sec) => `
      <section id="${escapeHtml(sec.id)}" class="paper-section">
        <h2>${escapeHtml(sec.title)}</h2>
        ${renderPaperSectionMarkdown(sec.markdown)}
      </section>`).join("");
  }
}

async function loadJournal() {
  try {
    const data = await apiJson("/api/journal");
    state.journal = data;
    renderJournal(data);
  } catch (err) {
    const el = $("jrn-meta-line");
    if (el) el.textContent = `Çalışma günlüğü yüklenemedi: ${err.message}`;
  }
}

function renderJournal(d) {
  if (!d) return;
  const k = d.kpis || {};
  const m = d.meta || {};
  $("jrn-kpi-rung").textContent = k.max_verified_rung || "—";
  $("jrn-kpi-rung-note").textContent = k.max_verified_note || "";
  $("jrn-kpi-drop").textContent = k.combined_gpu_day_drop || "—";
  $("jrn-kpi-drop-note").textContent = k.combined_gpu_day_note || "";
  $("jrn-kpi-ropt").textContent = k.gpu_ropt_speedup || "—";
  $("jrn-kpi-ropt-note").textContent = k.gpu_ropt_note || "";
  $("jrn-kpi-rsa896").textContent = k.rsa896_phases_done || "—";
  $("jrn-kpi-rsa896-note").textContent = k.rsa896_note || "";

  const pct = Number(k.rsa896_progress_pct ?? 60);
  $("jrn-progress-label").textContent = `%${pct} (${k.rsa896_phases_done || "7 / 7 Faz"})`;
  $("jrn-progress-fill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
  const barWrap = $("jrn-progress-fill").closest('[role="progressbar"]');
  if (barWrap) barWrap.setAttribute("aria-valuenow", String(pct));
  $("jrn-meta-line").textContent = `${m.gpu || ""} · Klasör: ${m.project_root || ""} · Son rapor güncellemesi: ${m.updated_at || "—"}`;

  $("jrn-roadmap-list").innerHTML = (d.rsa896_roadmap || []).map((ph) => {
    const cls = ph.status === "done" ? "badge-pass" : (ph.status === "next" ? "badge-info" : "badge-warn");
    const chips = (ph.metrics || []).map((x) => `<span class="chip mono">${escapeHtml(x)}</span>`).join("");
    return `
      <article class="roadmap-card roadmap-${escapeHtml(ph.status || "planned")}">
        <div class="guide-card-head">
          <h3><span class="mono" style="color:var(--accent-gpu);margin-right:6px;">${escapeHtml(ph.phase)}</span>${escapeHtml(ph.title)}</h3>
          <span class="badge ${cls}">${ph.status === "done" ? SVG_PASS : SVG_RUN}${escapeHtml(ph.status_label)}</span>
        </div>
        <div class="metric-chips">${chips}</div>
        <p>${escapeHtml(ph.detail)}</p>
        <p style="font-size:12px;color:var(--ink-secondary);margin-top:4px;"><strong>RSA-896 Etkisi:</strong> ${escapeHtml(ph.rsa896_impact)}</p>
      </article>`;
  }).join("");

  $("jrn-contrib-grid").innerHTML = (d.contributions || []).map((c) => `
    <article class="guide-card">
      <div class="guide-card-head">
        <h3>${escapeHtml(c.title)}</h3>
        <span class="badge badge-info">${escapeHtml(c.tag)}</span>
      </div>
      <p>${escapeHtml(c.summary)}</p>
      <p class="mono" style="font-size:12px;color:var(--status-pass);margin-top:6px;">Kanıt: ${escapeHtml(c.proof)}</p>
    </article>`).join("");

  $("jrn-findings-list").innerHTML = (d.hidden_findings || []).map((f) => {
    const chips = (f.metrics || []).map((x) => `<span class="chip mono">${escapeHtml(x)}</span>`).join("");
    return `
      <article class="finding-card">
        <div class="guide-card-head">
          <h3><span class="mono" style="color:var(--accent-cpu);margin-right:6px;">${escapeHtml(f.code)}</span>${escapeHtml(f.title)}</h3>
        </div>
        <div class="metric-chips">${chips}</div>
        <p>${escapeHtml(f.detail)}</p>
      </article>`;
  }).join("");

  $("jrn-ropt-tbody").innerHTML = (d.gpu_ropt_table || []).map((r) => {
    const me = r.best_MurphyE !== null && r.best_MurphyE !== undefined ? Number(r.best_MurphyE).toExponential(3) : "—";
    const ep = r.best_Eprime !== null && r.best_Eprime !== undefined ? Number(r.best_Eprime).toExponential(3) : "—";
    return `
      <tr>
        <th scope="row" class="mono">${escapeHtml(r.test)} · ${escapeHtml(r.name)}</th>
        <td data-label="Effort" class="mono">${escapeHtml(r.effort)}</td>
        <td data-label="Duvar (s)" class="mono">${r.wall_s !== null && r.wall_s !== undefined ? r.wall_s : "—"}</td>
        <td data-label="Duvar Hızı" class="mono" style="font-weight:600;color:var(--accent-gpu);">${r.wall_speedup ? `${r.wall_speedup}×` : "—"}</td>
        <td data-label="Stage-2 (s)" class="mono">${r.stage2_s !== null && r.stage2_s !== undefined ? r.stage2_s : "—"}</td>
        <td data-label="Stage-2 Hızı" class="mono" style="font-weight:600;color:var(--status-pass);">${r.stage2_speedup ? `${r.stage2_speedup}×` : "—"}</td>
        <td data-label="Tamamlanan" class="mono">${r.polys_completed ?? "—"}</td>
        <td data-label="En İyi MurphyE" class="mono">${escapeHtml(me)}</td>
        <td data-label="En İyi E'" class="mono">${escapeHtml(ep)}</td>
      </tr>`;
  }).join("");

  $("jrn-regime-tbody").innerHTML = (d.poly_regime_table || []).map((r) => `
    <tr>
      <th scope="row" class="mono">${escapeHtml(r.basamak)}</th>
      <td data-label="Deney">${escapeHtml(r.label)}</td>
      <td data-label="lpb0 / lpb1" class="mono">${escapeHtml(r.lpb)}</td>
      <td data-label="Row Window">${escapeHtml(r.rw16)}</td>
      <td data-label="Steady ab/s" class="mono">${r.ab_steady ?? "—"}</td>
      <td data-label="GPU ab/s" class="mono" style="font-weight:600;">${r.ab_gpu ?? "—"}</td>
      <td data-label="Proj. GPU-Gün" class="mono" style="color:var(--accent-gpu);font-weight:600;">${r.proj_gpu_days ?? "—"}</td>
      <td data-label="Overflow" class="mono">${r.overflows ?? 0}</td>
      <td data-label="Not">${escapeHtml(r.note)}</td>
    </tr>`).join("");

  if ($("jrn-opt3-tbody")) {
    $("jrn-opt3-tbody").innerHTML = (d.opt3_bench_table || []).map((r) => {
      const g = Number(r.gain_pct || 0);
      const gStr = g === 0 ? "taban" : `${g > 0 ? "+" : ""}${g.toFixed(2)}%`;
      const gColor = g > 0 ? "var(--status-pass)" : "var(--ink-secondary)";
      return `
        <tr>
          <th scope="row" class="mono">${escapeHtml(r.regime)}</th>
          <td data-label="Konfigürasyon" class="mono">${escapeHtml(r.config)}</td>
          <td data-label="Steady (s)" class="mono">${r.steady_s ?? "—"}</td>
          <td data-label="ab/s" class="mono" style="font-weight:600;">${r.ab_per_s ?? "—"}</td>
          <td data-label="Kazanç" class="mono" style="font-weight:600;color:${gColor};">${escapeHtml(gStr)}</td>
          <td data-label="resieve_s" class="mono">${r.resieve_s ?? "—"}</td>
          <td data-label="filter_s" class="mono">${r.filter_s ?? "—"}</td>
          <td data-label="CPU proc (s)" class="mono">${r.proc_thr_s ?? "—"}</td>
          <td data-label="Proj. GPU-Gün" class="mono" style="color:var(--accent-gpu);">${r.proj_gpu_days ?? "—"}</td>
        </tr>`;
    }).join("");
  }

  if ($("jrn-chunk-note") && d.chunk_slope_meta) {
    $("jrn-chunk-note").textContent = d.chunk_slope_meta;
  }
  if ($("jrn-chunk-tbody")) {
    $("jrn-chunk-tbody").innerHTML = (d.chunk_slope_table || []).map((r) => `
      <tr>
        <th scope="row" class="mono">${escapeHtml(r.chunk)}</th>
        <td data-label="Sweep / sq" class="mono">${r.sweeps_per_sq ?? "—"}</td>
        <td data-label="fill_s" class="mono" style="font-weight:600;color:var(--accent-gpu);">${r.fill_s ?? "—"}</td>
        <td data-label="region_s" class="mono">${r.region_s ?? "—"}</td>
        <td data-label="steady_s" class="mono">${r.steady_s ?? "—"}</td>
        <td data-label="ab/s" class="mono">${r.ab_per_s ?? "—"}</td>
        <td data-label="Tip / Doğrulama">${escapeHtml(r.kind)}</td>
      </tr>`).join("");
  }

  if ($("jrn-h100-note") && d.h100_hw_meta) {
    $("jrn-h100-note").textContent = d.h100_hw_meta;
  }
  if ($("jrn-h100-tbody")) {
    $("jrn-h100-tbody").innerHTML = (d.h100_bench_table || []).map((r) => {
      const g = r.gain_pct;
      const gStr = g === null || g === undefined ? "—" : (Number(g) === 0 ? "taban" : `${Number(g) > 0 ? "+" : ""}${Number(g).toFixed(2)}%`);
      const gColor = g > 0 ? "var(--status-pass)" : (g < 0 ? "var(--status-warn)" : "var(--ink-secondary)");
      const relStr = r.category === "gpu-ropt" && r.ab_unique ? Number(r.ab_unique).toExponential(3) : (r.ab_unique ?? "—");
      const speedStr = r.category === "gpu-ropt" && r.ab_per_s ? `${r.ab_per_s}×` : (r.ab_per_s ?? "—");
      return `
        <tr>
          <th scope="row">${escapeHtml(r.category)}</th>
          <td data-label="Basamak / Test">${escapeHtml(r.regime)}</td>
          <td data-label="Konfigürasyon" class="mono">${escapeHtml(r.config)}</td>
          <td data-label="nq" class="mono">${r.nq ?? "—"}</td>
          <td data-label="İlişki / MurphyE" class="mono">${escapeHtml(String(relStr))}</td>
          <td data-label="Steady / Duvar (s)" class="mono">${r.steady_s ?? "—"}</td>
          <td data-label="ab/s veya Hız" class="mono" style="font-weight:600;">${escapeHtml(String(speedStr))}</td>
          <td data-label="Kazanç" class="mono" style="font-weight:600;color:${gColor};">${escapeHtml(gStr)}</td>
          <td data-label="Proj. H100-Gün" class="mono" style="color:var(--accent-gpu);">${r.proj_days ?? "—"}</td>
          <td data-label="Not">${escapeHtml(r.note || "")}</td>
        </tr>`;
    }).join("");
  }

  if ($("jrn-phase5-tbody")) {
    $("jrn-phase5-tbody").innerHTML = (d.phase5_discoveries_table || []).map((r) => {
      const fdbCell = r.factordb_id
        ? `<a class="mono" href="https://factordb.com/index.php?id=${escapeHtml(r.factordb_id)}" target="_blank" rel="noopener">${escapeHtml(r.factordb_id)}</a>`
        : "—";
      return `
        <tr>
          <th scope="row">${escapeHtml(r.target)}</th>
          <td data-label="Donanım" class="mono">${escapeHtml(r.arch)}</td>
          <td data-label="Net Süre" class="mono" style="font-weight:600;color:var(--accent-gpu);">${escapeHtml(r.wall)}</td>
          <td data-label="Çarpanlar" class="mono">${escapeHtml(r.factors)}</td>
          <td data-label="FactorDB">${fdbCell}</td>
          <td data-label="Durum"><span class="badge badge-pass">${SVG_PASS}${escapeHtml(r.status)}</span></td>
          <td data-label="Öne Çıkan Bulgular">${escapeHtml(r.highlight)}</td>
        </tr>`;
    }).join("");
  }

  const am = d.amdahl_model || {};
  if ($("jrn-amdahl-formula") && am.formula) {
    $("jrn-amdahl-formula").textContent = am.formula;
  }
  if ($("jrn-amdahl-rule") && am.no_double_count_rule) {
    const src = am.weights?.source ? ` (${am.weights.source})` : "";
    $("jrn-amdahl-rule").textContent = `${am.no_double_count_rule}${src}`;
  }
  if ($("jrn-amdahl-tbody")) {
    $("jrn-amdahl-tbody").innerHTML = (am.scenarios || []).map((s) => `
      <tr>
        <th scope="row">${escapeHtml(s.name)}</th>
        <td data-label="Ağırlıklar (P/E/LA)" class="mono">${escapeHtml(s.weights_str)}</td>
        <td data-label="s_opt3" class="mono">${escapeHtml(s.s_opt3)}</td>
        <td data-label="s_E" class="mono">${escapeHtml(s.s_e)}</td>
        <td data-label="s_reg" class="mono">${escapeHtml(s.s_reg)}</td>
        <td data-label="T_poly" class="mono">${s.t_poly}</td>
        <td data-label="S_sieve" class="mono">${s.s_sieve}×</td>
        <td data-label="T_yeni" class="mono">${s.t_new}</td>
        <td data-label="Maliyet Farkı" class="mono" style="font-weight:600;color:var(--status-pass);">${s.cost_delta_pct}%</td>
        <td data-label="Toplam Hız" class="mono" style="font-weight:600;color:var(--accent-gpu);">${s.speedup_x}×</td>
      </tr>`).join("");
  }

  renderPaper(d.paper);

  $("jrn-artifacts-tbody").innerHTML = (d.artifacts || []).map((a) => `
    <tr>
      <th scope="row" class="mono">${escapeHtml(a.name)}</th>
      <td data-label="Açıklama">${escapeHtml(a.desc)}</td>
      <td data-label="Boyut" class="mono">${a.size_kb} KB</td>
      <td data-label="Durum"><span class="badge ${a.exists ? "badge-pass" : "badge-fail"}">${a.exists ? `${SVG_PASS}Mevcut` : `${SVG_FAIL}Eksik`}</span></td>
    </tr>`).join("");
}

/* ---------------- Bootstrap ---------------- */
async function boot() {
  initTheme();
  initNavigation();
  initInspectorTabs();
  initJournalTabs();
  initDialog();
  initGuide();
  initMathView();
  initTelemetryLoop();
  initPolyActions();
  initQSampling();

  document.querySelectorAll(".sort-btn[data-sort]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.sort;
      if (state.sortKey === key) state.sortAsc = !state.sortAsc;
      else {
        state.sortKey = key;
        state.sortAsc = true;
      }
      renderLadderTable();
    });
  });

  $("refresh-ladder-btn").addEventListener("click", loadLadder);
  $("refresh-journal-btn").addEventListener("click", loadJournal);
  $("open-native-vram-btn").addEventListener("click", async () => {
    const h = await apiJson("/api/gpu/history");
    const lines = (h.bursts || []).map((b) => `${b.start} -> ${b.end} (${b.samples} örnek): peak=${b.peak_used_mb} MiB, min_free=${b.min_free_mb} MiB`);
    openDialog("Native Windows 1 Hz nvidia-smi.exe Patlamaları", lines.join("\n") || "Kayıt bulunamadı.");
  });
  $("params-filter").addEventListener("input", renderParamsTable);
  $("tier-select").addEventListener("change", rerenderCharts);

  window.addEventListener("resize", () => {
    renderVramStream($("vram-stream-canvas"), state.gpuSamples, 8151);
  });

  await Promise.all([loadLadder(), loadParams(), loadPolys(), pollJobs(), loadJournal()]);
  setInterval(() => {
    if (!document.hidden) pollJobs();
  }, 2500);
}

boot();
