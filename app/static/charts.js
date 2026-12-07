/* High-DPI scientific SVG & Canvas charts for GNFS GPU Lab */

let _colorProbe = null;
function cssVar(name, fallback) {
  if (!document.body) return fallback;
  if (!_colorProbe) {
    _colorProbe = document.createElement("span");
    _colorProbe.style.cssText = "position:absolute;visibility:hidden;pointer-events:none;";
    document.body.appendChild(_colorProbe);
  }
  _colorProbe.style.color = `var(${name})`;
  const resolved = getComputedStyle(_colorProbe).color;
  return resolved || fallback;
}

function createSvgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = text;
  return el;
}

export function renderLadderChart(svg, rungs, selectedBasamak, { onSelect, onHover, onLeave }) {
  svg.replaceChildren();
  if (!rungs || !rungs.length) {
    svg.appendChild(createSvgEl("text", { x: 460, y: 215, "text-anchor": "middle", fill: cssVar("--ink-secondary", "#93a3b8"), "font-size": 13 }, "Henüz merdiven verisi yok."));
    return;
  }

  const cInk = cssVar("--ink-primary", "#e8eef5");
  const cMuted = cssVar("--ink-secondary", "#93a3b8");
  const cGrid = cssVar("--border-hairline", "#253041");
  const cGpu = cssVar("--accent-gpu", "#38bdf8");
  const cCpu = cssVar("--accent-cpu", "#f59e0b");
  const cPass = cssVar("--status-pass", "#34d399");
  const cFail = cssVar("--status-fail", "#f87171");
  const cPanel = cssVar("--bg-panel", "#11161e");
  const cRecessed = cssVar("--bg-recessed", "#171e28");

  const W = 920;
  const H = 430;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const padL = 62;
  const padR = 26;
  const plotW = W - padL - padR;
  const n = rungs.length;
  const xAt = (i) => padL + (n === 1 ? plotW / 2 : (i * plotW) / (n - 1));

  // Track 1: Log throughput (ab/s)
  const tTop = 26;
  const tBot = 210;
  const minLog = -1; // 0.1 ab/s
  const maxLog = 2.4; // ~251 ab/s
  const yRate = (val) => {
    const lv = Math.log10(Math.max(val, 0.1));
    const ratio = (lv - minLog) / (maxLog - minLog);
    return tBot - Math.max(0, Math.min(1, ratio)) * (tBot - tTop);
  };

  svg.appendChild(createSvgEl("text", { x: padL, y: 15, fill: cMuted, "font-size": 11, "font-weight": 600 }, "Eleme Verimi (ab/s, log10 ölçek)"));

  for (const tick of [0.1, 1, 10, 100]) {
    const y = yRate(tick);
    svg.appendChild(createSvgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: cGrid, "stroke-width": 1, "stroke-dasharray": tick === 1 ? "none" : "3 3" }));
    svg.appendChild(createSvgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: cMuted, "font-size": 11, class: "mono" }, String(tick)));
  }

  // Track 2: VRAM (0 .. 10.4 GiB)
  const vTop = 258;
  const vBot = 390;
  const vMax = 10.4;
  const yVram = (gb) => vBot - (Math.max(0, Math.min(vMax, gb)) / vMax) * (vBot - vTop);

  svg.appendChild(createSvgEl("text", { x: padL, y: 242, fill: cMuted, "font-size": 11, "font-weight": 600 }, "Fiziksel RTX 5060 VRAM Profili (GiB)"));

  for (const gTick of [0, 4, 8]) {
    const y = yVram(gTick);
    svg.appendChild(createSvgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: cGrid, "stroke-width": 1 }));
    svg.appendChild(createSvgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: cMuted, "font-size": 11, class: "mono" }, `${gTick}G`));
  }

  // 7.96 GiB ceiling line (label placed on left open zone over c150-c190)
  const yCeil = yVram(7.96);
  svg.appendChild(createSvgEl("line", { x1: padL, y1: yCeil, x2: W - padR, y2: yCeil, stroke: cFail, "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
  svg.appendChild(createSvgEl("text", { x: padL + 6, y: yCeil - 6, "text-anchor": "start", fill: cFail, "font-size": 11, "font-weight": 600 }, "RTX 5060 Fiziksel Sınır: 7.96 GiB (8151 MiB)"));

  // Build GPU & CPU polylines
  const gpuPts = [];
  const cpuPts = [];
  rungs.forEach((r, i) => {
    const x = xAt(i);
    const gr = Number(r.gpu_unique_rels_s || 0);
    const cr = Number(r.cpu_unique_rels_s || 0);
    if (gr > 0) gpuPts.push(`${x.toFixed(1)},${yRate(gr).toFixed(1)}`);
    if (cr > 0) cpuPts.push(`${x.toFixed(1)},${yRate(cr).toFixed(1)}`);
  });

  if (cpuPts.length > 1) {
    svg.appendChild(createSvgEl("polyline", { points: cpuPts.join(" "), fill: "none", stroke: cCpu, "stroke-width": 2, "stroke-dasharray": "5 4" }));
  }
  if (gpuPts.length > 1) {
    svg.appendChild(createSvgEl("polyline", { points: gpuPts.join(" "), fill: "none", stroke: cGpu, "stroke-width": 2.4 }));
  }

  // Column nodes + VRAM bars
  const colW = Math.max(22, Math.min(44, plotW / Math.max(n, 1) * 0.72));
  rungs.forEach((r, i) => {
    const x = xAt(i);
    const isSel = r.basamak === selectedBasamak;
    const isFail = r.durum !== "PASS";
    const gr = Number(r.gpu_unique_rels_s || 0);
    const cr = Number(r.cpu_unique_rels_s || 0);
    const yr = r.yield_ratio ? Number(r.yield_ratio) : null;
    const gd = r.glas_detail || {};
    const nh = r.native_host || {};

    const gNode = createSvgEl("g", {
      class: "chart-node",
      tabindex: "0",
      role: "button",
      "aria-label": `${r.basamak} ${r.durum}${gr > 0 ? `, GPU ${gr.toFixed(2)} ab/s` : ""}`,
    });

    // Selection column backdrop
    gNode.appendChild(createSvgEl("rect", {
      x: x - colW / 2,
      y: tTop - 4,
      width: colW,
      height: vBot - tTop + 26,
      rx: 3,
      fill: isSel ? cGpu : "transparent",
      "fill-opacity": isSel ? "0.10" : "0",
      stroke: isSel ? cGpu : "transparent",
      "stroke-opacity": isSel ? "0.45" : "0",
    }));

    // Vertical guide
    gNode.appendChild(createSvgEl("line", { x1: x, y1: tTop, x2: x, y2: vBot, stroke: cGrid, "stroke-width": 0.75, "stroke-opacity": 0.55 }));

    // CPU point
    if (cr > 0) {
      const cy = yRate(cr);
      gNode.appendChild(createSvgEl("polygon", {
        points: `${x},${cy - 4.5} ${x + 4.5},${cy} ${x},${cy + 4.5} ${x - 4.5},${cy}`,
        fill: cCpu,
        stroke: cPanel,
        "stroke-width": 1,
      }));
    }

    // GPU point or FAIL marker
    if (gr > 0) {
      const gy = yRate(gr);
      gNode.appendChild(createSvgEl("circle", { cx: x, cy: gy, r: isSel ? 5.5 : 4.2, fill: cGpu, stroke: cPanel, "stroke-width": 1.5 }));
      if (r.basamak === "c190" && yr) {
        gNode.appendChild(createSvgEl("text", { x, y: gy - 10, "text-anchor": "middle", fill: cPass, "font-size": 10.5, "font-weight": 600 }, `${yr.toFixed(1)}×`));
      } else if (r.basamak === "c230") {
        gNode.appendChild(createSvgEl("text", { x: x - 4, y: gy - 10, "text-anchor": "middle", fill: cPass, "font-size": 10.5, "font-weight": 600 }, "RSA-768"));
      }
    } else if (isFail) {
      const fy = tBot - 12;
      gNode.appendChild(createSvgEl("circle", { cx: x, cy: fy, r: 5, fill: cFail, stroke: cPanel, "stroke-width": 1.5 }));
      gNode.appendChild(createSvgEl("text", { x, y: fy - 9, "text-anchor": "middle", fill: cFail, "font-size": 10, "font-weight": 600 }, r.basamak === "c195" ? "ovf" : "VRAM"));
    }

    // Bottom Track: VRAM bars (measured native peak OR c240 projected failure stack)
    const peakMb = nh.native_peak_used_mb || gd.vram_peak_mb || null;
    const slotGb = r.slot_need_gb ? Number(r.slot_need_gb) : (gd.slot_gb || null);
    const barW = Math.min(24, colW * 0.68);
    if (r.basamak === "c240") {
      // FB+context ~3.8 GiB + 5.00 GiB slot = 8.80 GiB
      const yFb = yVram(3.80);
      const yTot = yVram(8.80);
      gNode.appendChild(createSvgEl("rect", { x: x - barW / 2, y: yFb, width: barW, height: vBot - yFb, fill: cCpu, "fill-opacity": 0.75 }));
      gNode.appendChild(createSvgEl("rect", { x: x - barW / 2, y: yTot, width: barW, height: yFb - yTot, fill: cFail, "fill-opacity": 0.85 }));
      gNode.appendChild(createSvgEl("text", { x: x - 2, y: yTot - 5, "text-anchor": "end", fill: cFail, "font-size": 10.5, "font-weight": 600, class: "mono" }, "8.8G > 7.96G"));
    } else if (peakMb) {
      const peakGb = peakMb / 1024.0;
      const yPeak = yVram(peakGb);
      gNode.appendChild(createSvgEl("rect", { x: x - barW / 2, y: yPeak, width: barW, height: vBot - yPeak, fill: cGpu, "fill-opacity": 0.82 }));
      gNode.appendChild(createSvgEl("text", { x, y: yPeak - 4, "text-anchor": "middle", fill: cInk, "font-size": 10, class: "mono" }, `${peakGb.toFixed(1)}G`));
    } else if (slotGb) {
      const ySlot = yVram(slotGb);
      gNode.appendChild(createSvgEl("rect", { x: x - barW / 2, y: ySlot, width: barW, height: vBot - ySlot, fill: cRecessed, stroke: cMuted, "stroke-width": 1 }));
    }

    // X-axis label
    gNode.appendChild(createSvgEl("text", {
      x,
      y: vBot + 16,
      "text-anchor": "middle",
      fill: isFail ? cFail : (isSel ? cGpu : cMuted),
      "font-size": 11,
      "font-weight": isSel || isFail ? 700 : 500,
      class: "mono",
    }, r.basamak));

    const activate = () => onSelect && onSelect(r);
    gNode.addEventListener("click", activate);
    gNode.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activate();
      }
    });
    gNode.addEventListener("mouseenter", (ev) => onHover && onHover(r, ev));
    gNode.addEventListener("mousemove", (ev) => onHover && onHover(r, ev));
    gNode.addEventListener("focus", (ev) => onHover && onHover(r, ev));
    gNode.addEventListener("mouseleave", () => onLeave && onLeave());
    gNode.addEventListener("blur", () => onLeave && onLeave());

    svg.appendChild(gNode);
  });
}

export function renderVramStream(canvas, samples, totalMb = 8151) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.round(rect.width));
  const h = Math.max(96, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const cGrid = cssVar("--border-hairline", "#253041");
  const cGpu = cssVar("--accent-gpu", "#38bdf8");
  const cFail = cssVar("--status-fail", "#f87171");
  const cMuted = cssVar("--ink-secondary", "#93a3b8");

  // Grid lines (2, 4, 6, 8 GiB)
  ctx.strokeStyle = cGrid;
  ctx.lineWidth = 1;
  ctx.font = "600 11px monospace";
  for (const gb of [2, 4, 6, 8]) {
    const mb = gb * 1024;
    const y = h - (mb / totalMb) * (h - 14) - 6;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
    ctx.fillStyle = cMuted;
    ctx.fillText(`${gb}G`, 6, y - 3);
  }

  // 80% CUDA budget threshold line (~6520 MiB)
  const yBudget = h - ((totalMb * 0.8) / totalMb) * (h - 14) - 6;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = cFail;
  ctx.beginPath();
  ctx.moveTo(0, yBudget);
  ctx.lineTo(w, yBudget);
  ctx.stroke();
  ctx.restore();

  if (samples && samples.length > 0) {
    const maxPts = 60;
    const pts = samples.slice(-maxPts);
    const stepX = (w - 34) / Math.max(maxPts - 1, 1);
    const startX = w - 6 - (pts.length - 1) * stepX;

    ctx.beginPath();
    pts.forEach((s, idx) => {
      const x = startX + idx * stepX;
      const y = h - (Math.min(s.used_mb, totalMb) / totalMb) * (h - 14) - 6;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = cGpu;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Fill area with globalAlpha so rgb() CSS colors work cleanly
    const lastX = startX + (pts.length - 1) * stepX;
    ctx.lineTo(lastX, h - 6);
    ctx.lineTo(startX, h - 6);
    ctx.closePath();
    ctx.save();
    ctx.globalAlpha = 0.16;
    ctx.fillStyle = cGpu;
    ctx.fill();
    ctx.restore();

    const last = pts[pts.length - 1];
    const lastY = h - (Math.min(last.used_mb, totalMb) / totalMb) * (h - 14) - 6;
    ctx.beginPath();
    ctx.arc(lastX, lastY, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = cGpu;
    ctx.fill();
  }
  ctx.restore();
}

export function renderGpuFeasibilityChart(svg, paramsList, selectedTierGb = 8) {
  svg.replaceChildren();
  if (!paramsList || !paramsList.length) return;

  const cMuted = cssVar("--ink-secondary", "#93a3b8");
  const cGrid = cssVar("--border-hairline", "#253041");
  const cGpu = cssVar("--accent-gpu", "#38bdf8");
  const cCpu = cssVar("--accent-cpu", "#f59e0b");
  const cPass = cssVar("--status-pass", "#34d399");
  const cFail = cssVar("--status-fail", "#f87171");

  const W = 920;
  const H = 265;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const padL = 54;
  const padR = 24;
  const top = 22;
  const bot = 224;
  const maxGb = 90;
  const yAt = (gb) => bot - (Math.min(maxGb, gb) / maxGb) * (bot - top);

  for (const t of [8, 24, 48, 80]) {
    const y = yAt(t);
    const active = t === selectedTierGb;
    svg.appendChild(createSvgEl("line", {
      x1: padL, y1: y, x2: W - padR, y2: y,
      stroke: active ? cGpu : cGrid,
      "stroke-width": active ? 1.8 : 1,
      "stroke-dasharray": active ? "6 3" : "3 3",
    }));
    svg.appendChild(createSvgEl("text", { x: padL - 6, y: y + 4, "text-anchor": "end", fill: active ? cGpu : cMuted, "font-size": 11, class: "mono", "font-weight": active ? 700 : 400 }, `${t}G`));
  }

  const slotW = (W - padL - padR) / paramsList.length;
  const barW = Math.max(10, slotW * 0.64);
  paramsList.forEach((p, idx) => {
    const cx = padL + idx * slotW + slotW / 2;
    const x = cx - barW / 2;
    const fits = p.rec_gpu_gb <= selectedTierGb * 0.94;
    const yFb = yAt(p.est_fb_gb);
    const yTot = yAt(p.est_total_min_gb);
    svg.appendChild(createSvgEl("rect", { x, y: yFb, width: barW, height: bot - yFb, fill: cCpu, "fill-opacity": 0.78 }));
    svg.appendChild(createSvgEl("rect", { x, y: yTot, width: barW, height: yFb - yTot, fill: fits ? cPass : cFail, "fill-opacity": 0.85 }));
    svg.appendChild(createSvgEl("text", {
      x: cx,
      y: bot + 15,
      "text-anchor": "middle",
      fill: fits ? cMuted : cFail,
      "font-size": 10,
      class: "mono",
      transform: `rotate(-35 ${cx} ${bot + 15})`,
    }, p.csize));
  });
}
