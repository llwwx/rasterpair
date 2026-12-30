/* rasterpair static page: load files locally, pair, audit, and view both grids in map coordinates. */
(() => {
  "use strict";
  const RP = window.RasterPair, A = RP.A;
  const C = { image: "#0072B2", label: "#D55E00", overlap: "#009E73", ink: "#1A1A1A", panel: "#FAFAF7" };
  const CLASS_RGB = [[0, 0, 0], [213, 94, 0], [0, 158, 115], [230, 159, 0], [204, 121, 167], [86, 180, 233], [240, 228, 66]];
  const SIDECAR = new Set([".tfw", ".pgw", ".jgw", ".wld", ".img", ".dat", ".raw", ".bsq", ".prj", ".xml", ".aux"]);
  const $ = (s) => document.querySelector(s);
  let current = null, view = null, mode = "edges";
  let batchId = 0, viewId = 0, lastReport = null;
  function status(text) {
    $("#status").textContent = text;
    $("#status").hidden = !text;
  }

  async function startBatch(getList) {
    const id = ++batchId;
    ++viewId;
    lastReport = current = view = drag = null;
    for (const sel of ["#viewer", "#table", "#summary", "#export"]) $(sel).hidden = true;
    $("#issues").replaceChildren();
    status("Reading files…");
    try {
      const list = await getList();
      const files = new Map();
      for (const [name, blob] of list) {
        if (id !== batchId) return;
        const path = name.replace(/\\/g, "/");
        if (files.has(path)) throw new Error("Duplicate file path: " + path);
        files.set(path, await blob.arrayBuffer());
      }
      if (id === batchId) await analyse(files, id);
    } catch (e) {
      if (id === batchId) status("Input error: " + e.message);
    }
  }

  // ------------------------------------------------------------------------------- loading
  async function walk(entry, prefix, out) {
    if (entry.isFile) {
      const f = await new Promise((res, rej) => entry.file(res, rej));
      out.push([prefix + f.name, f]);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        for (const e of batch) await walk(e, prefix + entry.name + "/", out);
      }
    }
  }

  function loadDemo(key) {
    return startBatch(async () => {
      if (location.protocol === "file:") throw new Error("Serve space/ over local HTTP for bundled examples.");
      const man = await (await fetch("examples/manifest.json")).json();
      return Promise.all(man.cases[key].map(async (rel) => {
        const r = await fetch("examples/" + rel);
        if (!r.ok) throw new Error("Could not read " + rel);
        return [rel, await r.blob()];
      }));
    });
  }

  // ------------------------------------------------------------------------------- pairing + audit
  function role(path) {
    const p = "/" + path.toLowerCase();
    if (p.includes("/labels/") || p.includes("/label/") || p.includes("/masks/")) return "label";
    if (p.includes("/images/") || p.includes("/image/")) return "image";
    const toks = RP.base(p).split(/[^0-9a-z]+/);
    return toks.some((t) => ["label", "labels", "mask", "masks", "gt", "lbl", "ann"].includes(t)) ? "label" : "image";
  }

  const relRoot = (p, side) => {
    const parts = p.split("/"), k = parts.findIndex((x) => x.toLowerCase() === (side === "image" ? "images" : "labels"));
    return k >= 0 ? parts.slice(k + 1).join("/") : p;
  };

  async function analyse(files, id) {
    const rasters = [...files.keys()].filter((n) => RP.RASTER_EXT.includes(RP.ext(n)) && !SIDECAR.has(RP.ext(n))).sort();
    const side = { image: new Map(), label: new Map() };
    if (!rasters.length) throw new Error("No supported raster files found.");
    for (const n of rasters) {
      const kind = role(n), relative = relRoot(n, kind);
      if (side[kind].has(relative)) throw new Error("Duplicate relative path: " + relative);
      side[kind].set(relative, n);
    }
    const pairing = RP.pairFiles([...side.image.keys()], [...side.label.keys()]);
    const rows = [], opened = [];
    for (const [ri, rl] of pairing.pairs) {
      if (id !== batchId) return;
      const ip = side.image.get(ri), lp = side.label.get(rl);
      try {
        const img = RP.openRaster(ip, files), lbl = RP.openRaster(lp, files);
        rows.push({ img, lbl, rep: await RP.auditPair(img, lbl) });
        opened.push([img, RP.splitOf(ri)]);
      } catch (e) {
        rows.push({ error: { image: ip, label: lp, error: e.message } });
      }
    }
    const dupes = RP.geometricDuplicates(opened.map(([r]) => r), opened.map(([, s]) => s));
    if (id === batchId) render(rows, pairing, dupes);
  }

  // ------------------------------------------------------------------------------- tables
  const f3 = (v) => (v === undefined ? "–" : v.toFixed(3));
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

  function render(rows, pairing, dupes) {
    const tb = $("#table tbody");
    tb.innerHTML = "";
    const count = { PASS: 0, WARN: 0, FAIL: 0 };
    rows.forEach((r, k) => {
      const tr = document.createElement("tr");
      if (r.error) { tr.innerHTML = `<td><span class="chip FAIL">ERR</span></td><td colspan="6">${esc(r.error.image)} / ${esc(r.error.label)}: ${esc(r.error.error)}</td>`; tb.append(tr); return; }
      const m = r.rep.metrics, off = m.offset_px;
      count[r.rep.verdict]++;
      tr.innerHTML = `<td><span class="chip ${r.rep.verdict}">${r.rep.verdict}</span></td><td>${esc(RP.base(r.img.path))}</td>` +
        `<td>${esc(RP.base(r.lbl.path))}</td><td>${off ? off[0].toFixed(3) + ", " + off[1].toFixed(3) : "–"}</td>` +
        `<td>${f3(m.drift_max_px)}</td><td>${f3(m.valid_iou)}</td>` +
        `<td class="findings">${r.rep.findings.filter((f) => f.level !== "INFO").map((f) => esc(f.code + ": " + f.message)).join("<br>") || "–"}</td>`;
      tr.onclick = () => { tb.querySelectorAll("tr").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel"); show(r); };
      tb.append(tr);
    });
    $("#table").hidden = rows.length === 0;
    const cross = pairing.cross_split.concat(dupes);
    const pairs = rows.filter((r) => r.rep).map((r) => r.rep);
    const errors = rows.filter((r) => r.error).map((r) => r.error);
    const drifts = pairs.map((p) => p.metrics.drift_max_px).filter(Number.isFinite).sort((a, b) => a - b);
    const codes = Object.create(null);
    for (const pair of pairs) for (const finding of pair.findings) codes[finding.code] = (codes[finding.code] || 0) + 1;
    const { orphan_images, orphan_labels, collisions } = pairing;
    lastReport = {
      summary: {
        pairs: pairs.length, matched: rows.length, unreadable: errors.length, measured_drifts: drifts.length,
        drift_p50: drifts[Math.floor(drifts.length / 2)] ?? null, drift_max: drifts.at(-1) ?? null,
        verdicts: Object.fromEntries(Object.entries(count).filter(([, n]) => n > 0)), codes,
        orphan_images: orphan_images.length, orphan_labels: orphan_labels.length,
        collisions: collisions.length, cross_split: cross.length
      },
      pairs, errors, pairing: { orphan_images, orphan_labels, collisions, cross_split: cross }
    };
    $("#export").hidden = false;
    status(errors.length ? "Incomplete audit. Review unreadable pairs before using this report." : "");
    const stats = [[pairs.length, "audited"], [errors.length, "unreadable"], [count.PASS, "PASS"], [count.WARN, "WARN"], [count.FAIL, "FAIL"],
      [pairing.orphan_images.length + pairing.orphan_labels.length, "orphans"], [pairing.collisions.length, "collisions"], [cross.length, "cross-split"]];
    $("#summary").innerHTML = stats.map(([n, t]) => `<div class="stat"><b>${n}</b><span>${t}</span></div>`).join("");
    $("#summary").hidden = false;
    $("#issues").innerHTML = [
      ...pairing.orphan_images.map((p) => `<li><span class="chip WARN">WARN</span> orphan image (no label): ${esc(p)}</li>`),
      ...pairing.orphan_labels.map((p) => `<li><span class="chip WARN">WARN</span> orphan label (no image): ${esc(p)}</li>`),
      ...pairing.collisions.map((c) => `<li><span class="chip FAIL">FAIL</span> name collision <code>${esc(c.split || "-")}:${esc(c.stem)}</code> — ${c.images.length} images, ${c.labels.length} labels</li>`),
      ...cross.map((c) => `<li><span class="chip FAIL">FAIL</span> same tile in ${c.splits.join(" & ")} (${c.kind}${c.stem ? ": " + esc(c.stem) : ""})</li>`),
    ].join("");
    const first = rows.find((r) => !r.error && r.rep.verdict !== "PASS") || rows.find((r) => !r.error);
    if (first) { tb.querySelectorAll("tr")[rows.indexOf(first)].classList.add("sel"); show(first); }
  }

  // ------------------------------------------------------------------------------- viewer
  function percentile(arr, q) {
    const s = Array.from(arr).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
    return s.length ? s[Math.floor(q * (s.length - 1))] : 0;
  }

  async function rasterCanvas(r, isLabel) {
    const w = r.width, h = r.height, cv = document.createElement("canvas");
    cv.width = w; cv.height = h;
    const nb = Math.min(3, r.bands), bands = [];
    for (let b = 0; b < (isLabel ? 1 : nb); b++) bands.push(await RP.readBand(r, b));
    const ctx = cv.getContext("2d"), id = ctx.createImageData(w, h);
    if (!bands[0]) { ctx.fillStyle = isLabel ? C.label : C.image; ctx.globalAlpha = 0.15; ctx.fillRect(0, 0, w, h); return { cv, band0: null }; }
    const nd = r.nodata, isNd = (v) => nd !== null && (Number.isNaN(nd) ? Number.isNaN(v) : v === nd);
    const lo = [], hi = [];
    if (!isLabel) bands.forEach((rows) => { const flat = rows.flatMap((x) => Array.from(x).filter((_, k) => k % 7 === 0)); lo.push(percentile(flat, 0.02)); hi.push(percentile(flat, 0.98)); });
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const k = 4 * (y * w + x);
      if (isLabel) {
        const v = bands[0][y][x], c = CLASS_RGB[((v % CLASS_RGB.length) + CLASS_RGB.length) % CLASS_RGB.length];
        id.data.set([c[0], c[1], c[2], isNd(v) || v === 0 ? 0 : 255], k);
      } else {
        const vals = bands.map((rows) => rows[y][x]);
        const g = (b) => Math.max(0, Math.min(255, (255 * (vals[b] - lo[b])) / ((hi[b] - lo[b]) || 1)));
        id.data.set(nb >= 3 ? [g(0), g(1), g(2), 255] : [g(0), g(0), g(0), 255], k);
        if (bands.every((rows) => isNd(rows[y][x]))) id.data[k + 3] = 0;
      }
    }
    ctx.putImageData(id, 0, 0);
    return { cv, band0: bands[0] };
  }

  function edges(rows, isLabel) {
    const h = rows.length, w = rows[0].length, segs = [], diffs = [];
    if (!isLabel) {
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if (x + 1 < w) { const d = Math.abs(rows[y][x + 1] - rows[y][x]); if (d > 0) diffs.push(d); }
        if (y + 1 < h) { const d = Math.abs(rows[y + 1][x] - rows[y][x]); if (d > 0) diffs.push(d); }
      }
    }
    const thr = isLabel ? 0 : Math.max(percentile(diffs, 0.97), 0.25 * percentile(diffs, 0.999)); // same rule as svg.py
    const hit = (a, b) => (isLabel ? a !== b : Math.abs(a - b) > thr);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (x + 1 < w && hit(rows[y][x + 1], rows[y][x])) segs.push([x + 1, y, x + 1, y + 1]);
      if (y + 1 < h && hit(rows[y + 1][x], rows[y][x])) segs.push([x, y + 1, x + 1, y + 1]);
    }
    return segs;
  }

  const outline = (aff, spans) => {
    const polys = []; let L = [], R = [];
    spans.concat([null]).forEach((s, r) => {
      if (!s) { if (L.length) polys.push(L.concat(R.reverse())); L = []; R = []; return; }
      L.push(A.apply(aff, s[0], r), A.apply(aff, s[0], r + 1)); R.push(A.apply(aff, s[1] + 1, r), A.apply(aff, s[1] + 1, r + 1));
    });
    return polys;
  };

  function show(row) {
    const id = ++viewId;
    $("#viewer").hidden = true;
    prepareView(row, id).catch((e) => {
      if (id === viewId) status("Preview unavailable: " + e.message);
    });
  }

  async function prepareView(row, id) {
    const { img, lbl, rep } = row;
    const ia = img.affine || [1, 0, 0, 0, -1, 0], la = lbl.affine || [1, 0, 0, 0, -1, 0];
    const [ri, rl] = await Promise.all([rasterCanvas(img, false), rasterCanvas(lbl, true)]);
    const prepared = { img, lbl, rep, ia, la, ri, rl,
      ei: ri.band0 ? edges(ri.band0, false) : [], el: rl.band0 ? edges(rl.band0, true) : [],
      vi: outline(ia, await RP.validSpans(img)), vl: outline(la, await RP.validSpans(lbl)) };
    if (id !== viewId) return;
    current = prepared;
    const pts = [[0, 0], [1, 0], [0, 1], [1, 1]].flatMap(([x, y]) => [A.apply(ia, x * img.width, y * img.height), A.apply(la, x * lbl.width, y * lbl.height)]);
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]), cv = $("#main");
    const pad = 0.04 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    const s = Math.min(cv.width / (Math.max(...xs) - Math.min(...xs) + 2 * pad), cv.height / (Math.max(...ys) - Math.min(...ys) + 2 * pad));
    view = { s, x0: Math.min(...xs) - pad, y1: Math.max(...ys) + pad };
    $("#viewer").hidden = false;
    $("#vtitle").textContent = `${RP.base(img.path)}  ↔  ${RP.base(lbl.path)}`;
    const m = rep.metrics, facts = [["verdict", rep.verdict],
      ["origin offset", m.offset_px ? `${m.offset_px[0].toFixed(3)}, ${m.offset_px[1].toFixed(3)} px` : "–"],
      ["max corner drift", m.drift_max_px !== undefined ? m.drift_max_px.toFixed(3) + " px" : "–"],
      ["common valid IoU", f3(m.valid_iou)], ["CRS (EPSG)", `${img.crs} / ${lbl.crs}`],
      ["pixel anchor", `${img.raster_type} / ${lbl.raster_type}`], ["format", `${img.fmt} / ${lbl.fmt}`]];
    $("#facts").innerHTML = facts.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
    draw($("#main"), view);
    drawLoupe(null);
  }

  const V = (v) => [v.s, 0, -v.s * v.x0, 0, -v.s, v.s * v.y1];
  const setT = (ctx, m) => ctx.setTransform(m[0], m[3], m[1], m[4], m[2], m[5]);

  function polyPath(ctx, vm, polys) {
    ctx.beginPath();
    for (const p of polys) p.forEach((q, k) => { const [x, y] = A.apply(vm, q[0], q[1]); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  }

  function drawRaster(ctx, vm, aff, cv, alpha) {
    ctx.save();
    ctx.imageSmoothingEnabled = false; // nearest-neighbour display: each pixel is its own footprint
    ctx.globalAlpha = alpha;
    setT(ctx, A.mul(vm, aff));
    ctx.drawImage(cv, 0, 0);
    ctx.restore();
  }

  function drawSegs(ctx, vm, aff, segs, color, width, dash) {
    const m = A.mul(vm, aff);
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
    ctx.beginPath();
    for (const [i0, j0, i1, j1] of segs) { const p = A.apply(m, i0, j0), q = A.apply(m, i1, j1); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); }
    ctx.stroke();
    ctx.restore();
  }

  function draw(cv, v, grids) {
    const ctx = cv.getContext("2d"), c = current, vm = V(v);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = C.panel; ctx.fillRect(0, 0, cv.width, cv.height);
    if (!c) return;
    if (mode === "blend") {
      drawRaster(ctx, vm, c.ia, c.ri.cv, 1);
      drawRaster(ctx, vm, c.la, c.rl.cv, 0.45);
    } else if (mode === "checker") {
      const cell = 16 * Math.max(...A.pixelSize(c.ia)), inv = (x, y) => [x / v.s + v.x0, v.y1 - y / v.s];
      const [X0, Y1] = inv(0, 0), [X1, Y0] = inv(cv.width, cv.height);
      for (const parity of [0, 1]) {
        ctx.save(); ctx.beginPath();
        for (let gx = Math.floor(X0 / cell); gx <= Math.ceil(X1 / cell); gx++) for (let gy = Math.floor(Y0 / cell); gy <= Math.ceil(Y1 / cell); gy++) {
          if (((gx + gy) % 2 + 2) % 2 !== parity) continue;
          const [x, y] = A.apply(vm, gx * cell, (gy + 1) * cell);
          ctx.rect(x, y, cell * v.s, cell * v.s);
        }
        ctx.clip();
        if (parity === 0) drawRaster(ctx, vm, c.ia, c.ri.cv, 1);
        else { drawRaster(ctx, vm, c.la, c.rl.cv, 1); drawSegs(ctx, vm, c.la, c.el, C.label, 1, []); }
        ctx.restore();
      }
    } else {
      drawRaster(ctx, vm, c.ia, c.ri.cv, 0.35);
      drawSegs(ctx, vm, c.ia, c.ei, C.image, 0.8, []);
      drawSegs(ctx, vm, c.la, c.el, C.label, 1.2, []);
    }
    ctx.save(); // common valid area = label valid region clipped by image valid region
    polyPath(ctx, vm, c.vi); ctx.clip();
    polyPath(ctx, vm, c.vl); ctx.fillStyle = C.overlap; ctx.globalAlpha = 0.14; ctx.fill();
    ctx.restore();
    for (const [aff, r, col, dash] of [[c.ia, c.img, C.image, [6, 3]], [c.la, c.lbl, C.label, []]]) {
      const fp = [[0, 0], [r.width, 0], [r.width, r.height], [0, r.height]].map(([x, y]) => A.apply(aff, x, y));
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.setLineDash(dash); polyPath(ctx, vm, [fp]); ctx.closePath(); ctx.stroke(); ctx.restore();
    }
    if (grids) for (const [aff, col, dash, w] of [[c.ia, C.image, [3, 2], 0.9], [c.la, C.label, [], 1.2]]) {
      const inv = A.inv(aff), corners = [[0, 0], [cv.width, 0], [0, cv.height], [cv.width, cv.height]]
        .map(([x, y]) => A.apply(inv, x / v.s + v.x0, v.y1 - y / v.s));
      const is = corners.map((p) => p[0]), js = corners.map((p) => p[1]);
      const i0 = Math.floor(Math.min(...is)), i1 = Math.ceil(Math.max(...is)), j0 = Math.floor(Math.min(...js)), j1 = Math.ceil(Math.max(...js));
      if (i1 - i0 > 80 || j1 - j0 > 80) continue;
      const segs = [];
      for (let i = i0; i <= i1; i++) segs.push([i, j0, i, j1]);
      for (let j = j0; j <= j1; j++) segs.push([i0, j, i1, j]);
      drawSegs(ctx, vm, aff, segs, col, w, dash);
    }
  }

  function drawLoupe(evt) {
    const lp = $("#loupe");
    if (!current || !evt) { draw(lp, { s: 1, x0: 0, y1: 0 }); return; }
    const cv = $("#main"), rect = cv.getBoundingClientRect();
    const mx = ((evt.clientX - rect.left) * cv.width) / rect.width, my = ((evt.clientY - rect.top) * cv.height) / rect.height;
    const X = mx / view.s + view.x0, Y = view.y1 - my / view.s, s = view.s * 40;
    draw(lp, { s, x0: X - lp.width / 2 / s, y1: Y + lp.height / 2 / s }, true);
  }

  // ------------------------------------------------------------------------------- events
  const cvm = $("#main");
  let drag = null;
  cvm.addEventListener("mousedown", (e) => { drag = [e.clientX, e.clientY, view.x0, view.y1]; cvm.style.cursor = "grabbing"; });
  window.addEventListener("mouseup", () => { drag = null; cvm.style.cursor = "grab"; });
  cvm.addEventListener("mousemove", (e) => {
    if (drag && view) {
      const k = cvm.width / cvm.getBoundingClientRect().width;
      view.x0 = drag[2] - ((e.clientX - drag[0]) * k) / view.s; view.y1 = drag[3] + ((e.clientY - drag[1]) * k) / view.s;
      draw(cvm, view);
    }
    drawLoupe(e);
  });
  cvm.addEventListener("wheel", (e) => {
    if (!view) return;
    e.preventDefault();
    const r = cvm.getBoundingClientRect(), mx = ((e.clientX - r.left) * cvm.width) / r.width, my = ((e.clientY - r.top) * cvm.height) / r.height;
    const X = mx / view.s + view.x0, Y = view.y1 - my / view.s, f = e.deltaY < 0 ? 1.25 : 0.8;
    view.s *= f; view.x0 = X - mx / view.s; view.y1 = Y + my / view.s;
    draw(cvm, view); drawLoupe(e);
  }, { passive: false });
  document.querySelectorAll("input[name=mode]").forEach((el) => el.addEventListener("change", () => { mode = el.value; if (view) draw(cvm, view); }));
  document.querySelectorAll("button[data-demo]").forEach((b) => b.addEventListener("click", () => loadDemo(b.dataset.demo)));
  $("#more").addEventListener("change", (e) => e.target.value && loadDemo(e.target.value));
  $("#pick").addEventListener("change", (e) => {
    const files = [...e.target.files].map((f) => [f.webkitRelativePath || f.name, f]);
    e.target.value = "";
    if (files.length) startBatch(() => files);
  });
  $("#export").addEventListener("click", () => {
    if (!lastReport) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(lastReport, null, 2)], { type: "application/json" }));
    a.download = "rasterpair.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  const drop = $("#drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("hover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("hover"));
  drop.addEventListener("drop", async (e) => {
    e.preventDefault(); drop.classList.remove("hover");
    const entries = [...e.dataTransfer.items].map((it) => it.webkitGetAsEntry?.()).filter(Boolean);
    const flat = [...e.dataTransfer.files];
    await startBatch(async () => {
      if (!entries.length) return flat.map((f) => [f.name, f]);
      const out = [];
      for (const entry of entries) await walk(entry, "", out);
      return out;
    });
  });
  if (location.protocol !== "file:") fetch("examples/manifest.json").then((r) => r.json()).then((man) => {
    for (const k of Object.keys(man.cases)) $("#more").add(new Option(k, k));
  }).catch(() => {});
})();
