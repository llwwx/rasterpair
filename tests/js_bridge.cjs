// Node bridge for tests/test_space_js.py: run space/rasterpair-core.js on files from disk, print JSON.
// usage: node js_bridge.cjs request.json   with {"files": [...], "pairs": [[img, lbl], ...], "pairing": {"images": [...], "labels": [...]}}
"use strict";
const fs = require("fs");
const path = require("path");
const RP = require(path.join(__dirname, "..", "space", "rasterpair-core.js"));

const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

function loadDir(file, files) {
  const dir = path.dirname(file);
  for (const n of fs.readdirSync(dir)) {
    const p = path.join(dir, n).split(path.sep).join("/");
    if (!files.has(p) && fs.statSync(p).isFile()) files.set(p, toAB(fs.readFileSync(p)));
  }
}

(async () => {
  const req = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const files = new Map();
  const all = (req.files || []).concat(...(req.pairs || []));
  for (const f of all) loadDir(f, files);
  const out = { rasters: {}, reports: [], pairing: null };
  for (const f of req.files || []) {
    try {
      const r = RP.openRaster(f, files);
      const spans = await RP.validSpans(r);
      const { layout, ...fields } = r;
      out.rasters[f] = { fields, spans };
    } catch (e) {
      out.rasters[f] = { error: String(e.message) };
    }
  }
  for (const [i, l] of req.pairs || []) {
    out.reports.push(await RP.auditPair(RP.openRaster(i, files), RP.openRaster(l, files)));
  }
  if (req.pairing) out.pairing = RP.pairFiles(req.pairing.images, req.pairing.labels);
  process.stdout.write(JSON.stringify(out, (k, v) => (typeof v === "number" && Number.isNaN(v) ? "NaN" : v)));
})();
