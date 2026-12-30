/* rasterpair core in the browser: TIFF/BigTIFF (II/MM), GeoTIFF keys, world files, ENVI, PNG/JPEG,
 * corner-anchored affines, pair audit and batch pairing. Mirrors src/rasterpair (Python) output for output;
 * tests/test_space_js.py checks the equivalence through Node. No network, no dependencies. */
(function (root) {
  "use strict";
  const AREA = "area", POINT = "point";
  const RASTER_EXT = [".tif", ".tiff", ".gtif", ".png", ".jpg", ".jpeg", ".hdr"];
  const WORLD_EXT = { ".tif": ".tfw", ".tiff": ".tfw", ".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw" };
  const TIFF_TYPE = { 1: ["u", 1], 2: ["s", 1], 3: ["u", 2], 4: ["u", 4], 5: ["r", 8], 6: ["i", 1], 7: ["u", 1],
    8: ["i", 2], 9: ["i", 4], 10: ["sr", 8], 11: ["f", 4], 12: ["f", 8], 13: ["u", 4], 16: ["u", 8], 17: ["i", 8], 18: ["u", 8] };
  const META_TAGS = [256, 257, 258, 259, 277, 278, 284, 317, 322, 323, 339, 33550, 33922, 34264, 34735, 34736, 34737, 42113];
  const ENVI_TYPE = { 1: [8, 1], 2: [16, 2], 3: [32, 2], 4: [32, 3], 5: [64, 3], 12: [16, 1], 13: [32, 1] };
  const ROLE_TOKENS = new Set(["img", "image", "images", "rgb", "sat", "label", "labels", "lbl", "mask", "masks", "gt", "ann", "anno", "seg"]);
  const SPLITS = { train: "train", training: "train", val: "val", valid: "val", validation: "val", test: "test" };
  const RANK = { INFO: 0, PASS: 0, WARN: 1, FAIL: 2 };
  const THRESHOLDS = { drift_warn: 0.05, drift_fail: 0.25, valid_warn: 0.9, valid_fail: 0.5 };

  // ----------------------------------------------------------------------------------------- affine
  const A = {
    apply: (m, i, j) => [m[0] * i + m[1] * j + m[2], m[3] * i + m[4] * j + m[5]],
    mul: (s, o) => [s[0] * o[0] + s[1] * o[3], s[0] * o[1] + s[1] * o[4], s[0] * o[2] + s[1] * o[5] + s[2],
      s[3] * o[0] + s[4] * o[3], s[3] * o[1] + s[4] * o[4], s[3] * o[2] + s[4] * o[5] + s[5]],
    det: (m) => m[0] * m[4] - m[1] * m[3],
    inv: (m) => {
      const d = m[0] * m[4] - m[1] * m[3];
      if (d === 0 || !Number.isFinite(d)) throw new Error("singular affine transform");
      const ia = m[4] / d, ib = -m[1] / d, id = -m[3] / d, ie = m[0] / d;
      return [ia, ib, -(ia * m[2] + ib * m[5]), id, ie, -(id * m[2] + ie * m[5])];
    },
    // Subtract origins in map space before applying the inverse linear part.
    mappingFrom: (m, o) => A.mul(A.inv([m[0], m[1], 0, m[3], m[4], 0]),
      [o[0], o[1], o[2] - m[2], o[3], o[4], o[5] - m[5]]),
    pixelSize: (m) => [Math.hypot(m[0], m[3]), Math.hypot(m[1], m[4])],
  };
  const HALF = [1, 0, -0.5, 0, 1, -0.5];
  const normalize = (raw, rt) => (raw === null ? null : rt === POINT ? A.mul(raw, HALF) : raw);

  class TiffError extends Error {}

  // ----------------------------------------------------------------------------------------- helpers
  const ext = (n) => { const k = n.lastIndexOf("."); return k < 0 ? "" : n.slice(k).toLowerCase(); };
  const base = (n) => n.replace(/\\/g, "/").split("/").pop();
  const stemPath = (n) => { const k = n.lastIndexOf("."); return k < 0 ? n : n.slice(0, k); };
  const latin1 = (u8) => { let s = ""; for (let k = 0; k < u8.length; k++) s += String.fromCharCode(u8[k]); return s; };
  const pyNum = (txt) => { const t = String(txt).trim(); if (!/^[+-]?(\d+\.?\d*(e[+-]?\d+)?|\.\d+(e[+-]?\d+)?|inf(inity)?|nan)$/i.test(t)) return null;
    if (/^[+-]?nan$/i.test(t)) return NaN; if (/inf/i.test(t)) return t[0] === "-" ? -Infinity : Infinity; return Number(t); };

  function readScalar(dv, off, kind, size, le) {
    if (kind === "u") return size === 1 ? dv.getUint8(off) : size === 2 ? dv.getUint16(off, le) : size === 4 ? dv.getUint32(off, le) : Number(dv.getBigUint64(off, le));
    if (kind === "i") return size === 1 ? dv.getInt8(off) : size === 2 ? dv.getInt16(off, le) : size === 4 ? dv.getInt32(off, le) : Number(dv.getBigInt64(off, le));
    return size === 4 ? dv.getFloat32(off, le) : dv.getFloat64(off, le);
  }

  // ----------------------------------------------------------------------------------------- TIFF
  function tiffIfd(buf) {
    const dv = new DataView(buf), size = buf.byteLength;
    if (size < 8) throw new TiffError("file too short for a TIFF header");
    const m = String.fromCharCode(dv.getUint8(0), dv.getUint8(1));
    if (m !== "II" && m !== "MM") throw new TiffError("not a TIFF (bad byte-order mark)");
    const le = m === "II", version = dv.getUint16(2, le);
    if (version !== 42 && version !== 43) throw new TiffError(`unknown TIFF version ${version}`);
    const big = version === 43;
    let ifd;
    if (big) {
      if (size < 16) throw new TiffError("truncated BigTIFF header");
      if (dv.getUint16(4, le) !== 8) throw new TiffError("unsupported BigTIFF offset size");
      ifd = Number(dv.getBigUint64(8, le));
    } else ifd = dv.getUint32(4, le);
    if (ifd <= 0 || ifd >= size) throw new TiffError("IFD offset outside file");
    const csize = big ? 8 : 2, esize = big ? 20 : 12, inline = big ? 8 : 4;
    if (ifd + csize > size) throw new TiffError("truncated IFD outside file");
    const n = big ? Number(dv.getBigUint64(ifd, le)) : dv.getUint16(ifd, le);
    if (ifd + csize + n * esize > size) throw new TiffError("truncated IFD");
    const entries = {};
    for (let k = 0; k < n; k++) {
      const p = ifd + csize + k * esize;
      const tag = dv.getUint16(p, le), typ = dv.getUint16(p + 2, le);
      const count = big ? Number(dv.getBigUint64(p + 4, le)) : dv.getUint32(p + 4, le);
      if (!(typ in TIFF_TYPE)) continue;
      const nbytes = TIFF_TYPE[typ][1] * count, vpos = p + esize - inline;
      let off = vpos;
      if (nbytes > inline) {
        off = big ? Number(dv.getBigUint64(vpos, le)) : dv.getUint32(vpos, le);
        if (off + nbytes > size) throw new TiffError(`tag ${tag} points outside file`);
      }
      entries[tag] = { typ, count, off };
    }
    return { dv, le, big, entries };
  }

  function tagValues(t, tag) {
    const e = t.entries[tag];
    if (!e) return null;
    if (!e.count) throw new TiffError(`empty TIFF tag ${tag}`);
    const [kind, sz] = TIFF_TYPE[e.typ];
    if (kind === "s") {
      const u8 = new Uint8Array(t.dv.buffer, e.off, e.count);
      const z = u8.indexOf(0);
      return [latin1(z < 0 ? u8 : u8.subarray(0, z))];
    }
    const out = [];
    if (kind === "r" || kind === "sr") {
      for (let k = 0; k < e.count; k++) {
        const a = kind === "r" ? t.dv.getUint32(e.off + 8 * k, t.le) : t.dv.getInt32(e.off + 8 * k, t.le);
        const b = kind === "r" ? t.dv.getUint32(e.off + 8 * k + 4, t.le) : t.dv.getInt32(e.off + 8 * k + 4, t.le);
        out.push(b ? a / b : 0);
      }
      return out;
    }
    for (let k = 0; k < e.count; k++) out.push(readScalar(t.dv, e.off + k * sz, kind, sz, t.le));
    return out;
  }

  function geokeys(tv) {
    const d = tv[34735];
    if (!d || d.length < 4) return {};
    const doubles = tv[34736] || [], ascii = (tv[34737] || [""])[0], out = {};
    if (!d.every((x) => Number.isInteger(x) && x >= 0) || typeof ascii !== "string") throw new TiffError("invalid GeoKey directory");
    for (let k = 0; k < d[3]; k++) {
      const b = 4 + 4 * k;
      if (b + 3 >= d.length) break;
      const [key, loc, count, val] = d.slice(b, b + 4);
      if (loc === 0) out[key] = val;
      else if (loc === 34736) out[key] = count > 1 ? doubles.slice(val, val + count) : val < doubles.length ? doubles[val] : null;
      else if (loc === 34737) out[key] = ascii.slice(val, val + count).replace(/\|+$/, "");
      else if (loc === 34735) out[key] = d.slice(val, val + count);
    }
    return out;
  }

  function sameAffine(p, q) {
    return p.every((x, k) => Math.abs(x - q[k]) <= 1e-9 * Math.max(1, Math.abs(x), Math.abs(q[k])));
  }

  function openTiff(name, buf, world) {
    const t = tiffIfd(buf), tv = {};
    for (const tag of META_TAGS) if (t.entries[tag]) tv[tag] = tagValues(t, tag);
    if (!tv[256] || !tv[257]) throw new TiffError("missing ImageWidth/ImageLength");
    const first = (tag, d) => {
      const value = (tv[tag] || [d])[0];
      if (!Number.isInteger(value)) throw new TiffError(`TIFF tag ${tag} must be an integer`);
      return value;
    };
    const w = first(256, 0), h = first(257, 0), spp = first(277, 1), bits = first(258, 1), sfmt = first(339, 1);
    if (Math.min(w, h, spp, bits) < 1) throw new TiffError("TIFF dimensions, samples and bits must be positive");
    const notes = [];
    let raw = null;
    const tp = tv[33922], sc = tv[33550], mt = tv[34264];
    if ([tp, sc, mt].some((values) => values && !values.every(Number.isFinite))) throw new TiffError("invalid GeoTIFF coordinates");
    if (mt && mt.length >= 16) raw = [mt[0], mt[1], mt[3], mt[4], mt[5], mt[7]];
    else if (tp && sc) {
      if (tp.length < 6 || sc.length < 2) throw new TiffError("incomplete GeoTIFF tiepoint or pixel scale");
      if (tp.length > 6) notes.push("multiple tiepoints (GCPs): first tiepoint used");
      raw = [sc[0], 0, tp[3] - tp[0] * sc[0], 0, -sc[1], tp[4] + tp[1] * sc[1]];
    } else if (tp && tp.length >= 6) notes.push("tiepoints without ModelPixelScale: no affine");
    const keys = geokeys(tv);
    const rtc = keys[1025];
    let rt = typeof rtc === "number" ? ({ 1: AREA, 2: POINT }[rtc] || null) : null;
    if (rt === null) {
      rt = raw !== null ? AREA : null;
      if (raw !== null) notes.push("GTRasterTypeGeoKey absent: PixelIsArea assumed");
    }
    let source = raw !== null ? "geotiff" : "none";
    if (world) {
      if (raw === null) { raw = world; rt = POINT; source = "worldfile"; }
      else if (!sameAffine(normalize(raw, rt), normalize(world, POINT))) notes.push("world file disagrees with internal GeoTIFF tags (internal tags used)");
    }
    let nodata = null;
    if (tv[42113]) nodata = pyNum(tv[42113][0]);
    let crs = null;
    for (const v of [keys[3072], keys[2048]]) if (Number.isInteger(v) && v > 0 && v < 32767) { crs = v; break; }
    const tiled = 324 in t.entries, tile = [first(322, 0), first(323, 0)], rps = first(278, h);
    if (tiled ? Math.min(...tile) < 1 : rps < 1) throw new TiffError("invalid tile size or rows per strip");
    return { path: name, fmt: t.big ? "bigtiff" : "tiff", width: w, height: h, bands: spp,
      dtype: ({ 1: "u", 2: "i", 3: "f" }[sfmt] || "u") + bits, crs, raster_type: rt, raw_affine: raw, affine: normalize(raw, rt),
      nodata, georef_source: source, notes,
      layout: { kind: "tiff", t, bits, sfmt, spp, compression: first(259, 1), predictor: first(317, 1), planar: first(284, 1),
        tiled, tile, rps } };
  }

  // ----------------------------------------------------------------------------------------- others
  function parseWorld(text) {
    const v = text.split(/\s+/).filter((s) => s.length).map(Number);
    if (v.length !== 6 || !v.every(Number.isFinite)) throw new Error("world file must contain exactly 6 finite numbers");
    return [v[0], v[2], v[4], v[1], v[3], v[5]];
  }

  function pngJpegSize(name, buf) {
    const u8 = new Uint8Array(buf), dv = new DataView(buf);
    if (ext(name) === ".png") {
      const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
      if (u8.length < 26 || !sig.every((b, k) => u8[k] === b) || latin1(u8.subarray(12, 16)) !== "IHDR") throw new Error("not a PNG");
      return [dv.getUint32(16), dv.getUint32(20), { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[u8[25]] || 1, u8[24]];
    }
    if (u8[0] !== 0xff || u8[1] !== 0xd8) throw new Error("not a JPEG");
    let pos = 2;
    const sof = new Set([0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf]);
    while (pos + 4 <= u8.length) {
      if (u8[pos] !== 0xff) { pos += 1; continue; }
      const mk = u8[pos + 1];
      if (mk === 0xd8 || mk === 0x01 || (mk >= 0xd0 && mk <= 0xd7)) { pos += 2; continue; }
      if (sof.has(mk)) return [dv.getUint16(pos + 7), dv.getUint16(pos + 5), u8[pos + 9], u8[pos + 4]];
      pos += 2 + dv.getUint16(pos + 2);
    }
    throw new Error("no SOF marker in JPEG");
  }

  function enviAffine(mi) {
    const proj = mi[0].trim().toLowerCase();
    const [rx, ry, ex, ny, px, py] = mi.slice(1, 7).map(pyNum);
    let rot = 0;
    for (const x of mi.slice(7)) if (x.trim().toLowerCase().startsWith("rotation=")) { rot = pyNum(x.split("=")[1]); break; }
    if (![rx, ry, ex, ny, px, py, rot].every(Number.isFinite)) throw new Error("non-finite ENVI map info");
    let epsg = null;
    if (proj === "utm" && mi.length >= 9) {
      const datum = mi.length > 9 ? mi[9].trim().toLowerCase().replace(/ /g, "") : "wgs-84";
      if (datum === "wgs-84" || datum === "wgs84") {
        const zone = pyNum(mi[7]);
        if (!Number.isFinite(zone)) throw new Error("invalid ENVI UTM zone");
        epsg = (mi[8].trim().toLowerCase().startsWith("n") ? 32600 : 32700) + Math.trunc(zone);
      }
    } else if (proj.startsWith("geographic")) epsg = 4326;
    const ct = Math.cos((rot * Math.PI) / 180), st = Math.sin((rot * Math.PI) / 180);
    const a = px * ct, b = py * st, d = px * st, e = -py * ct, i0 = rx - 1, j0 = ry - 1;
    return [[a, b, ex - (a * i0 + b * j0), d, e, ny - (d * i0 + e * j0)], epsg];
  }

  function openEnvi(name, text, data) {
    if (!text.trimStart().toUpperCase().startsWith("ENVI")) throw new Error("not an ENVI header");
    const fld = {};
    for (const m of text.matchAll(/^\s*([A-Za-z][^=\n]*?)\s*=\s*(\{[^}]*\}|[^\n]*)/gm)) fld[m[1].trim().toLowerCase()] = m[2].trim();
    for (const key of ["samples", "lines", "bands"]) {
      const value = fld[key] ?? (key === "bands" ? "1" : "");
      if (!/^\+?[0-9]+$/.test(value) || !Number.isSafeInteger(Number(value)) || Number(value) < 1)
        throw new Error(`ENVI ${key} must be a positive safe integer`);
    }
    let raw = null, crs = null;
    if (fld["map info"]) [raw, crs] = enviAffine(fld["map info"].replace(/^\{|\}$/g, "").split(",").map((s) => s.trim()));
    const [bits, sfmt] = ENVI_TYPE[Number(fld["data type"] || "1")] || [8, 1];
    const nod = fld["data ignore value"];
    return { path: name, fmt: "envi", width: Number(fld.samples), height: Number(fld.lines), bands: Number(fld.bands || "1"),
      dtype: { 1: "u", 2: "i", 3: "f" }[sfmt] + bits, crs, raster_type: raw ? AREA : null, raw_affine: raw, affine: raw,
      nodata: nod ? pyNum(nod) : null, georef_source: raw ? "envi" : "none", notes: [],
      layout: { kind: "envi", data, le: (fld["byte order"] || "0").trim() !== "1", bits, sfmt,
        interleave: (fld.interleave || "bsq").toLowerCase(), offset: Number(fld["header offset"] || "0") } };
  }

  function worldFor(name, files) {
    const e = ext(name), s = stemPath(name), cands = [];
    if (e in WORLD_EXT) cands.push(s + WORLD_EXT[e]);
    if (e.length === 4) cands.push(s + e.slice(0, 2) + e[3] + "w");
    cands.push(s + ".wld");
    for (const c of cands) for (const cc of [c, stemPath(c) + ext(c).toUpperCase()]) if (files.has(cc)) return cc;
    return null;
  }

  /** files: Map(name -> ArrayBuffer). Returns a raster record mirroring rasterpair.GeoRaster. */
  function openRaster(name, files) {
    const e = ext(name), buf = files.get(name);
    if (e === ".hdr") {
      const s = stemPath(name);
      const data = [s, s + ".img", s + ".dat", s + ".bsq", s + ".raw"].find((c) => c !== name && files.has(c));
      return openEnvi(name, latin1(new Uint8Array(buf)), data ? files.get(data) : null);
    }
    const wf = worldFor(name, files);
    const world = wf ? parseWorld(latin1(new Uint8Array(files.get(wf)))) : null;
    if (e === ".png" || e === ".jpg" || e === ".jpeg") {
      const [w, h, b, depth] = pngJpegSize(name, buf);
      if (!(Math.min(w, h, b, depth) > 0)) throw new Error("image dimensions, bands and depth must be positive");
      return { path: name, fmt: e.slice(1), width: w, height: h, bands: b, dtype: "u" + depth, crs: null,
        raster_type: world ? POINT : null, raw_affine: world, affine: normalize(world, POINT), nodata: null,
        georef_source: world ? "worldfile" : "none", notes: [], layout: {} };
    }
    return openTiff(name, buf, world);
  }

  // ----------------------------------------------------------------------------------------- pixels
  async function inflate(u8) {
    if (typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("deflate");
      const out = await new Response(new Blob([u8]).stream().pipeThrough(ds)).arrayBuffer();
      return new Uint8Array(out);
    }
    return new Uint8Array(require("zlib").inflateSync(u8));
  }

  const ARR = { "8,1": Uint8Array, "8,2": Int8Array, "16,1": Uint16Array, "16,2": Int16Array, "32,1": Uint32Array,
    "32,2": Int32Array, "32,3": Float32Array, "64,3": Float64Array, "64,1": Float64Array, "64,2": Float64Array };

  function toTyped(u8, off, n, L, le) {
    const T = ARR[L.bits + "," + L.sfmt];
    if (!T) throw new TiffError(`unsupported sample type bits=${L.bits} format=${L.sfmt}`);
    const out = new T(n), dv = new DataView(u8.buffer, u8.byteOffset), sz = L.bits / 8;
    const kind = L.sfmt === 3 ? "f" : L.sfmt === 2 ? "i" : "u";
    if (off + n * sz > u8.length) throw new TiffError("truncated pixel chunk");
    for (let k = 0; k < n; k++) out[k] = readScalar(dv, off + k * sz, kind, sz, le);
    return out;
  }

  /** Rows (typed arrays) of all samples (pixel-interleaved) or of one plane. */
  async function rows(r, plane) {
    const L = r.layout, w = r.width, h = r.height, out = [];
    if (L.kind === "envi") {
      const u8 = new Uint8Array(L.data), sz = L.bits / 8, nb = r.bands;
      for (let y = 0; y < h; y++) {
        if (L.interleave === "bip") out.push(toTyped(u8, L.offset + y * w * nb * sz, w * nb, L, L.le));
        else out.push(toTyped(u8, L.offset + (L.interleave === "bsq" ? plane * h + y : y * nb + plane) * w * sz, w, L, L.le));
      }
      return out;
    }
    const t = L.t, spp = L.planar === 1 ? L.spp : 1, sz = L.bits / 8;
    const offs = tagValues(t, L.tiled ? 324 : 273) || [], cnts = tagValues(t, L.tiled ? 325 : 279) || [];
    const chunk = async (k) => {
      if (k >= offs.length || k >= cnts.length) throw new TiffError("missing strip/tile offsets");
      if (offs[k] + cnts[k] > t.dv.buffer.byteLength) throw new TiffError("pixel chunk outside file");
      let u = new Uint8Array(t.dv.buffer, offs[k], cnts[k]);
      if (L.compression === 8 || L.compression === 32946) u = await inflate(u);
      else if (L.compression !== 1) throw new TiffError(`unsupported compression ${L.compression}`);
      return u;
    };
    const finish = (u, off, width) => {
      const row = toTyped(u, off, width * spp, L, t.le);
      if (L.predictor === 2) for (let k = spp; k < row.length; k++) row[k] = row[k] + row[k - spp]; // typed arrays wrap
      return row;
    };
    if (L.tiled) {
      const [tw, th] = L.tile, tx = Math.ceil(w / tw), ty = Math.ceil(h / th), first = L.planar === 2 ? plane * tx * ty : 0;
      for (let tr = 0; tr < ty; tr++) {
        const tiles = [];
        for (let c = 0; c < tx; c++) tiles.push(await chunk(first + tr * tx + c));
        for (let rr = 0; rr < Math.min(th, h - tr * th); rr++) {
          const row = new (ARR[L.bits + "," + L.sfmt])(tx * tw * spp);
          tiles.forEach((u, c) => row.set(finish(u, rr * tw * spp * sz, tw), c * tw * spp));
          out.push(row.slice(0, w * spp));
        }
      }
    } else {
      const rps = L.rps, ns = Math.ceil(h / rps), first = L.planar === 2 ? plane * ns : 0;
      for (let s = 0; s < ns; s++) {
        const u = await chunk(first + s);
        for (let rr = 0; rr < Math.min(rps, h - s * rps); rr++) out.push(finish(u, rr * w * spp * sz, w));
      }
    }
    return out;
  }

  async function readBand(r, band) {
    const L = r.layout;
    if ((L.kind !== "tiff" && L.kind !== "envi") || (L.kind === "envi" && !L.data)) return null;
    const pick = (rs, n) => rs.map((row) => row.filter((_, k) => k % n === band));
    if (L.kind === "envi") return L.interleave === "bip" ? pick(await rows(r, 0), r.bands) : rows(r, band);
    return L.planar === 2 ? rows(r, band) : pick(await rows(r, 0), r.bands);
  }

  async function validSpans(r) {
    const L = r.layout, w = r.width, full = () => Array.from({ length: r.height }, () => [0, w - 1]);
    if (r.nodata === null || (L.kind !== "tiff" && L.kind !== "envi") || (L.kind === "envi" && !L.data)) return full();
    if (!ARR[L.bits + "," + L.sfmt]) throw new TiffError(`unsupported sample type bits=${L.bits} format=${L.sfmt}`);
    const nd = r.nodata, isNaN_ = Number.isNaN(nd);
    const inter = (L.kind === "tiff" && L.planar === 1) || (L.kind === "envi" && L.interleave === "bip");
    const groups = inter ? 1 : r.bands, per = inter ? r.bands : 1;
    const isNd = (v) => (isNaN_ ? Number.isNaN(v) : v === nd);
    const streams = [];
    for (let g = 0; g < groups; g++) streams.push(await rows(r, g));
    const out = [];
    for (let y = 0; y < r.height; y++) {
      let lo = Infinity, hi = -1;
      for (const st of streams) {
        const row = st[y];
        const valid = (x) => { for (let s = 0; s < per; s++) if (!isNd(row[x * per + s])) return true; return false; };
        let a = 0;
        while (a < w && !valid(a)) a++;
        if (a >= w) continue;
        let b = w - 1;
        while (!valid(b)) b--;
        lo = Math.min(lo, a); hi = Math.max(hi, b);
      }
      out.push(hi < 0 ? null : [lo, hi]);
    }
    return out;
  }

  // ----------------------------------------------------------------------------------------- audit
  const fx = (v, n) => (v < 0 || Object.is(v, -0) ? "-" + (-v).toFixed(n) : v.toFixed(n));
  const fs = (v, n) => (v < 0 || Object.is(v, -0) ? "-" : "+") + Math.abs(v).toFixed(n);
  const CORNERS = [[0, 0], [1, 0], [0, 1], [1, 1]];
  const cornerDrifts = (m, w, h) => CORNERS.map(([x, y]) => { const p = A.apply(m, x * w, y * h); return [p[0] - x * w, p[1] - y * h]; });

  function diagnose(m, img, lbl) {
    const [sx, sy] = A.pixelSize(m), rot = (Math.atan2(m[3], m[0]) * 180) / Math.PI, causes = [];
    if (A.det(m) < 0) causes.push("axis flip");
    if (Math.abs(sx - 1) > 1e-9 || Math.abs(sy - 1) > 1e-9) causes.push(`scale ${fx(sx, 5)}x${fx(sy, 5)}`);
    if (Math.abs(rot) > 1e-7 && A.det(m) > 0) causes.push(`rotation ${fx(rot, 4)} deg`);
    if (Math.abs(m[2]) > 1e-9 || Math.abs(m[5]) > 1e-9) causes.push(`origin offset (${fs(m[2], 3)}, ${fs(m[5], 3)}) px`);
    const ts = new Set([img.raster_type, lbl.raster_type]);
    if (ts.size === 2 && ts.has(AREA) && ts.has(POINT)) causes.push(`anchor ${img.raster_type}/${lbl.raster_type}`);
    return causes.join(", ") || "sub-tolerance residual";
  }

  function clip(poly, x0, x1, y0, y1) {
    for (const [axis, bound, ge] of [[0, x0, true], [0, x1, false], [1, y0, true], [1, y1, false]]) {
      const out = [];
      for (let k = 0; k < poly.length; k++) {
        const cur = poly[k], prev = poly[(k - 1 + poly.length) % poly.length];
        const ci = ge ? cur[axis] >= bound : cur[axis] <= bound, pi = ge ? prev[axis] >= bound : prev[axis] <= bound;
        if (ci !== pi) {
          const t = (bound - prev[axis]) / (cur[axis] - prev[axis]);
          const q = [prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])];
          out.push(axis === 0 ? [bound, q[1]] : [q[0], bound]);
        }
        if (ci) out.push(cur);
      }
      poly = out;
      if (!poly.length) break;
    }
    return poly;
  }

  function area(p) {
    let s = 0;
    for (let k = 0; k < p.length; k++) { const q = p[(k + 1) % p.length]; s += p[k][0] * q[1] - q[0] * p[k][1]; }
    return Math.abs(s) / 2;
  }

  function intersectValid(aa, sa, ab, sb) {
    const toB = A.mappingFrom(ab, aa);
    let total = 0;
    sa.forEach((s, r) => {
      if (!s) return;
      const piece = [A.apply(toB, s[0], r), A.apply(toB, s[1] + 1, r), A.apply(toB, s[1] + 1, r + 1), A.apply(toB, s[0], r + 1)];
      const ys = piece.map((p) => p[1]);
      for (let rb = Math.max(0, Math.floor(Math.min(...ys))); rb < Math.min(sb.length, Math.ceil(Math.max(...ys))); rb++) {
        const q = sb[rb];
        if (!q) continue;
        const c = clip(piece, q[0], q[1] + 1, rb, rb + 1);
        if (c.length >= 3) total += area(c);
      }
    });
    return total * Math.abs(A.det(ab));
  }

  async function auditPair(img, lbl, th = THRESHOLDS) {
    const rep = { image: img.path, label: lbl.path, verdict: "PASS", findings: [], metrics: {} };
    const add = (code, level, message) => { rep.findings.push({ code, level, message }); if (RANK[level] > RANK[rep.verdict]) rep.verdict = level; };
    const m = rep.metrics;
    Object.assign(m, { image_shape: [img.height, img.width], label_shape: [lbl.height, lbl.width], crs: [img.crs, lbl.crs],
      raster_type: [img.raster_type, lbl.raster_type] });
    for (const [side, r] of [["image", img], ["label", lbl]]) for (const n of r.notes) if (n.includes("world file disagrees")) add("SRC", "WARN", `${side}: ${n}`);
    if (img.width !== lbl.width || img.height !== lbl.height)
      add("SHAPE", "FAIL", `shape differs: image ${img.height}x${img.width} vs label ${lbl.height}x${lbl.width}`);
    if (!img.affine || !lbl.affine) {
      const which = [["image", img], ["label", lbl]].filter(([, r]) => !r.affine).map(([n]) => n);
      add("NOGEO", "WARN", `no georeferencing on ${which.join(" and ")}: geometry checks skipped`);
      return rep;
    }
    if (img.crs !== null && lbl.crs !== null && img.crs !== lbl.crs) add("CRS", "FAIL", `CRS differs: EPSG:${img.crs} vs EPSG:${lbl.crs}`);
    else if (img.crs === null || lbl.crs === null) add("CRS", "INFO", "CRS unknown on at least one side (not verifiable)");
    const M = A.mappingFrom(img.affine, lbl.affine);
    const drifts = cornerDrifts(M, lbl.width, lbl.height);
    const dmax = Math.max(...drifts.concat(cornerDrifts(A.mappingFrom(lbl.affine, img.affine), img.width, img.height)).map(([x, y]) => Math.max(Math.abs(x), Math.abs(y))));
    const [sx, sy] = A.pixelSize(M);
    Object.assign(m, { offset_px: [M[2], M[5]], corner_drift_px: drifts, drift_max_px: dmax, scale: [sx, sy],
      rotation_deg: (Math.atan2(M[3], M[0]) * 180) / Math.PI, flip: A.det(M) < 0 });
    if (dmax >= th.drift_warn) add("DRIFT", dmax >= th.drift_fail ? "FAIL" : "WARN", `max corner drift ${fx(dmax, 3)} px (${diagnose(M, img, lbl)})`);
    if (img.crs === null || lbl.crs === null || img.crs === lbl.crs) {
      const sa = await validSpans(img), sb = await validSpans(lbl);
      const cnt = (ss) => ss.reduce((n, s) => n + (s ? s[1] - s[0] + 1 : 0), 0);
      const aa = cnt(sa) * Math.abs(A.det(img.affine)), ab = cnt(sb) * Math.abs(A.det(lbl.affine));
      const inter = intersectValid(img.affine, sa, lbl.affine, sb), union = aa + ab - inter;
      const iou = union > 0 ? inter / union : 0;
      Object.assign(m, { valid_area: [aa, ab, inter], valid_iou: iou, label_valid_covered: ab > 0 ? inter / ab : 0 });
      if (iou < th.valid_fail || iou < th.valid_warn) add("VALID", iou < th.valid_fail ? "FAIL" : "WARN", `common valid area IoU ${fx(iou, 3)}`);
    }
    return rep;
  }

  // ----------------------------------------------------------------------------------------- batch
  function normalizeStem(name) {
    let stem = name;
    while (RASTER_EXT.concat([".gz"]).includes(ext(stem))) stem = stemPath(stem);
    const toks = stem.toLowerCase().split(/[^0-9a-z]+/).filter((t) => t);
    const kept = toks.filter((t) => !ROLE_TOKENS.has(t));
    return (kept.length ? kept : toks).join("_");
  }

  function splitOf(rel) {
    const parts = rel.replace(/\\/g, "/").split("/").slice(0, -1);
    for (const p of parts) if (SPLITS[p.toLowerCase()]) return SPLITS[p.toLowerCase()];
    return "";
  }

  /** images / labels: relative paths (with folders). Same grouping rules as rasterpair.pair_files. */
  function pairFiles(images, labels) {
    const groups = new Map();
    [[0, images], [1, labels]].forEach(([side, list]) => list.forEach((p) => {
      const key = splitOf(p) + "\u0000" + normalizeStem(base(p));
      if (!groups.has(key)) groups.set(key, [[], []]);
      groups.get(key)[side].push(p);
    }));
    const res = { pairs: [], orphan_images: [], orphan_labels: [], collisions: [], cross_split: [] };
    const bySplit = new Map();
    for (const key of [...groups.keys()].sort()) {
      const [split, stem] = key.split("\u0000");
      const ims = groups.get(key)[0].slice().sort(), lbs = groups.get(key)[1].slice().sort();
      if (!bySplit.has(stem)) bySplit.set(stem, new Set());
      bySplit.get(stem).add(split);
      if (ims.length > 1 || lbs.length > 1) res.collisions.push({ split, stem, images: ims, labels: lbs });
      else if (ims.length && lbs.length) res.pairs.push([ims[0], lbs[0]]);
      else (ims.length ? res.orphan_images : res.orphan_labels).push((ims.length ? ims : lbs)[0]);
    }
    for (const stem of [...bySplit.keys()].sort()) {
      const sp = [...bySplit.get(stem)].filter((s) => s).sort();
      if (sp.length > 1) res.cross_split.push({ stem, splits: sp, kind: "name" });
    }
    return res;
  }

  function geometricDuplicates(rasters, splits) {
    const groups = new Map();
    rasters.forEach((r, k) => {
      if (!r.affine || !splits[k]) return;
      const key = JSON.stringify([r.crs, r.width, r.height, ...r.affine.map((v) => Math.round(v * 1e6) / 1e6)]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push([splits[k], r.path]);
    });
    const out = [];
    for (const key of [...groups.keys()].sort()) {
      const sp = [...new Set(groups.get(key).map(([s]) => s))].sort();
      if (sp.length > 1) out.push({ kind: "footprint", splits: sp, files: groups.get(key).map(([, p]) => p).sort() });
    }
    return out;
  }

  const api = { AREA, POINT, THRESHOLDS, RASTER_EXT, A, TiffError, openRaster, parseWorld, validSpans, readBand, rows,
    auditPair, cornerDrifts, intersectValid, normalizeStem, splitOf, pairFiles, geometricDuplicates, ext, base };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RasterPair = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
