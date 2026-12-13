/* Code as Pixels — Trajectory Studio */

const state = {
  live: false,
  busy: false,
  config: {},
  task: "t2i", // t2i | ti2i
  bbFilter: "all", // all | flux | qwen | longcat
  lastCaseByTask: {},
  cases: [],
  activeCase: null,
  staticGallery: null,
  tree: null,
  selected: null,
  forkTarget: null, // { branchId, step, src }
  draft: null,
  view: "final", // final | draft | mask | heat
  strategy: "filmstrip",
  ti2iUploadB64: "",
  ti2iUploadName: "",
};

function isTi2i() {
  if (state.live && !hasTree()) return state.task === "ti2i";
  return (state.tree && state.tree.task === "ti2i") || state.task === "ti2i";
}

function backboneLabel(bb) {
  const k = String(bb || "flux").toLowerCase();
  if (k === "qwen") return "Qwen-Image";
  if (k === "longcat") return "LongCat-Image";
  if (k === "flux") return "FLUX.1-dev";
  if (k === "h3" || k === "minimax") return "MiniMax-H3-Image";
  return k.toUpperCase();
}

function backboneShort(bb) {
  const k = String(bb || "flux").toLowerCase();
  if (k === "qwen") return { text: "Qwen", cls: "bb-qwen" };
  if (k === "longcat") return { text: "LongCat", cls: "bb-longcat" };
  if (k === "flux") return { text: "FLUX", cls: "bb-flux" };
  if (k === "h3" || k === "minimax") return { text: "MiniMax-H3", cls: "bb-h3" };
  return { text: k.toUpperCase(), cls: "bb-other" };
}

// What is on screen right now: tree geometry, the lit path, and where the playhead is.
const view = { L: null, chain: null, u: 0, stop: null, hover: null, playing: false, key: "", pendingSelect: null, sweep: false, side: false };

const $ = (id) => document.getElementById(id);
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const STATIC_SITE = window.__CAP_STATIC_SITE__ ? String(window.__CAP_STATIC_SITE__).replace(/\/+$/, "") : "";
const IS_STATIC = Boolean(window.__CAP_STATIC_TREE__ || window.__CAP_STATIC_GALLERY__ || STATIC_SITE);
const IS_STUDIO_APP = !STATIC_SITE;

const ICON = {
  play: '<svg viewBox="0 0 16 16"><path d="M4.5 2.6v10.8L13.4 8z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 16 16"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/></svg>',
  ai: '<svg viewBox="0 0 16 16"><path d="M8 1.5C8.5 5.5 10.5 7.5 14.5 8 10.5 8.5 8.5 10.5 8 14.5 7.5 10.5 5.5 8.5 1.5 8 5.5 7.5 7.5 5.5 8 1.5z" fill="currentColor"/></svg>',
  code: '<svg viewBox="0 0 16 16"><path d="M5.2 4.4 1.8 8l3.4 3.6M10.8 4.4 14.2 8l-3.4 3.6M9.2 3 6.8 13" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>',
  model: '<svg viewBox="0 0 16 16"><path d="M1.8 10.6c2.2 0 2.4-5.2 4.3-5.2s1.9 5.2 3.8 5.2 2.1-5.2 4.3-5.2" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" fill="none"/></svg>',
  human: '<svg viewBox="0 0 16 16"><circle cx="8" cy="5" r="2.7" fill="currentColor"/><path d="M2.8 14c0-3 2.3-4.9 5.2-4.9s5.2 1.9 5.2 4.9z" fill="currentColor"/></svg>',
  check: '<svg viewBox="0 0 16 16"><path d="m3.5 8.5 3 3 6-7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>',
  copy: '<svg viewBox="0 0 16 16"><rect x="5.5" y="5.5" width="8" height="8" rx="2" stroke="currentColor" stroke-width="1.5" fill="none"/><path d="M10.5 3.5v-.2c0-.7-.6-1.3-1.3-1.3H3.8c-.7 0-1.3.6-1.3 1.3v5.4c0 .7.6 1.3 1.3 1.3H4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" fill="none"/></svg>',
};

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

// `w` asks the server for a WebP/JPEG no wider than that; without it you get the original file.
function mediaUrl(rel, w) {
  if (!rel) return "";
  if (rel.startsWith("data:") || rel.startsWith("http")) return rel;
  if (STATIC_SITE) {
    if (rel.startsWith("./") || rel.startsWith("data/") || rel.startsWith(STATIC_SITE)) return rel;
    if (rel.startsWith("/")) return rel;
    if (state.activeCase) return `${STATIC_SITE}/cases/${encodeURIComponent(state.activeCase)}/${rel}`;
    return `${STATIC_SITE}/${rel}`;
  }
  const ver = state.tree && state.tree.updated_at ? state.tree.updated_at : "";
  const appendQ = (url) => {
    const params = [];
    if (w && !/[?&]w=/.test(url)) params.push(`w=${w}`);
    if (ver && !/[?&]v=/.test(url)) params.push(`v=${encodeURIComponent(ver)}`);
    return params.length ? `${url}${url.includes("?") ? "&" : "?"}${params.join("&")}` : url;
  };
  if (rel.startsWith("/")) return rel.startsWith("/media") ? appendQ(rel) : rel;
  if (state.activeCase) return appendQ(`/media-case/${encodeURIComponent(state.activeCase)}/${rel}`);
  return appendQ(`/media/${rel}`);
}

const THUMB_W = 144;
const FRAME_W = 384;
const FULL_W = 640;
const LIGHTBOX_W = 896;

const loading = new Map();
function preload(src) {
  if (!src) return Promise.resolve();
  if (!loading.has(src)) {
    loading.set(src, new Promise((res) => {
      const im = new Image();
      im.onload = im.onerror = () => res();
      im.src = src;
    }));
  }
  return loading.get(src);
}

function settle(srcs, ms) {
  return Promise.race([Promise.all(srcs.map(preload)), new Promise((res) => setTimeout(res, ms))]);
}

function hasTree() {
  return Boolean(state.tree && Object.keys(state.tree.branches || {}).length);
}

/* ---------- Step 0 is Gaussian noise: drawn here, seeded like the run ---------- */

const noiseCache = {};
function noiseUrl(seed) {
  const key = String(seed ?? 0);
  if (noiseCache[key]) return noiseCache[key];
  let a = (Number(seed) || 0) + 0x9e3779b9;
  const rnd = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  // Coarse grain, enlarged: reads as noise at thumbnail size and on the full stage.
  const n = 64;
  const small = document.createElement("canvas");
  small.width = small.height = n;
  const sctx = small.getContext("2d");
  const img = sctx.createImageData(n, n);
  for (let i = 0; i < img.data.length; i += 4) {
    for (let k = 0; k < 3; k++) img.data[i + k] = 128 + (rnd() + rnd() + rnd() - 1.5) * 150;
    img.data[i + 3] = 255;
  }
  sctx.putImageData(img, 0, 0);
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, 0, 0, 512, 512);
  return (noiseCache[key] = c.toDataURL("image/png"));
}

/* ---------- Tree model ---------- */

function orderedBranches(tree) {
  const all = Object.values(tree.branches || {});
  const kids = {};
  for (const b of all) {
    const p = b.parent_branch && tree.branches[b.parent_branch] ? b.parent_branch : "__root__";
    (kids[p] = kids[p] || []).push(b);
  }
  // Later forks sit closer to their parent, so earlier forks drop past them without crossing.
  const out = [];
  const walk = (pid) => {
    const list = (kids[pid] || []).slice().sort((a, c) => Number(c.edit_step ?? 0) - Number(a.edit_step ?? 0));
    for (const b of list) {
      out.push(b);
      walk(b.id);
    }
  };
  walk("__root__");
  return out;
}

function chainOf(tree, id) {
  const chain = [];
  let b = tree.branches[id];
  while (b) {
    chain.unshift(b);
    b = b.parent_branch ? tree.branches[b.parent_branch] : null;
  }
  return chain;
}

let measurePath = null;

// A fork's connector: its path, its length, and a point at any fraction along it.
function linkGeom(x1, y1, d) {
  if (!measurePath) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", "0");
    svg.setAttribute("height", "0");
    svg.style.position = "absolute";
    measurePath = document.createElementNS(ns, "path");
    svg.appendChild(measurePath);
    document.body.appendChild(svg);
  }
  measurePath.setAttribute("d", d);
  const len = measurePath.getTotalLength();
  const N = 48;
  const pts = [];
  for (let i = 0; i <= N; i++) {
    const p = measurePath.getPointAtLength((len * i) / N);
    pts.push({ x: p.x, y: p.y });
  }
  const at = (t) => {
    const f = Math.max(0, Math.min(1, t)) * N;
    const i = Math.min(N - 1, Math.floor(f));
    const a = pts[i];
    const b = pts[i + 1];
    return { x: a.x + (b.x - a.x) * (f - i), y: a.y + (b.y - a.y) * (f - i) };
  };
  return { x1, y1, d, len, at };
}

function layout(tree, W) {
  if (tree.task === "ti2i") return layoutEdit(tree, W);
  const T = tree.steps || 50;
  const sig = Array.isArray(tree.sigmas) && tree.sigmas.length > T && tree.sigmas[0] > 0 ? tree.sigmas : null;
  // Half linear in step, half linear in noise level: late steps, where edits land, get room.
  const frac = (k) => {
    const lin = k / T;
    return sig ? 0.5 * lin + 0.5 * (1 - sig[Math.round(k)] / sig[0]) : lin;
  };
  const F = W >= 600 ? 88 : W >= 440 ? 68 : 52;
  const D = Math.round(F * 0.72);
  // Beside the tree every lane has its note, and a note needs a little more height than a picture.
  const pitch = F + (W >= 600 ? (view.side ? 48 : 30) : 20);
  const pad = 10;
  const xL = D / 2 + 6;
  const xR = W - F / 2 - 6;
  const x = (k) => xL + frac(Math.max(0, Math.min(T, Number(k) || 0))) * (xR - xL);

  const list = orderedBranches(tree);
  const lanes = {};
  const ti2i = tree.task === "ti2i";
  list.forEach((b, i) => {
    const root = !(b.parent_branch && tree.branches[b.parent_branch]);
    const start = root ? 0 : Number(b.reentry_step ?? b.edit_step ?? 0);
    const startSrc = root
      ? (ti2i ? mediaUrl(b.final_image || "", FULL_W) : noiseUrl(tree.seed))
      : mediaUrl(b.draft_view || b.draft || "", FRAME_W);
    const startThumb = root
      ? (ti2i ? mediaUrl(b.final_image || "", THUMB_W) : startSrc)
      : mediaUrl(b.draft_view || b.draft || "", THUMB_W);
    const hasStart = Boolean(startSrc);
    const xs = x(start);
    const keys = (b.frames || [])
      .filter((f) => f.preview || f.full_preview)
      .map((f) => {
        const step = Number(f.step);
        const fin = step >= T;
        return {
          step,
          fin,
          x: fin ? xR : x(step),
          src: fin ? mediaUrl(b.final_image || f.full_preview || f.preview, FULL_W) : mediaUrl(f.preview || f.full_preview, FRAME_W),
          thumb: mediaUrl(f.preview || f.full_preview, THUMB_W),
          latent: Boolean(f.has_latent),
        };
      })
      .sort((a, c) => a.step - c.step);
    lanes[b.id] = { b, i, root, start, startSrc, startThumb, hasStart, xs, x0: hasStart ? xs + D / 2 : xs, x1: xR - F / 2, y: pad + F / 2 + i * pitch, keys };
  });
  for (const b of list) {
    const ln = lanes[b.id];
    if (ln.root) continue;
    const p = lanes[b.parent_branch];
    const x1 = x(b.edit_step);
    const y1 = p.y;
    // A straight drop would run behind any fork picture sitting in a lane between parent and child.
    const lo = Math.min(x1, ln.xs) - 4;
    const hi = Math.max(x1, ln.xs) + 4;
    const blockers = list
      .map((o) => lanes[o.id])
      .filter((l) => l.i > p.i && l.i < ln.i && l.hasStart && l.xs + D / 2 + 6 > lo && l.xs - D / 2 - 6 < hi);
    if (blockers.length) {
      // Swing left of them, run down, and enter the child's picture from its side.
      const xt = Math.max(4, Math.min(ln.xs, ...blockers.map((l) => l.xs)) - D / 2 - 24);
      const h = pitch * 0.7;
      const r = 14;
      const left = Math.max(xt + r, ln.hasStart ? ln.xs - D / 2 : ln.xs);
      ln.link = linkGeom(x1, y1, `M${x1} ${y1}C${x1} ${y1 + h * 0.6} ${xt} ${y1 + h * 0.4} ${xt} ${y1 + h}V${ln.y - r}Q${xt} ${ln.y} ${xt + r} ${ln.y}H${left}`);
    } else {
      const y2 = ln.y - (ln.hasStart ? D / 2 : 0);
      const ym = y1 + (y2 - y1) * 0.62;
      ln.link = linkGeom(x1, y1, Math.abs(x1 - ln.xs) < 1 ? `M${x1} ${y1}V${y2}` : `M${x1} ${y1}C${x1} ${ym} ${ln.xs} ${ym} ${ln.xs} ${y2}`);
    }
  }
  return { T, W, H: 2 * pad + F + Math.max(0, list.length - 1) * pitch, F, D, pitch, x, xR, list, lanes };
}

// The lit path from noise to the selected branch's final image, measured in pixels of travel (u).
function buildChain(L, tree, id) {
  if (L.edit) return buildEditChain(L, tree, id);
  const chain = chainOf(tree, id).filter((b) => L.lanes[b.id]);
  const segs = [];
  const stops = [];
  let u = 0;
  chain.forEach((b, i) => {
    const ln = L.lanes[b.id];
    const next = chain[i + 1];
    const xEnd = next ? L.lanes[next.id].link.x1 : ln.x1;
    const x0 = Math.min(ln.x0, xEnd);
    const rail = { kind: "rail", bid: b.id, author: b.author, x0, x1: xEnd, y: ln.y, u0: u, len: xEnd - x0 };
    segs.push(rail);
    const onRail = (kx) => u + Math.max(0, Math.min(rail.len, kx - x0));
    if (i === 0) stops.push({ u: 0, kind: "noise", bid: b.id, step: 0, src: ln.startSrc });
    const lastStep = next ? Number(next.edit_step) : Infinity;
    for (const k of ln.keys) {
      if (k.step > lastStep || k.fin) continue;
      stops.push({ u: onRail(k.x), kind: "frame", bid: b.id, step: k.step, src: k.src });
    }
    u += rail.len;
    if (next) {
      const nl = L.lanes[next.id];
      segs.push({ kind: "link", bid: next.id, author: next.author, link: nl.link, u0: u, len: nl.link.len });
      u += nl.link.len;
      if (nl.hasStart) stops.push({ u, kind: "draft", bid: next.id, step: Number(next.edit_step), src: nl.startSrc });
    } else {
      const fin = ln.keys.find((k) => k.fin);
      const src = fin ? fin.src : mediaUrl(b.final_image, FULL_W);
      if (src) stops.push({ u, kind: "final", bid: b.id, step: L.T, src });
    }
  });
  return { chain, segs, stops, total: u };
}

function pointAt(ch, u) {
  let seg = ch.segs[0];
  for (const s of ch.segs) if (u >= s.u0) seg = s;
  const d = Math.max(0, Math.min(seg.len, u - seg.u0));
  if (seg.kind === "rail") return { x: seg.x0 + d, y: seg.y };
  return seg.link.at(seg.len ? d / seg.len : 1);
}

/* ---------- Editing a picture: one sampler ---------- */

// An edit never starts from noise. It starts on the picture and is noised up to its start step: that level is the
// outline of the hill. The sampler's velocity is (1 - lam) of SDEdit's plus lam of FlowEdit's, so the path it draws
// sits that far between the two: on the outline when it is all SDEdit, level with the picture when it is all FlowEdit.
// Code alone is the same picture with no hill.
const EDIT_MODE = { code_only: 1, unified_lambda: 1, flowedit_fresh: 1 };

function editKnobs(tree, b) {
  const T = tree.steps || 28;
  const c = b.controls || {};
  const mode = EDIT_MODE[c.mode] ? c.mode : "unified_lambda";
  const s = Math.max(0, Math.min(T - 1, Math.round(Number(c.start_step) || 0)));
  const sig = Array.isArray(tree.sigmas) && tree.sigmas.length > T && tree.sigmas[0] > 0 ? tree.sigmas[s] / tree.sigmas[0] : 1 - s / T;
  const coded = mode === "code_only";
  return {
    mode,
    T,
    s,
    steps: coded ? 0 : T - s,
    sigma: coded ? 0 : sig,
    lam: coded ? 0 : mode === "flowedit_fresh" ? 1 : Math.max(0, Math.min(1, Number(c.lam) || 0)),
    fresh: mode === "flowedit_fresh",
    cfg: Number(c.tar_cfg) || 0,
  };
}

// How the velocity splits between the two samplers, in whole percent.
function editMix(k) {
  if (k.mode === "code_only") return null;
  const fe = Math.round(k.lam * 100);
  return { sd: 100 - fe, fe };
}

function editName(k) {
  const m = editMix(k);
  if (!m) return "Code edit";
  if (!m.fe) return "SDEdit";
  if (!m.sd) return "FlowEdit";
  return `${m.sd}% SDEdit, ${m.fe}% FlowEdit`;
}

function editAction(b) {
  const a = String(b.code_plan || "").toUpperCase();
  if (a.startsWith("CHAIN")) return "On the last result";
  if (a.startsWith("REVISE")) return "Rewrote code";
  if (a.startsWith("TUNE")) return "Retuned sampler";
  if (a.startsWith("INIT")) return "First pass";
  return b.label || "";
}

function editSpec(k) {
  if (k.mode === "code_only") return "No diffusion steps";
  const g = k.cfg ? `, guidance ${k.cfg}` : "";
  return `From step ${k.s} of ${k.T}${k.fresh ? ", fresh noise at every step" : ""}${g}`;
}

function editOrder(tree) {
  const all = Object.values(tree.branches || {});
  const root = tree.branches[tree.root_branch] || all.find((b) => !b.parent_branch) || all[0];
  const rows = [];
  const walk = (pid) => {
    for (const b of all) {
      if (b === root || b.parent_branch !== pid) continue;
      rows.push(b);
      walk(b.id);
    }
  };
  walk(root.id);
  return { root, rows };
}

function layoutEdit(tree, W) {
  const T = tree.steps || 28;
  const big = W >= 600;
  const mid = W >= 440;
  const F = big ? 88 : mid ? 68 : 52;
  const D = Math.round(F * 0.72);
  const Hmax = big ? 92 : mid ? 78 : 50;
  const lbs = mid ? 15 : 13;
  const lbH = mid ? 38 : 33;
  const pitch = Hmax + lbH + (big ? 36 : 30);
  const pad = 10;
  const xP = F / 2 + 6;
  const xR = W - F / 2 - 6;
  const xD = xP + F / 2 + (big ? 40 : mid ? 28 : 16) + D / 2;
  const xSide = Math.max(xP, xR - (big ? 200 : mid ? 138 : 94));
  const y0 = pad + Math.max(F / 2, Hmax + 4);
  const n = (v) => Math.round(v * 10) / 10;
  const { root, rows } = editOrder(tree);
  const lanes = {};
  const childrenSeen = new Map();
  lanes[root.id] = {
    b: root, i: -1, root: true, y: y0, xs: xP, hasStart: true, keys: [],
    startSrc: mediaUrl(root.final_image || "", FULL_W),
    startThumb: mediaUrl(root.final_image || "", THUMB_W),
  };
  rows.forEach((b, i) => {
    const k = editKnobs(tree, b);
    const y = y0 + i * pitch;
    const p = lanes[b.parent_branch];
    const sibling = childrenSeen.get(b.parent_branch) || 0;
    childrenSeen.set(b.parent_branch, sibling + 1);
    const sideFork = !p.root && sibling > 0;
    const draft = b.draft_view || b.draft || "";
    const hasRun = k.mode !== "code_only";
    const hasStart = hasRun && Boolean(draft);
    const xa = hasStart ? xD + D / 2 : xD - D / 2;
    let finalX = xR;
    if (!hasRun && !p.root) finalX = sideFork ? (p.fin.x === xR ? xSide : xR) : p.fin.x;
    const xb = finalX - F / 2;
    const fin = { fin: true, step: T, x: finalX, src: mediaUrl(b.final_image || "", FULL_W), thumb: mediaUrl(b.final_image || "", THUMB_W), latent: false };
    const ln = (lanes[b.id] = {
      b, i, root: false, k, y, xs: xD, xa, xb, hasStart, fin, keys: [fin], drop: false,
      startSrc: hasStart ? mediaUrl(draft, FRAME_W) : "",
      startThumb: hasStart ? mediaUrl(draft, THUMB_W) : "",
    });

    // The code step: from the picture it edits to its draft, or straight to the result when nothing is rendered.
    const xt = hasStart ? xD - D / 2 : hasRun ? xa : xb;
    const r = 16;
    if (p.root) {
      ln.link = i === 0
        ? linkGeom(xP + F / 2, y, `M${xP + F / 2} ${y}H${xt}`)
        : linkGeom(xP, y0 + F / 2, `M${xP} ${y0 + F / 2}V${y - r}Q${xP} ${y} ${xP + r} ${y}H${xt}`);
    } else if (sideFork) {
      // Bypass the earlier sibling's subtree so the new edge leaves the actual parent.
      const ys = p.y + F / 2;
      const xe = hasRun ? (hasStart ? xD : xa) : finalX;
      const ye = y - (hasRun ? (hasStart ? D / 2 : 0) : F / 2);
      const clearance = rows.slice(p.i + 1, i).map((row) => {
        const other = lanes[row.id];
        return Math.min(other.fin.x - F / 2, other.hasStart ? other.xs - D / 2 : W);
      });
      const gx = Math.max(6, Math.min(xe - 18, p.fin.x - F / 2, ...clearance) - 8 * Math.min(sibling, 4));
      const sy = n(ys + 12 + 6 * Math.min(sibling, 4));
      const ey = n(y - (hasRun ? Hmax + 13 : F / 2 + 10));
      const q = Math.max(2, Math.min(10, (xe - gx) / 2, (ey - sy) / 4));
      ln.link = linkGeom(p.fin.x, ys, `M${p.fin.x} ${ys}C${p.fin.x} ${sy} ${gx} ${sy - q} ${gx} ${sy + q}V${ey - q}Q${gx} ${ey} ${gx + q} ${ey}H${xe - q}Q${xe} ${ey} ${xe} ${ey + q}V${ye}`);
    } else if (!hasRun) {
      ln.drop = true;
      ln.link = linkGeom(finalX, p.y + F / 2, `M${finalX} ${p.y + F / 2}V${y - F / 2}`);
    } else {
      // Built on an earlier result: leave it downward, cross in the gap above this row, come in from the top.
      const ys = p.y + F / 2;
      const yc = n(y - Hmax - 13);
      const xe = hasStart ? xD : xa;
      const ye = y - (hasStart ? D / 2 : 0);
      const xp0 = p.fin.x;
      const direction = Math.sign(xe - xp0);
      const q = Math.max(0, Math.min(14, yc - ys, ye - yc, Math.abs(xe - xp0) / 2));
      ln.link = linkGeom(xp0, ys, `M${xp0} ${ys}V${yc - q}Q${xp0} ${yc} ${xp0 + direction * q} ${yc}H${xe - direction * q}Q${xe} ${yc} ${xe} ${yc + q}V${ye}`);
    }

    if (hasRun) {
      const xp = n(xa + (xb - xa) * 0.26);
      const hill = (h) => `M${xa} ${y}C${n(xa + (xp - xa) * 0.55)} ${y} ${n(xp - (xp - xa) * 0.45)} ${n(y - h)} ${xp} ${n(y - h)}C${n(xp + (xb - xp) * 0.38)} ${n(y - h)} ${n(xb - (xb - xp) * 0.5)} ${y} ${xb} ${y}`;
      const top = Math.max(12, k.sigma * Hmax);
      const h = top * (1 - k.lam);
      ln.xp = xp;
      ln.level = h < 2;
      ln.env = hill(top);
      ln.path = ln.level ? `M${xa} ${y}H${xb}` : hill(h);
      ln.run = linkGeom(xa, y, ln.path);
      ln.gap = n(linkGeom(xa, y, ln.env).len / Math.max(1, k.steps));
    }
  });
  const H = y0 + Math.max(0, rows.length - 1) * pitch + Math.max(F / 2, 12 + lbH) + pad;
  return { edit: true, T, W, H, F, D, Hmax, lbs, lbH, pitch, x: () => xP, xP, xD, xR, root, list: rows, lanes };
}

function editMarkup(L) {
  const half = L.F / 2;
  const rl = L.lanes[L.root.id];
  const img = (src) => `<img src="${src}" alt="" decoding="async" draggable="false">`;
  let dim = "";
  let thumbs = `<button class="tn" type="button" data-bid="${escapeHtml(L.root.id)}" data-kind="noise" aria-label="Source" style="left:${L.xP - half}px;top:${rl.y - half}px;width:${L.F}px;height:${L.F}px">${img(rl.startThumb)}</button>`;
  for (const b of L.list) {
    const ln = L.lanes[b.id];
    const k = ln.k;
    const id = escapeHtml(b.id);
    const name = editName(k);
    const mix = editMix(k);
    const act = editAction(b);
    const badge = `<span class="bd a-${b.author === "human" ? "human" : "ai"}">${b.author === "human" ? ICON.human : ICON.code}</span>`;
    dim += `<path class="rail" data-parent="${escapeHtml(b.parent_branch)}" data-child="${id}" d="${ln.link.d}"/>`;
    if (ln.run) {
      dim += `<path class="rail env${k.fresh ? " steps" : ""}" style="--gap:${ln.gap}" d="${ln.env}"/><path class="rail" d="${ln.path}"/>`;
    }
    if (ln.hasStart) {
      thumbs += `<button class="tn start" type="button" data-bid="${id}" data-kind="draft" aria-label="${escapeHtml(`${name}, code draft`)}" style="left:${ln.xs - L.D / 2}px;top:${ln.y - L.D / 2}px;width:${L.D}px;height:${L.D}px">${img(ln.startThumb)}${badge}</button>`;
    }
    const left = L.xD + L.D / 2 + 12;
    const room = ln.xb - left - 10;
    if (room > 56) {
      const top = ln.drop ? ln.y - L.lbH / 2 : ln.y + 12;
      // The split is written in the two colours the hill is drawn in.
      let head = escapeHtml(name);
      if (mix && mix.sd && mix.fe) head = room >= 196 ? `<span class="free">${mix.sd}% SDEdit</span> <span class="held">${mix.fe}% FlowEdit</span>` : `<span class="free">${mix.sd}%</span> <span class="held">${mix.fe}%</span>`;
      else if (mix) head = `<span class="${mix.fe ? "held" : "free"}">${head}</span>`;
      thumbs += `<span class="lb duo${ln.drop ? " end" : ""}" data-lb="${id}" style="left:${left}px;top:${top}px;width:${room}px"><b>${head}</b><i>${escapeHtml(act)}</i></span>`;
    }
    const ok = b.winner || b.ai_accepted ? `<span class="bd ok">${ICON.check}</span>` : "";
    thumbs += `<button class="tn final" type="button" data-bid="${id}" data-kind="final" aria-label="${escapeHtml(`${name}, ${act}`)}" style="left:${ln.fin.x - half}px;top:${ln.y - half}px;width:${L.F}px;height:${L.F}px">${img(ln.fin.thumb)}${ln.hasStart ? "" : badge}${ok}</button>`;
  }
  return { dim, thumbs };
}

function buildEditChain(L, tree, id) {
  const chain = chainOf(tree, id).filter((b) => L.lanes[b.id]);
  if (!chain.length || !L.lanes[chain[0].id].root) chain.unshift(L.root);
  const rl = L.lanes[chain[0].id];
  const segs = [];
  const stops = [{ u: 0, kind: "noise", bid: chain[0].id, step: 0, src: rl.startSrc }];
  let u = 0;
  for (const b of chain.slice(1)) {
    const ln = L.lanes[b.id];
    segs.push({ kind: "link", bid: b.id, author: b.author === "human" ? "human" : "ai", link: ln.link, u0: u, len: ln.link.len });
    u += ln.link.len;
    if (ln.run) {
      const flow = ln.level;
      if (ln.hasStart) stops.push({ u, kind: "draft", bid: b.id, step: ln.k.s, src: ln.startSrc });
      segs.push({ kind: "run", bid: b.id, author: "ai", link: ln.run, u0: u, len: ln.run.len, ln, flow });
      // The picture underneath turns into the result at the top of the climb, where the noise hides the change.
      let turn = 0.5;
      if (!flow) {
        let top = Infinity;
        for (let t = 0; t <= 1; t += 0.02) {
          const pt = ln.run.at(t);
          if (pt.y < top - 0.01) { top = pt.y; turn = t; }
        }
      }
      stops.push({ u: u + ln.run.len * turn, kind: "render", bid: b.id, step: L.T, src: ln.fin.src });
      u += ln.run.len;
    }
    stops.push({ u, kind: "final", bid: b.id, step: L.T, src: ln.fin.src });
  }
  if (!segs.length) segs.push({ kind: "link", bid: chain[0].id, author: "base", link: linkGeom(L.xP, rl.y, `M${L.xP} ${rl.y}h.01`), u0: 0, len: 0 });
  return { chain, segs, stops, total: u };
}

// What is drawn in behind the playhead: the two areas of the hill and its outline.
function editFxMarkup(L, ch) {
  let out = "";
  ch.segs.forEach((s, i) => {
    if (s.kind !== "run") return;
    const ln = s.ln;
    out += `<clipPath id="fx${i}"><rect data-fx="${i}" x="${ln.xa - 4}" y="${ln.y - L.Hmax - 6}" width="0" height="${L.Hmax + 12}"/></clipPath><g clip-path="url(#fx${i})">`;
    // Under the path is what SDEdit is free to redraw; between the path and the outline is what FlowEdit holds to the source.
    out += `<path class="held-area" d="${ln.env}Z"/>`;
    if (!ln.level) out += `<path class="hill" d="${ln.path}Z"/>`;
    out += `<path class="lit env${ln.k.fresh ? " steps" : ""}" style="--gap:${ln.gap}" d="${ln.env}"/></g>`;
  });
  return out;
}

const veil = { cache: new Map(), cur: null };

// Noise the size of the picture, see-through wherever the mask says the edit leaves the source alone.
function veilOf(b) {
  return veilMake(`${state.activeCase || ""}|${view.key}|${b.id}`, state.tree && state.tree.seed, mediaUrl(b.mask || "", 256), 144);
}

function veilMake(key, seed, maskUrl, N) {
  if (veil.cache.has(key)) return veil.cache.get(key);
  const v = { canvas: document.createElement("canvas"), rev: 0 };
  veil.cache.set(key, v);
  let a = (Number(seed) || 0) + 0x9e3779b9;
  const rnd = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const fill = (w, h, alpha) => {
    v.canvas.width = w;
    v.canvas.height = h;
    const ctx = v.canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < img.data.length; i += 4) {
      for (let c = 0; c < 3; c++) img.data[i + c] = 128 + (rnd() + rnd() + rnd() - 1.5) * 150;
      img.data[i + 3] = alpha ? alpha[i] : 255;
    }
    ctx.putImageData(img, 0, 0);
    v.rev++;
    if (veil.cur === v) paintVeil(v);
  };
  fill(N, N, null);
  if (maskUrl) {
    const m = new Image();
    m.onload = () => {
      const s = N / Math.max(m.naturalWidth, m.naturalHeight, 1);
      const w = Math.max(1, Math.round(m.naturalWidth * s));
      const h = Math.max(1, Math.round(m.naturalHeight * s));
      const t = document.createElement("canvas");
      t.width = w;
      t.height = h;
      const tc = t.getContext("2d");
      tc.drawImage(m, 0, 0, w, h);
      try {
        const md = tc.getImageData(0, 0, w, h).data;
        let x0 = w, x1 = -1, y0 = h, y1 = -1, on = 0;
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            if (md[(y * w + x) * 4] < 128) continue;
            on++;
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
          }
        }
        if (on) v.box = { cx: (x0 + x1 + 1) / 2 / w, cy: (y0 + y1 + 1) / 2 / h, d: Math.max((x1 - x0 + 1) / w, (y1 - y0 + 1) / w), frac: on / (w * h) };
        fill(w, h, md);
      } catch (_) { /* keep the unmasked veil */ }
    };
    m.src = maskUrl;
  }
  return v;
}

function paintVeil(v) {
  const el = $("stageVeil");
  el.width = v.canvas.width;
  el.height = v.canvas.height;
  el.getContext("2d").drawImage(v.canvas, 0, 0);
}

function setVeil(b, amount) {
  const el = $("stageVeil");
  if (!b || !(amount > 0.004)) {
    el.style.opacity = 0;
    return;
  }
  const v = veilOf(b);
  if (veil.cur !== v) {
    veil.cur = v;
    paintVeil(v);
  }
  el.style.opacity = Math.min(1, amount).toFixed(3);
}

function editFx(u, p) {
  const L = view.L;
  let on = null;
  view.chain.segs.forEach((s, i) => {
    if (s.kind !== "run") return;
    const ln = s.ln;
    const d = u - s.u0;
    const rect = els.fx[i];
    if (rect) rect.setAttribute("width", d <= 0.5 ? 0 : d >= s.len - 0.5 ? Math.max(0, ln.xb - ln.xa + 8) : Math.max(0, p.x - ln.xa + 4));
    if (d > 0.5 && d < s.len - 0.5) on = s;
  });
  if (!on || view.hover) return setVeil(null, 0);
  const ln = on.ln;
  const t = on.flow ? (p.x - ln.xa) / (ln.xb - ln.xa) : Math.max(0, (p.x - ln.xp) / (ln.xb - ln.xp));
  $("readout").innerHTML = `<span>Step</span>${ln.k.s + Math.round(Math.min(1, t) * ln.k.steps)}`;
  setVeil(on.flow ? null : ln.b, (ln.y - p.y) / L.Hmax);
}

function hitTestEdit(px, py) {
  const L = view.L;
  let lane = null;
  for (const b of L.list) {
    const ln = L.lanes[b.id];
    if (Math.abs(py - ln.y) <= L.pitch / 2 && (!lane || Math.abs(py - ln.y) < Math.abs(py - lane.y))) lane = ln;
  }
  if (!lane || px < -8 || px > L.W + 8) return null;
  const cands = [{ kind: "final", bid: lane.b.id, step: L.T, x: lane.fin.x, y: lane.y, src: lane.fin.src }];
  if (lane.hasStart) cands.push({ kind: "draft", bid: lane.b.id, step: lane.k.s, x: lane.xs, y: lane.y, src: lane.startSrc });
  if (lane.i === 0) cands.push({ kind: "noise", bid: L.root.id, step: 0, x: L.xP, y: lane.y, src: L.lanes[L.root.id].startSrc });
  let best = null;
  for (const c of cands) if (!best || Math.abs(c.x - px) < Math.abs(best.x - px)) best = c;
  return best;
}

// Edited photographs keep their own shape; generated ones are the size they were asked for.
function fitStage() {
  const tree = state.tree;
  const set = (r) => {
    const ar = Math.max(0.62, Math.min(1.9, r || 1));
    document.documentElement.style.setProperty("--ar", String(ar));
    $("viewer").dataset.shape = ar > 1.25 ? "wide" : ar < 0.82 ? "tall" : "";
  };
  if (!hasTree()) return;
  if (tree.task !== "ti2i") return set(tree.width && tree.height ? tree.width / tree.height : 1);
  const root = tree.branches[tree.root_branch];
  const key = view.key;
  const im = new Image();
  im.onload = () => {
    if (key === view.key && im.naturalHeight) set(im.naturalWidth / im.naturalHeight);
  };
  im.src = mediaUrl((root && root.final_image) || "", THUMB_W);
}

/* ---------- Stage ---------- */

const stage = { top: null, src: "", tok: 0 };

function showStage(src) {
  if (!src || src === stage.src) return;
  stage.src = src;
  const a = $("stageA");
  const b = $("stageB");
  const next = stage.top === a ? b : a;
  const tok = ++stage.tok;
  const swap = () => {
    if (tok !== stage.tok) return;
    next.classList.add("on");
    if (stage.top && stage.top !== next) stage.top.classList.remove("on");
    stage.top = next;
  };
  next.onload = swap;
  next.src = src;
  if (next.complete && next.naturalWidth) swap();
}

function present(item) {
  if (!item) return;
  showStage(item.src);
  if (isTi2i()) {
    if (item.kind === "noise") $("readout").textContent = "Source";
    else if (item.kind === "draft") $("readout").textContent = "Code";
    else if (item.kind === "final") $("readout").textContent = item.bid === (state.tree && state.tree.root_branch) ? "Source" : "Result";
    else if (item.kind === "render") return;
    else $("readout").innerHTML = `<span>Step</span>${item.step}`;
  } else {
    $("readout").innerHTML = item.kind === "draft" ? "Code" : `<span>Step</span>${item.step}`;
  }
}

/* ---------- Tree rendering ---------- */

const els = { lit: [], dots: [], thumbs: [], labels: [], notes: [], fx: {} };

/* ---------- What every node did, in words ---------- */

const EDIT_STEP = {
  INIT: "Writes the edit as code",
  TUNE: "Keeps the code, retunes the sampler",
  REVISE: "Rewrites the code and renders again",
  CHAIN: "Adds code on top of the last result",
};

// Who acted at a node, what it changed, and what its code painted.
function noteOf(tree, b, root) {
  if (root) {
    return { cls: "base", icon: ICON.model, who: backboneLabel(tree.backbone), at: `${tree.steps || 50} steps`, head: "Denoises the prompt from noise", body: "" };
  }
  const human = b.author === "human";
  let head = b.short_summary || b.label || "";
  let body = String(b.code_plan || "");
  let at = "";
  if (tree.task === "ti2i") {
    const k = editKnobs(tree, b);
    const plan = body.toUpperCase();
    const key = Object.keys(EDIT_STEP).find((p) => plan.startsWith(p));
    if (key) head = EDIT_STEP[key];
    if (human && b.instruction) head = b.instruction;
    // The review written after a round stands for it, unless it is busy comparing other rounds.
    const said = String(b.diagnosis || "");
    const own = (String(b.label || "").match(/\d+/) || [""])[0];
    const others = (said.match(/\bRound \d+/g) || []).some((r) => r !== `Round ${own}`);
    body = key ? (/\bImage \d/.test(said) || others ? "" : said) : body;
    at = k.mode === "code_only" ? "No diffusion steps" : `From step ${k.s} of ${k.T}`;
  } else {
    const e = Number(b.edit_step) || 0;
    const r = Number(b.reentry_step ?? e) || 0;
    at = r < e ? `Step ${e}, rewound to ${r}` : `Step ${e}`;
  }
  return { cls: human ? "human" : "ai", icon: human ? ICON.human : ICON.code, who: human ? "A person asked" : "Coding agent", at, head, body };
}

function notesMarkup(L, tree) {
  return L.list
    .map((b) => {
      const ln = L.lanes[b.id];
      const n = noteOf(tree, b, ln.root);
      const ok = b.winner || b.ai_accepted ? `<span class="nt-ok">${ICON.check}Picked</span>` : "";
      const pos = view.side ? ` style="top:${ln.y}px"` : "";
      return `<button class="nt a-${n.cls}" type="button" data-bid="${escapeHtml(b.id)}"${pos}><span class="nt-who"><i class="nt-ic">${n.icon}</i><b>${escapeHtml(n.who)}</b><em>${escapeHtml(n.at)}</em>${ok}</span><strong>${escapeHtml(n.head)}</strong>${n.body ? `<span class="nt-body">${escapeHtml(n.body)}</span>` : ""}</button>`;
    })
    .join("");
}

function renderTree() {
  const el = $("tree");
  const card = $("treeCard");
  if (!hasTree()) {
    view.L = view.chain = null;
    el.style.height = "0px";
    $("gDim").innerHTML = $("gFx").innerHTML = $("gLit").innerHTML = $("gDots").innerHTML = $("treeThumbs").innerHTML = $("treeNotes").innerHTML = "";
    els.notes = [];
    setVeil(null, 0);
    $("knob").hidden = true;
    return;
  }
  // On a wide card the notes stand beside the tree, one level with each lane; otherwise they follow it.
  const cs = getComputedStyle(card);
  view.side = card.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) >= 1080;
  card.classList.toggle("side", view.side);
  const W = Math.floor(el.clientWidth);
  if (W <= 0) return;
  const L = (view.L = layout(state.tree, W));
  const svg = $("treeSvg");
  el.style.height = `${L.H}px`;
  el.style.setProperty("--bd", L.F >= 88 ? "30px" : "24px");
  el.style.setProperty("--lbs", L.lbs ? `${L.lbs}px` : L.F >= 88 ? "15px" : "13px");
  svg.setAttribute("width", W);
  svg.setAttribute("height", L.H);
  svg.setAttribute("viewBox", `0 0 ${W} ${L.H}`);

  let dim = "";
  let dots = "";
  let thumbs = "";
  if (L.edit) ({ dim, thumbs } = editMarkup(L));
  for (const b of L.edit ? [] : L.list) {
    const ln = L.lanes[b.id];
    const id = escapeHtml(b.id);
    if (ln.link) {
      dim += `<path class="rail" d="${ln.link.d}"/>`;
      dots += `<circle class="dot" data-jn="${id}" cx="${ln.link.x1}" cy="${ln.link.y1}" r="5"/>`;
    }
    if (ln.x1 > ln.x0) dim += `<path class="rail" d="M${ln.x0} ${ln.y}H${ln.x1}"/>`;
    for (const k of ln.keys) {
      if (k.fin || k.x < ln.x0 + 6 || k.x > ln.x1 - 6) continue;
      dots += `<circle class="dot" data-bid="${id}" data-step="${k.step}" cx="${k.x}" cy="${ln.y}" r="4"/>`;
    }
    if (ln.hasStart) {
      const badge = ln.root ? "" : `<span class="bd a-${b.author === "ai" ? "ai" : "human"}">${b.author === "ai" ? ICON.code : ICON.human}</span>`;
      thumbs += `<button class="tn start" type="button" data-bid="${id}" data-kind="${ln.root ? "noise" : "draft"}" aria-label="${escapeHtml(ln.root ? "Noise" : b.short_summary || b.label || b.id)}" style="left:${ln.xs - L.D / 2}px;top:${ln.y - L.D / 2}px;width:${L.D}px;height:${L.D}px"><img src="${ln.startThumb}" alt="" decoding="async" draggable="false">${badge}</button>`;
    }
    // What this branch changed, written along its rail.
    const text = ln.root ? "" : b.short_summary || b.label || "";
    const room = ln.x1 - ln.x0 - 22;
    if (text && room > 56) {
      thumbs += `<span class="lb" data-lb="${id}" style="left:${ln.x0 + 12}px;bottom:${L.H - ln.y + 11}px;width:${room}px">${escapeHtml(text)}</span>`;
    }
    const fin = ln.keys.find((k) => k.fin);
    if (fin) {
      const ok = b.winner || b.ai_accepted ? `<span class="bd ok">${ICON.check}</span>` : "";
      thumbs += `<button class="tn final" type="button" data-bid="${id}" data-kind="final" aria-label="${escapeHtml(b.short_summary || b.label || b.id)}" style="left:${L.xR - L.F / 2}px;top:${ln.y - L.F / 2}px;width:${L.F}px;height:${L.F}px"><img src="${fin.thumb}" alt="" decoding="async" draggable="false">${ok}</button>`;
    }
  }
  $("gDim").innerHTML = dim;
  $("gDots").innerHTML = dots;
  $("treeThumbs").innerHTML = thumbs;
  els.dots = Array.from($("gDots").children);
  els.thumbs = Array.from($("treeThumbs").querySelectorAll(".tn"));
  els.labels = Array.from($("treeThumbs").querySelectorAll(".lb"));
  $("treeNotes").innerHTML = notesMarkup(L, state.tree);
  els.notes = Array.from($("treeNotes").children);
  $("knob").hidden = false;
  renderChain();
}

function renderChain() {
  const L = view.L;
  if (!L || !state.tree.branches[state.selected]) return;
  const ch = (view.chain = buildChain(L, state.tree, state.selected));
  $("gLit").innerHTML = ch.segs
    .map((s) => {
      const d = s.kind === "rail" ? `M${s.x0} ${s.y}H${s.x1}` : s.link.d;
      return `<path class="lit a-${s.author}" d="${d}" pathLength="${Math.max(s.len, 0.01)}" visibility="hidden"/>`;
    })
    .join("");
  els.lit = Array.from($("gLit").children);
  $("gFx").innerHTML = L.edit ? editFxMarkup(L, ch) : "";
  els.fx = {};
  for (const r of $("gFx").querySelectorAll("rect[data-fx]")) els.fx[r.dataset.fx] = r;

  // Each dot on the lit path remembers how far along it sits.
  for (const dot of els.dots) {
    dot.setAttribute("class", "dot");
    delete dot.dataset.u;
    if (dot.dataset.jn) {
      const s = ch.segs.find((g) => g.kind === "link" && g.bid === dot.dataset.jn);
      if (s) {
        dot.dataset.u = s.u0;
        dot.classList.add(`a-${s.author}`);
      }
    } else {
      const s = ch.segs.find((g) => g.kind === "rail" && g.bid === dot.dataset.bid);
      const cx = Number(dot.getAttribute("cx"));
      if (s && cx <= s.x1 + 0.5) {
        dot.dataset.u = s.u0 + (cx - s.x0);
        dot.classList.add(`a-${s.author}`);
      }
    }
  }
  for (const t of els.thumbs) {
    const selectsBranch = t.dataset.kind === "final" || (L.edit && t.dataset.kind === "noise");
    t.classList.toggle("sel", selectsBranch && t.dataset.bid === state.selected);
  }
  for (const lb of els.labels) lb.classList.toggle("on", ch.chain.some((b) => b.id === lb.dataset.lb));
  for (const nt of els.notes) {
    nt.classList.toggle("on", ch.chain.some((b) => b.id === nt.dataset.bid));
    nt.classList.toggle("sel", nt.dataset.bid === state.selected);
  }
  renderForkMark();
  setU(Math.min(view.u, ch.total));
}

function setU(u) {
  const ch = view.chain;
  if (!ch) return;
  view.u = u;
  ch.segs.forEach((s, i) => {
    const lit = Math.max(0, Math.min(s.len, u - s.u0));
    const el = els.lit[i];
    el.setAttribute("visibility", lit > 0.5 ? "visible" : "hidden");
    el.setAttribute("stroke-dasharray", `${lit} ${s.len + 8}`);
  });
  for (const dot of els.dots) {
    if (dot.dataset.u !== undefined) dot.classList.toggle("on", Number(dot.dataset.u) <= u + 0.5);
  }
  const p = pointAt(ch, u);
  $("knob").style.transform = `translate(${p.x}px,${p.y}px)`;
  $("knob").classList.toggle("rest", !view.playing);

  let cur = ch.stops[0];
  for (const s of ch.stops) if (s.u <= u + 0.5) cur = s;
  if (cur !== view.stop) {
    view.stop = cur;
    for (const t of els.thumbs) {
      const mine = cur && t.dataset.bid === cur.bid && t.dataset.kind === cur.kind;
      t.classList.toggle("cur", Boolean(mine) && view.playing);
    }
    if (!view.hover) present(cur);
  }
  if (view.L && view.L.edit) editFx(u, p);
  else setVeil(null, 0);
}

/* ---------- Playback: the playhead walks the lit path ---------- */

let playTok = 0;

function setPlayIcon() {
  $("playBtn").innerHTML = view.playing ? ICON.pause : ICON.play;
  $("playBtn").setAttribute("aria-label", view.playing ? "Pause" : "Play");
}

function wait(ms, tok) {
  return new Promise((res) => setTimeout(() => res(tok === playTok), ms));
}

function glide(from, to, tok) {
  const dist = Math.abs(to - from);
  if (dist < 0.5) {
    setU(to);
    return Promise.resolve(true);
  }
  const dur = Math.max(240, dist / 0.2);
  return new Promise((res) => {
    const t0 = performance.now();
    const tick = (now) => {
      if (tok !== playTok) return res(false);
      const t = Math.min(1, (now - t0) / dur);
      setU(from + (to - from) * t);
      if (t < 1) requestAnimationFrame(tick);
      else res(true);
    };
    requestAnimationFrame(tick);
  });
}

async function play(fromU = 0) {
  const ch = view.chain;
  if (!ch) return;
  const tok = ++playTok;
  if (REDUCED || fromU >= ch.total - 0.5) {
    view.playing = false;
    view.stop = null;
    setPlayIcon();
    setU(ch.total);
    return;
  }
  view.playing = true;
  view.stop = null;
  setPlayIcon();
  setU(fromU);
  await settle(ch.stops.filter((s) => s.u >= fromU - 0.5).map((s) => s.src), 1000);
  if (tok !== playTok) return;
  if (!(await wait(fromU === 0 ? 400 : 150, tok))) return;
  for (const s of ch.stops) {
    if (s.u < fromU - 0.5) continue;
    if (!(await glide(view.u, s.u, tok))) return;
    if (s.kind === "draft" && !(await wait(900, tok))) return;
  }
  if (!(await glide(view.u, ch.total, tok))) return;
  view.playing = false;
  view.stop = null;
  setPlayIcon();
  setU(ch.total);
}

function stopPlay() {
  playTok++;
  if (!view.playing) return;
  view.playing = false;
  view.stop = null;
  setPlayIcon();
  if (view.chain) setU(view.chain.total);
}

function forkU(ch) {
  let u = ch.total;
  for (const s of ch.segs) if (s.kind === "link") u = s.u0;
  return u;
}

/* ---------- Pointing at the tree ---------- */

function hitTest(clientX, clientY) {
  const L = view.L;
  if (!L) return null;
  const r = $("tree").getBoundingClientRect();
  const px = clientX - r.left;
  const py = clientY - r.top;
  if (L.edit) return hitTestEdit(px, py);
  let lane = null;
  for (const b of L.list) {
    const ln = L.lanes[b.id];
    if (Math.abs(py - ln.y) <= L.pitch / 2 && (!lane || Math.abs(py - ln.y) < Math.abs(py - lane.y))) lane = ln;
  }
  if (!lane) return null;
  const left = lane.hasStart ? lane.xs - L.D / 2 : lane.x0;
  if (px < left - 8 || px > L.xR + L.F / 2 + 8) return null;
  const cands = [];
  if (lane.hasStart) {
    cands.push({ kind: lane.root ? "noise" : "draft", bid: lane.b.id, step: lane.root ? 0 : Number(lane.b.edit_step), x: lane.xs, y: lane.y, src: lane.startSrc });
  }
  for (const k of lane.keys) {
    cands.push({ kind: k.fin ? "final" : "frame", bid: lane.b.id, step: k.step, x: k.x, y: lane.y, src: k.src, latent: k.latent, mark: !k.fin && k.x >= lane.x0 });
  }
  let best = null;
  for (const c of cands) if (!best || Math.abs(c.x - px) < Math.abs(best.x - px)) best = c;
  return best;
}

function setHover(hit) {
  view.hover = hit;
  const ghost = $("ghost");
  if (hit && hit.mark) {
    ghost.hidden = false;
    ghost.style.transform = `translate(${hit.x}px,${hit.y}px)`;
  } else {
    ghost.hidden = true;
  }
  if (hit) present(hit);
  else present(view.stop);
}

function selectBranch(bid, animate = true) {
  if (!state.tree || !state.tree.branches[bid]) return;
  const changed = bid !== state.selected;
  state.selected = bid;
  if (changed) {
    state.draft = null;
    if (state.tree.task === "ti2i") state.forkTarget = null;
  }
  playTok++;
  view.playing = false;
  view.stop = null;
  renderChain();
  renderEdit();
  renderControls();
  if (changed && animate) play(forkU(view.chain));
  else play(Infinity);
}

function renderForkMark() {
  const mark = $("forkMark");
  const ft = state.forkTarget;
  const ln = ft && view.L ? view.L.lanes[ft.branchId] : null;
  if (!state.live || !ln || view.L.edit) {
    mark.hidden = true;
    return;
  }
  mark.hidden = false;
  mark.style.transform = `translate(${view.L.x(ft.step)}px,${ln.y}px)`;
}

function setForkTarget(hit) {
  state.forkTarget = { branchId: hit.bid, step: hit.step, src: hit.src };
  state.draft = null;
  renderForkMark();
  renderControls();
  renderEdit();
  $("humanInstrInput").focus({ preventScroll: true });
}

/* ---------- Hero ---------- */

function renderHero() {
  const tree = state.tree;
  const ti2i = isTi2i();
  const title = $("heroTitle");
  const hasPrompt = hasTree() && Boolean(tree.prompt);
  const text = hasPrompt ? tree.prompt : (IS_STUDIO_APP ? "" : "Code as Pixels");
  const bbName = hasTree() && tree.backbone ? ` · ${backboneLabel(tree.backbone)}` : "";
  $("heroEyebrow").textContent = (ti2i ? "Edit Instruction" : "Prompt") + bbName;
  $("heroEyebrow").hidden = !hasPrompt;
  title.hidden = IS_STUDIO_APP && !hasPrompt;
  if (title.textContent !== text) {
    title.textContent = text;
    title.dataset.len = text.length > 46 ? "l" : text.length > 26 ? "m" : "s";
    if (!REDUCED && title.animate && text) {
      title.animate([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], { duration: 600, easing: "cubic-bezier(.28,.11,.32,1)" });
    }
  }

  const hasT2i = state.cases.some((c) => (c.task || "t2i") === "t2i");
  const hasTi2i = state.cases.some((c) => (c.task || "t2i") === "ti2i");
  const seg = $("taskSeg");
  if (seg) {
    seg.hidden = !(state.live || (hasT2i && hasTi2i));
    for (const btn of seg.children) btn.setAttribute("aria-pressed", String(btn.dataset.task === state.task));
  }

  const taskCases = (hasT2i && hasTi2i) ? state.cases.filter((c) => (c.task || "t2i") === state.task) : state.cases;
  const bbs = new Set(taskCases.map((c) => String(c.backbone || "flux").toLowerCase()));
  const multiBb = bbs.size > 1;
  if (!multiBb && state.bbFilter !== "all") state.bbFilter = "all";
  const bbWrap = $("bbFilter");
  if (bbWrap) {
    bbWrap.hidden = state.live || !multiBb;
    if (!bbWrap.hidden) {
      for (const btn of $("bbSeg").children) {
        const key = btn.dataset.bb;
        btn.hidden = key !== "all" && !bbs.has(key);
        btn.setAttribute("aria-pressed", String(key === state.bbFilter));
      }
    }
  }

  const liveBbWrap = $("liveBbWrap");
  if (liveBbWrap) {
    liveBbWrap.hidden = !state.live;
    if (state.live) {
      const curBb = String((state.config && state.config.backbone) || (tree && tree.backbone) || "flux").toLowerCase();
      for (const btn of $("liveBbSeg").children) {
        btn.setAttribute("aria-pressed", String(btn.dataset.liveBb === curBb));
      }
    }
  }

  const bbRank = (c) => {
    const i = ["flux", "qwen", "longcat", "h3"].indexOf(String(c.backbone || "flux").toLowerCase());
    return i < 0 ? 9 : i;
  };
  const shownCases = state.live ? state.cases : (state.bbFilter === "all"
    ? taskCases
    : taskCases.filter((c) => String(c.backbone || "flux").toLowerCase() === state.bbFilter)
  ).slice().sort((a, b) => bbRank(a) - bbRank(b));
  const tray = state.live ? $("savedSessions") : $("cases");
  if (state.live) $("cases").hidden = true;
  $("sessionHistory").hidden = !state.live || !shownCases.length;
  $("sessionHistorySummary").textContent = `Saved sessions (${shownCases.length})`;
  tray.hidden = state.live ? !shownCases.length : shownCases.length < 2 && !multiBb;
  if (!tray.hidden) {
    const sig = shownCases.map((c) => `${c.id}:${c.backbone || ""}:${c.thumb || ""}`).join("|");
    if (tray.dataset.sig !== sig) {
      tray.dataset.sig = sig;
      tray.innerHTML = shownCases
        .map((c, i) => {
          const brk = !state.live && i > 0 && bbRank(c) !== bbRank(shownCases[i - 1]) ? " brk" : "";
          const tag = backboneShort(c.backbone);
          const badge = state.live || multiBb ? `<em class="bb-tag ${tag.cls}">${escapeHtml(tag.text)}</em>` : "";
          return `<button class="case${brk}" type="button" data-case="${escapeHtml(c.id)}"><img src="${escapeHtml(mediaUrl(c.thumb || "", 128))}" alt="" decoding="async" draggable="false"><span>${escapeHtml(c.prompt || c.id)}</span>${badge}</button>`;
        })
        .join("");
    }
    for (const btn of tray.children) btn.setAttribute("aria-pressed", String(btn.dataset.case === state.activeCase));
  }

  $("composer").hidden = !state.live || state.task === "ti2i";
  if ($("ti2iComposer")) $("ti2iComposer").hidden = !state.live || state.task !== "ti2i";
  if (state.live && state.task !== "ti2i" && hasTree() && tree.task !== "ti2i" && tree.prompt && !$("promptInput").value) {
    $("promptInput").value = tree.prompt;
  }
  if (state.live && state.task === "ti2i" && hasTree() && tree.task === "ti2i" && tree.prompt && $("ti2iInstrInput") && !$("ti2iInstrInput").value) {
    $("ti2iInstrInput").value = tree.prompt;
  }
  const canDemo = !IS_STATIC && !state.live && state.cases.length === 0;
  $("newSessionBtn").hidden = !state.live;
  $("heroDemoBtn").hidden = !canDemo || hasTree();
  $("demoBtn").hidden = !canDemo || !hasTree();
  $("exportBtn").hidden = IS_STATIC || !hasTree();
}

/* ---------- The edit: before / after and the code ---------- */

const PY_KEYWORDS = new Set("def return import from as for in if elif else while with try except finally lambda None True False and or not class pass break continue yield raise is".split(" "));

function highlightPy(src) {
  const re = /(#[^\n]*)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?\b)|([A-Za-z_]\w*)/g;
  let out = "";
  let last = 0;
  let m;
  while ((m = re.exec(src))) {
    out += escapeHtml(src.slice(last, m.index));
    const t = escapeHtml(m[0]);
    if (m[1]) out += `<i class="c">${t}</i>`;
    else if (m[3]) out += `<i class="n">${t}</i>`;
    else if (m[4] && PY_KEYWORDS.has(m[0])) out += `<i class="k">${t}</i>`;
    else out += t;
    last = re.lastIndex;
  }
  return out + escapeHtml(src.slice(last));
}

function editViews(b, parent) {
  const at = (parent.frames || []).find((f) => Number(f.step) === Number(b.edit_step));
  const before = at ? at.preview || at.full_preview : parent.final_image;
  return {
    final: b.final_image && parent.final_image ? { before: parent.final_image, after: b.final_image } : null,
    draft: b.draft_view || b.draft ? { before, after: b.draft_view || b.draft } : null,
    mask: b.mask_overlay || b.mask ? { after: b.mask_overlay || b.mask } : null,
    heat: b.diff_vs_parent ? { after: b.diff_vs_parent } : null,
  };
}

function setCurtain(pct) {
  $("cmp").style.setProperty("--p", `${Math.max(0, Math.min(100, pct))}%`);
}

function sweepCurtain() {
  const cmp = $("cmp");
  if (REDUCED || !cmp.classList.contains("two")) return setCurtain(50);
  cmp.classList.remove("sweep");
  setCurtain(100);
  void cmp.offsetWidth;
  cmp.classList.add("sweep");
  setCurtain(50);
}

function renderEdit() {
  syncTeaser();
  const sec = $("viewer");
  const tree = state.tree;
  const b = tree && tree.branches ? tree.branches[state.selected] : null;
  const parent = b && b.parent_branch ? tree.branches[b.parent_branch] : null;
  const draft = state.live ? state.draft : null;
  if (!draft && !parent) {
    sec.dataset.edit = "0";
    return;
  }
  sec.dataset.edit = "1";

  let shown;
  let code;
  if (draft) {
    $("editTitle").textContent = draft.summary || draft.instruction || "";
    $("editLede").hidden = true;
    $("viewSeg").hidden = true;
    shown = { before: state.forkTarget ? state.forkTarget.src : "", after: `${mediaUrl(draft.overlay_image || draft.draft_image, FULL_W)}${draft.rev ? `&t=${draft.rev}` : ""}` };
    code = draft.code || "";
    if ($("draftCodeEditor").dataset.draft !== `${draft.id}:${draft.rev || 0}`) {
      $("draftCodeEditor").dataset.draft = `${draft.id}:${draft.rev || 0}`;
      $("draftCodeEditor").value = code;
    }
  } else {
    const knobs = tree.task === "ti2i" ? editKnobs(tree, b) : null;
    const lede = knobs ? editSpec(knobs) : b.instruction || "";
    $("editTitle").textContent = knobs ? editName(knobs) : b.short_summary || b.label || "";
    $("editLede").hidden = !lede;
    $("editLede").textContent = lede;
    const views = editViews(b, parent);
    if (!views[state.view]) state.view = Object.keys(views).find((k) => views[k]) || "final";
    $("viewSeg").hidden = false;
    for (const btn of $("viewSeg").children) {
      btn.disabled = !views[btn.dataset.view];
      btn.setAttribute("aria-pressed", String(btn.dataset.view === state.view));
    }
    const v = views[state.view] || {};
    shown = { before: v.before ? mediaUrl(v.before, FULL_W) : "", after: v.after ? mediaUrl(v.after, FULL_W) : "" };
    code = b.code || "";
  }

  const cmp = $("cmp");
  const sig = `${shown.before}|${shown.after}`;
  cmp.classList.toggle("two", Boolean(shown.before));
  if (cmp.dataset.sig !== sig) {
    cmp.dataset.sig = sig;
    $("cmpAfter").src = shown.after;
    if (shown.before) $("cmpBefore").src = shown.before;
    view.sweep = true;
    maybeSweep();
  }

  $("codeTile").hidden = !code.trim() && !draft;
  $("codeView").hidden = Boolean(draft);
  $("draftCodeEditor").hidden = !draft;
  $("rerunCodeBtn").hidden = !draft;
  if (!draft) $("codeVal").innerHTML = highlightPy(code);
}

function maybeSweep() {
  if (!view.sweep) return;
  const r = $("cmp").getBoundingClientRect();
  if (r.top < window.innerHeight * 0.8 && r.bottom > 0) {
    view.sweep = false;
    sweepCurtain();
  }
}

function initCurtain() {
  const cmp = $("cmp");
  let dragging = false;
  const move = (e) => {
    const r = cmp.getBoundingClientRect();
    setCurtain(((e.clientX - r.left) / Math.max(1, r.width)) * 100);
  };
  cmp.addEventListener("pointerdown", (e) => {
    if (!cmp.classList.contains("two")) return;
    dragging = true;
    cmp.classList.remove("sweep");
    cmp.setPointerCapture(e.pointerId);
    move(e);
  });
  cmp.addEventListener("pointermove", (e) => dragging && move(e));
  cmp.addEventListener("pointerup", () => { dragging = false; });
  cmp.addEventListener("pointercancel", () => { dragging = false; });
  window.addEventListener("scroll", maybeSweep, { passive: true });
}

/* ---------- Teaser: the whole idea in one take, once for each task ---------- */

// Generating: the model runs from noise, someone looks at one step's clean preview, the code repaints that preview,
// and the repainted picture is noised back up and denoised along a new branch. Editing: the code repaints the
// photograph itself and the model renders it in.
// The two examples come from the gallery and stay put while the page below moves from case to case.
const TZ_STEPS = [["prompt", 900], ["pass", 1700], ["look", 1300], ["write", 1800], ["paint", 1500], ["render", 2000], ["rest", 1500], ["back", 500]];
const tz = { trees: {}, pending: {}, ar: {}, ex: {}, settled: false, task: "", key: "", d: null, t0: 0, raf: 0, visible: false, ready: false, typedP: -1, typedC: -1, pic: "", painted: null, rev: -1, lit: {}, dots: [] };
const ease = (t) => t * t * (3 - 2 * t);
const clamp01 = (v) => Math.max(0, Math.min(1, v));
// The edit that stands for image editing in the teaser, when the gallery has it.
const TZ_FIRST = { ti2i: ["ti2i_02_bear_to_glass"] };

function teaserSnippet(code) {
  const lines = String(code || "").replace(/\t/g, "    ").split("\n");
  const at = lines.findIndex((l) => /^\s*def edit_image/.test(l));
  return lines
    .slice(Math.max(0, at))
    .filter((l) => l.trim() && !/^\s*(import|from)\s/.test(l))
    .slice(0, 24)
    .map((l) => l.replace(/^ +/, (m) => " ".repeat(Math.ceil(m.length / 2))).slice(0, 64))
    .join("\n");
}

function tzUrl(ex, rel, w) {
  if (!rel || !ex.id || /^(data:|http|\/)/.test(rel)) return mediaUrl(rel, w);
  if (STATIC_SITE) return `${STATIC_SITE}/cases/${encodeURIComponent(ex.id)}/${rel}`;
  const v = ex.tree.updated_at ? `&v=${encodeURIComponent(ex.tree.updated_at)}` : "";
  return `/media-case/${encodeURIComponent(ex.id)}/${rel}?w=${w}${v}`;
}

// The source and the first edit on the way to the chosen result.
function tzPick(tree) {
  if (!tree || !tree.branches) return null;
  const chain = chainOf(tree, tree.branches[tree.selected_branch] ? tree.selected_branch : tree.root_branch);
  if (chain.length > 1) return chain;
  const kid = Object.values(tree.branches).find((br) => br.parent_branch === tree.root_branch);
  return kid ? [tree.branches[tree.root_branch], kid] : null;
}

function tzFetch(id) {
  if (tz.pending[id]) return;
  const url = STATIC_SITE
    ? `${STATIC_SITE}/cases/${encodeURIComponent(id)}/tree.json`
    : `/media-case/${encodeURIComponent(id)}/tree.json?t=1`;
  tz.pending[id] = fetch(url)
    .then((r) => (r.ok ? r.json() : null))
    .then((tree) => {
      tz.trees[id] = tree && tree.branches ? tree : null;
      if (STATIC_SITE && tz.trees[id]) {
        state.staticGallery = state.staticGallery || {};
        state.staticGallery[id] = tz.trees[id];
      }
      syncTeaser();
    })
    .catch(() => {
      tz.trees[id] = null;
      syncTeaser();
    });
}

function syncTeaser() {
  if (IS_STUDIO_APP) {
    for (const id of ["teaser", "how", "mix", "caps", "bench"]) {
      const el = $(id);
      if (el) el.hidden = true;
    }
    return;
  }
  if (hasTree() && state.activeCase) tz.trees[state.activeCase] = state.tree;
  const ex = {};
  let waiting = !state.cases.length;
  if (state.cases.length) {
    for (const task of ["t2i", "ti2i"]) {
      const lead = TZ_FIRST[task] || [];
      const order = state.cases.slice().sort((a, c) => lead.includes(c.id) - lead.includes(a.id));
      for (const c of order) {
        if ((c.task || "t2i") !== task || (c.n_branches || 0) < 2) continue;
        const tree = (state.staticGallery && state.staticGallery[c.id]) || tz.trees[c.id];
        if (tree === undefined) waiting = true;
        if (!tree) tzFetch(c.id);
        else if (!tzPick(tree)) continue;
        else ex[task] = { id: c.id, tree };
        break;
      }
    }
  } else if (hasTree() && tzPick(state.tree)) {
    ex[state.tree.task === "ti2i" ? "ti2i" : "t2i"] = { id: null, tree: state.tree };
  }
  tz.ex = ex;
  tz.settled = !waiting;
  // Both tasks are on the page at once; the teaser takes turns between them.
  if (!ex[tz.task]) tz.task = ex.t2i ? "t2i" : ex.ti2i ? "ti2i" : "";
  buildTeaser();
  buildFlow("t2i");
  buildFlow("ti2i");
  buildMix();
  buildCaps();
  buildBench();
  for (const a of $("navLinks").children) {
    const sec = $(a.getAttribute("href").slice(1));
    a.hidden = !sec || sec.hidden;
  }
}

// Bars where the code will be written: they breathe until the line they stand for is typed.
function tzGhost(rows) {
  const el = $("tzGhost");
  el.innerHTML = rows.map((r, j) => `<i style="--j:${j};--i:${r.ind};--w:${r.w}"></i>`).join("");
  el.style.setProperty("--ln", "0");
}

// On the blog the page opens before its examples arrive: the title is up at once, and the figure idles.
function tzIdle() {
  $("tzFig").classList.add("wait");
  $("tzPrompt").textContent = "";
  $("tzPrompt").classList.add("on");
  $("tzCode").textContent = "";
  $("tzCodeBox").classList.remove("on");
  $("tzCodeBox").classList.add("idle");
  tzGhost([20, 27, 32, 24, 34, 29, 18, 31, 22].map((w, j) => ({ ind: j ? 2 : 0, w })));
  $("tzImg").src = noiseUrl(42);
}

// Width over height of an example's picture; 0 until a photograph has told us its size.
function tzAspect(ex) {
  const tree = ex.tree;
  const fit = (r) => Math.max(0.75, Math.min(2, r || 1));
  if (tree.task !== "ti2i") return fit(tree.width && tree.height ? tree.width / tree.height : 1);
  const key = `${ex.id || ""}|${tree.updated_at || ""}`;
  if (tz.ar[key] === undefined) {
    tz.ar[key] = 0;
    const root = tree.branches[tree.root_branch];
    const im = new Image();
    im.onload = () => {
      if (!im.naturalHeight) return;
      tz.ar[key] = fit(im.naturalWidth / im.naturalHeight);
      tzShape();
      buildMix();
    };
    im.src = tzUrl(ex, (root && root.final_image) || "", THUMB_W);
  }
  return tz.ar[key];
}

function tzShape() {
  const fig = $("tzFig");
  const cur = tz.ex[tz.task] ? tzAspect(tz.ex[tz.task]) : 0;
  fig.style.setProperty("--ar", String(cur || 1));
  // Room for the taller of the two, so the page below stays still when they take turns.
  const all = ["t2i", "ti2i"].map((k) => (tz.ex[k] ? tzAspect(tz.ex[k]) : 0)).filter(Boolean);
  fig.style.setProperty("--arm", String(all.length ? Math.min(...all) : cur || 1));
}

function buildTeaser() {
  const sec = $("teaser");
  const ex = tz.ex[tz.task];
  const chain = ex ? tzPick(ex.tree) : null;
  if (!chain) {
    const waiting = Boolean(STATIC_SITE) && !tz.settled;
    sec.hidden = !waiting;
    if (waiting && tz.key !== "wait") tzIdle();
    tz.key = waiting ? "wait" : "";
    tz.d = null;
    return;
  }
  const tree = ex.tree;
  const root = chain[0];
  const b = chain[1];
  sec.hidden = false;
  $("tzFig").classList.remove("wait");
  tzShape();
  const W = Math.floor($("tzRail").clientWidth);
  const key = `${tz.task}|${ex.id || ""}|${tree.updated_at || ""}|${b.id}|${W}`;
  if (W <= 0 || key === tz.key) return;
  tz.key = key;

  const T = tree.steps || 50;
  const sg = Array.isArray(tree.sigmas) && tree.sigmas.length > T && tree.sigmas[0] > 0 ? tree.sigmas : null;
  const sig = (k) => {
    const c = Math.max(0, Math.min(T, k));
    if (!sg) return 1 - c / T;
    const lo = Math.floor(c);
    const hi = Math.min(T, lo + 1);
    return (sg[lo] + (sg[hi] - sg[lo]) * (c - lo)) / sg[0];
  };
  const x0 = 11;
  const x1 = W - 11;
  const x = (k) => x0 + (0.5 * (k / T) + 0.5 * (1 - sig(k))) * (x1 - x0);
  const xs = Array.from({ length: T + 1 }, (_, k) => x(k));
  const stepAt = (px) => {
    let k = 0;
    while (k < T && xs[k + 1] <= px) k++;
    return k >= T ? T : k + (xs[k + 1] > xs[k] ? (px - xs[k]) / (xs[k + 1] - xs[k]) : 0);
  };
  const n = (v) => Math.round(v * 10) / 10;
  const ti2i = tree.task === "ti2i";
  const draft = tzUrl(ex, b.draft_view || b.draft || b.final_image || "", FRAME_W);
  const fin = tzUrl(ex, b.final_image || "", FULL_W);
  const maskKey = `tz|${ex.id || ""}|${tree.updated_at || ""}|${b.id}`;
  const d = { pass: !ti2i, x0, x1, yA: ti2i ? 28 : 12, yB: ti2i ? 28 : 44, draft, fin, link: null, renders: true, sigAt: (px) => sig(stepAt(px)) };
  d.maskv = b.mask ? veilMake(maskKey, tree.seed, tzUrl(ex, b.mask, 256), 144) : null;
  if (ti2i) {
    // A photograph is handed in, so there is no first pass: the code paints on the photograph,
    // and the model only comes in at the edit's start step, with noise where the mask is.
    const knobs = editKnobs(tree, b);
    const src = tzUrl(ex, root.final_image || "", FULL_W);
    d.renders = knobs.mode !== "code_only";
    d.framesA = [{ x: x0, src }];
    d.seen = src;
    d.xe = d.xr = d.renders ? n(x(knobs.s)) : x1;
    d.framesB = [{ x: d.xr, src: draft }, { x: (d.xr + x1) / 2, src: fin }];
    d.noise = knobs.sigma * (1 - knobs.lam);
    d.veil = d.maskv;
  } else {
    // The same grain as the step-0 picture, laid over every later step by that step's noise level.
    const frames = (br) => (br.frames || [])
      .filter((f) => f.preview || f.full_preview)
      .map((f) => {
        const step = Number(f.step);
        return { step, x: n(x(step)), src: step >= T ? tzUrl(ex, br.final_image || f.full_preview || f.preview, FULL_W) : tzUrl(ex, f.preview || f.full_preview, FRAME_W) };
      })
      .sort((a, c2) => a.step - c2.step);
    const fa = frames(root);
    const es = Number(b.edit_step) || 0;
    const rs = Number(b.reentry_step ?? b.edit_step) || 0;
    const at = fa.find((f) => f.step === es);
    d.framesA = [{ step: 0, x: x0, src: noiseUrl(tree.seed) }, ...fa];
    d.seen = at ? at.src : tzUrl(ex, root.final_image || "", FULL_W);
    d.xe = n(x(es));
    d.xr = n(x(rs));
    d.se = sig(es);
    d.sr = sig(rs);
    d.framesB = [{ x: d.xr, src: draft }, ...frames(b).filter((f) => f.x > d.xr + 1)];
    d.veil = veilMake(`tz|full|${tree.seed}`, tree.seed, "", 64);
    const ym = (d.yA + d.yB) / 2;
    d.link = linkGeom(d.xe, d.yA, Math.abs(d.xe - d.xr) < 1 ? `M${d.xe} ${d.yA}V${d.yB}` : `M${d.xe} ${d.yA}C${d.xe} ${ym + 10} ${d.xr} ${ym - 10} ${d.xr} ${d.yB}`);
  }

  const who = b.author === "human" ? "human" : "ai";
  const pathB = `M${d.xr} ${d.yB}H${x1}`;
  let dim = "";
  let lit = "";
  let dots = "";
  if (d.pass) {
    const pathA = `M${x0} ${d.yA}H${x1}`;
    dim += `<path class="rail" d="${pathA}"/><path class="rail" d="${d.link.d}"/><path class="rail" d="${pathB}"/>`;
    lit += `<path class="lit a-base" data-l="a" d="${pathA}" pathLength="${x1 - x0}" visibility="hidden"/><path class="lit a-${who}" data-l="l" d="${d.link.d}" pathLength="${Math.max(d.link.len, 0.01)}" visibility="hidden"/>`;
    for (const f of d.framesA) if (f.x > x0 + 6 && f.x < x1 - 6) dots += `<circle class="dot a-base" data-l="a" data-x="${f.x}" cx="${f.x}" cy="${d.yA}" r="4"/>`;
    for (const f of d.framesB) if (f.x > d.xr + 6 && f.x < x1 - 6) dots += `<circle class="dot a-${who}" data-l="b" data-x="${f.x}" cx="${f.x}" cy="${d.yB}" r="4"/>`;
  } else {
    dim += `<path class="rail" d="M${x0} ${d.yB}H${x1}"/>`;
  }
  if (x1 - d.xr > 1) lit += `<path class="lit a-${who}" data-l="b" d="${pathB}" pathLength="${x1 - d.xr}" visibility="hidden"/>`;
  const svg = $("tzSvg");
  svg.setAttribute("width", W);
  svg.setAttribute("height", 56);
  svg.setAttribute("viewBox", `0 0 ${W} 56`);
  svg.innerHTML = `${dim}<g class="tz-lit">${lit}</g>${dots}`;
  tz.lit = {};
  for (const el of svg.querySelectorAll(".lit")) tz.lit[el.dataset.l] = el;
  tz.dots = Array.from(svg.querySelectorAll(".dot"));

  d.prompt = tree.prompt || "";
  d.code = teaserSnippet(b.code);
  tzGhost(d.code.split("\n").slice(0, 14).map((l) => {
    const ind = l.length - l.trimStart().length;
    return { ind, w: Math.min(l.length - ind, 56) };
  }));
  $("tzWho").textContent = b.author === "human" ? "A person" : "Coding agent";
  $("tzModel").textContent = backboneLabel(tree.backbone);
  $("tzOk").innerHTML = ICON.check;
  $("tzDraft").src = draft;
  $("tzTokImg").src = d.seen;
  tz.d = d;
  tz.typedP = tz.typedC = -1;
  tz.pic = "";
  tz.painted = null;
  tz.ready = false;
  tzApply(0, 0);
  settle([...d.framesA, ...d.framesB].map((f) => f.src).concat(d.seen, fin), 1500).then(() => {
    if (tz.key !== key) return;
    tz.ready = true;
    tz.t0 = performance.now();
    if (REDUCED) tzApply(6, 1);
    else if (tz.visible && !tz.raf) tz.raf = requestAnimationFrame(tzFrame);
  });
}

function tzFrame(now) {
  tz.raf = 0;
  const d = tz.d;
  if (!d || !tz.ready || !tz.visible || $("teaser").hidden) return;
  const steps = d.pass ? TZ_STEPS : TZ_STEPS.filter((st) => st[0] !== "pass");
  const total = steps.reduce((a, st) => a + st[1], 0);
  let t = now - tz.t0;
  if (t >= total) {
    tz.t0 = now;
    t = 0;
    const other = tz.task === "t2i" ? "ti2i" : "t2i";
    if (tz.ex[other]) {
      tz.task = other;
      buildTeaser();
      return;
    }
  }
  let k = 0;
  while (t >= steps[k][1]) t -= steps[k++][1];
  tzApply(TZ_STEPS.indexOf(steps[k]), t / steps[k][1]);
  tz.raf = requestAnimationFrame(tzFrame);
}

// Step i of TZ_STEPS, f of the way through it.
function tzApply(i, f) {
  const d = tz.d;
  if (!d) return;
  const fig = $("tzFig");
  const set = (k, v) => fig.style.setProperty(k, String(Math.round(v * 1000) / 1000));
  const fade = i === 7 ? 1 - ease(f) : 1;

  const np = i === 0 ? Math.round(d.prompt.length * clamp01(f / 0.85)) : d.prompt.length;
  if (np !== tz.typedP) {
    tz.typedP = np;
    $("tzPrompt").textContent = d.prompt.slice(0, np);
  }
  const nc = i < 3 ? 0 : i === 3 ? Math.round(d.code.length * clamp01(f / 0.92)) : d.code.length;
  if (nc !== tz.typedC) {
    tz.typedC = nc;
    $("tzCode").textContent = d.code.slice(0, nc);
    $("tzGhost").style.setProperty("--ln", String(nc ? d.code.slice(0, nc).split("\n").length : 0));
  }
  $("tzCodeBox").classList.toggle("idle", i < 3);
  $("tzPrompt").classList.toggle("on", i === 0);
  $("tzCodeBox").classList.toggle("on", i === 3);
  $("tzStage").classList.toggle("on", i === 1 || i === 5);
  set("--txt", fade);
  set("--box", i === 0 ? ease(clamp01(f / 0.35)) : fade);

  // Where the playhead is, how much of each rail is lit, which picture is up, and how much noise is on it.
  const at = (list, px) => {
    let cur = list[0];
    for (const fr of list) if (fr.x <= px + 0.5) cur = fr;
    return cur.src;
  };
  let kx = d.x0;
  let ky = d.yA;
  let litA = 0;
  let litL = 0;
  let litB = 0;
  let haze = 0;
  let pic = d.framesA[0].src;
  if (i === 1) {
    kx = d.x0 + (d.x1 - d.x0) * f;
    litA = kx - d.x0;
    pic = at(d.framesA, kx);
    haze = d.sigAt(kx);
  } else if (i >= 2) {
    // Back to the step that gets edited. What is looked at and painted on is that step's clean preview, so the
    // noise lifts as soon as the playhead gets there and stays off until the edit goes back into the model.
    const g = i === 2 ? ease(clamp01(f / 0.36)) : 1;
    kx = d.pass ? d.x1 + (d.xe - d.x1) * g : d.x0;
    litA = d.pass ? kx - d.x0 : 0;
    pic = d.pass && g < 1 ? at(d.framesA, kx) : d.seen;
    if (d.pass) haze = g < 1 ? d.sigAt(kx) : i === 2 ? d.se * (1 - ease(clamp01((f - 0.36) / 0.18))) : 0;
  }
  if (i >= 5) {
    const lenL = d.link ? d.link.len : 0;
    const lenB = d.x1 - d.xr;
    // Down the fork the clean draft is noised up to the step it re-enters at; the new branch then denoises it.
    const cut = lenL ? 0.26 : 0;
    const down = i === 5 && cut ? ease(clamp01(f / cut)) : 1;
    litL = lenL * down;
    litB = (i === 5 ? clamp01((f - cut) / (0.92 - cut)) : 1) * lenB;
    if (down < 1) {
      const p = d.link.at(down);
      kx = p.x;
      ky = p.y;
      pic = d.draft;
      haze = d.sr * down;
    } else {
      const run = lenB > 1 ? litB / lenB : 1;
      kx = d.xr + litB;
      ky = d.yB;
      pic = i > 5 || !d.renders ? d.fin : at(d.framesB, kx);
      if (i > 5 || !d.renders) haze = 0;
      else if (d.pass) haze = d.sigAt(kx);
      else haze = litB > 0 ? Math.min(1, run * 8) * (1 - run) * Math.min(1, d.noise) : 0;
    }
  }
  if (pic !== tz.pic) {
    tz.pic = pic;
    $("tzImg").src = pic;
  }

  const light = (el, amount, len) => {
    if (!el) return;
    el.setAttribute("visibility", amount > 0.5 ? "visible" : "hidden");
    el.setAttribute("stroke-dasharray", `${amount} ${len + 8}`);
  };
  light(tz.lit.a, litA, d.x1 - d.x0);
  light(tz.lit.l, litL, d.link ? d.link.len : 0);
  light(tz.lit.b, litB, d.x1 - d.xr);
  for (const dot of tz.dots) {
    const dx = Number(dot.dataset.x);
    dot.classList.toggle("on", dot.dataset.l === "a" ? dx <= d.x0 + litA + 0.5 : litB > 0 && dx <= d.xr + litB + 0.5);
  }
  $("tzKnob").style.transform = `translate(${kx}px,${ky}px)`;
  set("--knob", ((d.pass && i >= 1) || (d.renders && i >= 5)) && i <= 6 ? 1 : 0);

  // The draft is wiped in over the clean preview it edits and held there; from the render on, the picture
  // underneath carries it.
  set("--draft", i === 4 ? 1 : 0);
  set("--wipe", i === 4 ? ease(clamp01((f - 0.28) / 0.36)) : 0);
  set("--wiping", i === 4 && f > 0.28 && f < 0.63 ? 1 : 0);

  const box = d.maskv && d.maskv.box;
  const ring = box && box.frac < 0.5 ? (i === 2 ? clamp01((f - 0.5) / 0.25) : i === 3 ? 1 : i === 4 ? 1 - clamp01((f - 0.28) / 0.22) : 0) : 0;
  set("--ring", ring);
  if (box) {
    fig.style.setProperty("--rx", `${box.cx * 100}%`);
    fig.style.setProperty("--ry", `${box.cy * 100}%`);
    fig.style.setProperty("--rd", `${Math.max(16, Math.min(72, box.d * 118))}%`);
  }

  if (d.veil && (tz.painted !== d.veil || tz.rev !== d.veil.rev)) {
    tz.painted = d.veil;
    tz.rev = d.veil.rev;
    const cv = $("tzVeil");
    cv.width = d.veil.canvas.width;
    cv.height = d.veil.canvas.height;
    cv.getContext("2d").drawImage(d.veil.canvas, 0, 0);
  }
  set("--veil", d.veil ? clamp01(haze) : 0);
  set("--ok", i === 6 ? clamp01(f / 0.15) : i === 7 ? fade : 0);

  // What changes hands: the picture goes to whoever writes the code, the code comes back to the picture.
  const tok = $("tzToken");
  const kind = i === 2 && f > 0.55 ? "pic" : i === 4 && f < 0.28 ? "code" : "";
  if (!kind) {
    tok.style.opacity = 0;
    return;
  }
  const tt = kind === "pic" ? clamp01((f - 0.55) / 0.42) : clamp01(f / 0.28);
  const fr = fig.getBoundingClientRect();
  const a = $("tzStage").getBoundingClientRect();
  const c = $("tzCodeBox").getBoundingClientRect();
  const ps = [a.left - fr.left + a.width * (box && box.frac < 0.5 ? box.cx : 0.5), a.top - fr.top + a.height * (box && box.frac < 0.5 ? box.cy : 0.5)];
  const pc = [c.left - fr.left + c.width / 2, c.top - fr.top + c.height / 2];
  const from = kind === "pic" ? ps : pc;
  const to = kind === "pic" ? pc : ps;
  const e = ease(tt);
  tok.dataset.kind = kind;
  tok.style.transform = `translate(${from[0] + (to[0] - from[0]) * e}px,${from[1] + (to[1] - from[1]) * e}px) scale(${kind === "pic" ? 1.15 - 0.3 * e : 0.9 + 0.2 * Math.sin(Math.PI * e)})`;
  tok.style.opacity = Math.min(1, Math.sin(Math.PI * tt) * 3);
}

function initTeaser() {
  const sec = $("teaser");
  new ResizeObserver(() => buildTeaser()).observe($("tzRail"));
  if (STATIC_SITE) buildTeaser();
  if (!("IntersectionObserver" in window)) {
    tz.visible = true;
    return;
  }
  new IntersectionObserver((entries) => {
    const was = tz.visible;
    tz.visible = entries[entries.length - 1].isIntersecting;
    if (!tz.visible || was) return;
    tz.t0 = performance.now();
    if (!REDUCED && tz.ready && !tz.raf) tz.raf = requestAnimationFrame(tzFrame);
  }, { threshold: 0.2 }).observe(sec);
}

/* ---------- The pipeline, drawn on the trajectory itself ---------- */

// Noise sits top left and clean pictures sit on the dotted line. A first pass bends down from one to the other; at an
// anchor its tangent, followed to the line, is the preview of that step. The model writes code on one preview, the
// code's output is noised back up to an earlier step, and a second path forks off the first one there and runs to
// the result. An edit of a photograph has no first pass: the photo is already on the line, and its draft is noised
// up once. Arrows are what the agent does; the two curves without arrowheads are the model denoising.
const FLOW_FIRST = { ti2i: ["ti2i_02_bear_to_glass"] };
const flow = { figs: {}, raf: 0, t0: 0, visible: false };

function flowExample(task) {
  for (const id of FLOW_FIRST[task] || []) {
    if (!state.cases.some((c) => c.id === id)) continue;
    const tree = (state.staticGallery && state.staticGallery[id]) || tz.trees[id];
    if (tree === undefined) tzFetch(id);
    if (tree && tzPick(tree)) return { id, tree };
    if (tree === undefined) return null;
  }
  return tz.ex[task] || null;
}

function flowSpec(ex, task) {
  const tree = ex.tree;
  const chain = tzPick(tree);
  const root = chain[0];
  const b = chain[1];
  const T = tree.steps || 50;
  const spec = {
    task,
    T,
    ask: tree.prompt || "",
    code: teaserSnippet(b.code).split("\n").slice(0, 8).join("\n"),
    draft: tzUrl(ex, b.draft_view || b.draft || b.final_image || "", FRAME_W),
    result: tzUrl(ex, b.final_image || "", FRAME_W),
    noise: noiseUrl(tree.seed),
    model: backboneLabel(tree.backbone),
  };
  if (task === "ti2i") {
    const k = editKnobs(tree, b);
    spec.source = tzUrl(ex, root.final_image || "", FRAME_W);
    spec.sigma = Math.max(0.3, Math.min(0.72, k.sigma));
    spec.back = k.mode === "code_only" ? "No diffusion steps" : `Noise it to step ${k.s}`;
    spec.wrote = "Code written on the photo";
    return spec;
  }
  const fr = (root.frames || []).filter((f) => (f.preview || f.full_preview) && Number(f.step) < T).sort((a, c) => Number(a.step) - Number(c.step));
  const es = Number(b.edit_step) || 0;
  const near = (want, skip) => fr.filter((f) => !skip.includes(f)).sort((a, c) => Math.abs(a.step - want) - Math.abs(c.step - want))[0];
  const mid = near(es, []);
  // The previews on the way to it, from the earliest one kept. Each is drawn under the noise still left at its step,
  // put on by hand: heavy, then lighter, then none on the one the model looked at.
  const before = mid ? fr.filter((f) => Number(f.step) < Number(mid.step)) : [];
  const lo = before[0] || (mid && near(mid.step / 2, [mid]));
  const hi = before.length > 1
    ? before.slice(1).sort((a, c) => Math.abs(a.step - (Number(lo.step) + Number(mid.step)) / 2) - Math.abs(c.step - (Number(lo.step) + Number(mid.step)) / 2))[0]
    : mid && near((Number(mid.step) + T) / 2, [mid, lo]);
  spec.picks = [lo, mid, hi].filter(Boolean).sort((a, c) => a.step - c.step).map((f) => ({ step: Number(f.step), src: tzUrl(ex, f.preview || f.full_preview, FRAME_W), picked: f === mid, noise: mid && f.step < mid.step ? 0.85 * (1 - f.step / mid.step) : 0 }));
  spec.rs = Number(b.reentry_step ?? b.edit_step) || 0;
  spec.first = tzUrl(ex, root.final_image || "", FRAME_W);
  spec.back = `Rewind to step ${spec.rs}`;
  spec.wrote = mid ? `Code written on step ${mid.step}'s preview` : "Code written on the preview";
  return spec;
}

function buildFlow(task) {
  const col = $(task);
  const fig = $(task === "ti2i" ? "flowTi2i" : "flowT2i");
  const ex = flowExample(task);
  const st = flow.figs[task] || (flow.figs[task] = { key: "", total: 0 });
  col.hidden = !ex || !tzPick(ex.tree);
  if (col.hidden) st.key = "";
  $("how").hidden = $("t2i").hidden && $("ti2i").hidden;
  if (col.hidden) return;
  const W = Math.floor(fig.clientWidth);
  const key = `${ex.id || ""}|${ex.tree.updated_at || ""}|${W}`;
  if (W <= 0 || key === st.key) return;
  st.key = key;
  const s = flowSpec(ex, task);
  $(task === "ti2i" ? "flowAskTi2i" : "flowAskT2i").innerHTML = (s.source ? `<img src="${escapeHtml(s.source)}" alt="">` : "") + `<span>${escapeHtml(s.ask)}</span>`;

  // Top band: the trajectory and its previews. Bottom band: the code and what it painted. The edit goes back up the
  // left edge. A narrow figure stacks the code over its output.
  const big = W >= 480;
  const n = (v) => Math.round(v * 10) / 10;
  const m = big ? 14 : 10;
  const nt = big ? 52 : 44;
  const nx = m + 18 + nt / 2;
  const ny = nt / 2 + 4;
  const yb = big ? 178 : 150;
  const R = big ? Math.round(Math.max(96, Math.min(124, W * 0.205))) : 84;
  const xf = W - R - (big ? 62 : 46);
  const th = big ? Math.round(Math.max(40, Math.min(60, (xf - nx) * 0.22 - 14))) : 44;
  const ry = big ? 146 : 118;
  const end = { x: W - R - 10, y: ry };
  const op = big ? 148 : 116;
  const y2 = big ? 292 : 236;
  const out = big ? { x: m + 22, y: y2 } : { x: m + 20, y: y2 + 132 + 32 };
  const code = big ? { x: out.x + op + 44, y: y2, w: W - out.x - op - 44, h: op } : { x: m + 20, y: y2, w: W - m - 20, h: 132 };
  const H = big ? y2 + op + 36 : out.y + op + 8;
  // The first pass leaves the noise heading down and lands along the line; its tangent at t meets the line at land.
  const at = (t) => ({ x: nx + (xf - nx) * t * t, y: ny + (yb - ny) * (2 * t - t * t), land: nx + (xf - nx) * t });
  const drawn = (t) => {
    let all = 0;
    let upto = 0;
    let p = at(0);
    for (let i = 1; i <= 40; i++) {
      const q = at(i / 40);
      all += Math.hypot(q.x - p.x, q.y - p.y);
      if (i / 40 <= t + 1e-6) upto = all;
      p = q;
    }
    return upto / all;
  };
  const box = (x, y, w, h) => `left:${n(x)}px;top:${n(y)}px;width:${n(w)}px;height:${n(h)}px`;
  const head = (x, y, dx, dy) => `M${n(x - 6 * dy - 7 * dx)} ${n(y - 6 * dx - 7 * dy)}L${n(x)} ${n(y)}L${n(x + 6 * dy - 7 * dx)} ${n(y + 6 * dx - 7 * dy)}`;

  let svg = "";
  let dots = "";
  let html = "";
  const rail = (d) => (svg += `<path class="rail" d="${d}"/>`);
  const lit = (d, cls, t0, dur) => (svg += `<path class="lit draw ${cls}" pathLength="1" d="${d}" style="--at:${t0};--dur:${dur}"/>`);
  const pic = (src, x, y, w, t0, cls = "") => (html += `<img class="flow-pic ${cls}" src="${escapeHtml(src)}" alt="" style="${box(x, y, w, w)};--at:${t0}">`);
  const note = (text, x, y, t0, cls = "") => (html += `<span class="flow-note ${cls}" style="left:${n(x)}px;top:${n(y)}px;--at:${t0}">${escapeHtml(text)}</span>`);

  svg += `<path class="flow-zero" d="M${m + 18} ${yb}H${W - R - 8}"/>`;
  pic(s.noise, nx - nt / 2, ny - nt / 2, nt, 0);

  let t = 0.3;
  let seen = null;
  let B;
  let dir;
  if (task === "ti2i") {
    const ps = th + 10;
    const px = nx + (xf - nx) * (big ? 0.36 : 0.3);
    rail(`M${nx} ${ny}L${n(px)} ${yb}`);
    dots += `<circle class="flow-land" cx="${n(px)}" cy="${yb}" r="2.5"/>`;
    pic(s.source, px - ps / 2, yb + 8, ps, t);
    note("Photo", px + ps / 2 + 10, yb + 8 + ps / 2 - 11, t);
    seen = { x: px, y: yb + 8 + ps + 5 };
    B = { x: px + (nx - px) * s.sigma, y: yb + (ny - yb) * s.sigma };
    dir = { x: px - nx, y: yb - ny };
    t += 0.5;
  } else {
    let picks = s.picks;
    if (!big && picks.length > 2) {
      const i = picks.findIndex((p) => p.picked);
      picks = i === picks.length - 1 ? [picks[0], picks[i]] : [picks[Math.max(0, i)], picks[picks.length - 1]];
    }
    const ts = (big ? [0.2, 0.42, 0.64] : [0.22, 0.54]).slice(0, picks.length);
    const anchors = picks.map((p, i) => ({ ...p, t: ts[i] }));
    const path = `M${nx} ${ny}Q${nx} ${yb} ${xf} ${yb}`;
    rail(path);
    lit(path, "a-base", t, 1.6);
    for (const a of anchors) {
      const p = at(a.t);
      const ta = n(t + 1.6 * drawn(a.t));
      svg += `<path class="flow-ray" d="M${n(p.x)} ${n(p.y)}L${n(p.land)} ${yb}" style="--at:${ta}"/>`;
      dots += `<circle class="dot a-base on" cx="${n(p.x)}" cy="${n(p.y)}" r="4"/><circle class="flow-land" cx="${n(p.land)}" cy="${yb}" r="2.5"/>`;
      pic(a.src, p.land - th / 2, yb + 8, th, ta, a.picked ? "picked" : "");
      if (a.noise) html += `<img class="flow-pic flow-nz" src="${s.noise}" alt="" style="${box(p.land - th / 2, yb + 8, th, th)};--at:${ta};--nz:${n(a.noise * 100) / 100}">`;
      if (a.picked) seen = { x: p.land, y: yb + 8 + th + 10 };
    }
    const tf = n(t + 1.6);
    pic(s.first, xf - th / 2, yb + 8, th, tf);
    note("First pass", xf - th / 2, yb + 8 + th + 6, tf);
    if (!seen) seen = { x: xf, y: yb + 8 + th + 10 };
    const knots = [{ step: 0, t: 0 }, ...anchors, { step: s.T, t: 1 }];
    let i = 1;
    while (i < knots.length - 1 && knots[i].step < s.rs) i++;
    const a = knots[i - 1];
    const c = knots[i];
    const tb = Math.max(0.16, Math.min(0.9, a.t + (c.t - a.t) * (c.step > a.step ? clamp01((s.rs - a.step) / (c.step - a.step)) : 0)));
    const p = at(tb);
    B = { x: p.x, y: p.y };
    dir = { x: (xf - nx) * tb, y: (yb - ny) * (1 - tb) };
    t = tf + 0.4;
  }

  // Down from the picture the model looked at, into the code.
  const y1 = code.y - 9;
  const tx = Math.max(seen.x, code.x + 36);
  let w1;
  if (tx - seen.x < 2) w1 = `M${n(seen.x)} ${n(seen.y)}V${y1}`;
  else {
    const ym = n((seen.y + y1) / 2);
    const r = Math.max(0, Math.min(10, (y1 - seen.y) / 2 - 1, (tx - seen.x) / 2));
    w1 = `M${n(seen.x)} ${n(seen.y)}V${n(ym - r)}Q${n(seen.x)} ${ym} ${n(seen.x + r)} ${ym}H${n(tx - r)}Q${n(tx)} ${ym} ${n(tx)} ${n(ym + r)}V${y1}`;
  }
  w1 += head(tx, y1, 0, 1);
  rail(w1);
  lit(w1, "a-ai", t, 0.4);
  html += `<pre class="flow-code" style="${box(code.x, code.y, code.w, code.h)};--at:${n(t + 0.4)}">${escapeHtml(s.code)}</pre>`;
  if (big) note(s.wrote, code.x, code.y + code.h + 10, n(t + 0.4));
  t += 1.2;

  // The code runs, and paints.
  const oy = out.y + op / 2;
  const w2 = big
    ? `M${code.x - 7} ${oy}H${out.x + op + 9}${head(out.x + op + 9, oy, -1, 0)}`
    : `M${out.x + op / 2} ${code.y + code.h + 7}V${out.y - 9}${head(out.x + op / 2, out.y - 9, 0, 1)}`;
  rail(w2);
  lit(w2, "a-ai", t, 0.3);
  pic(s.draft, out.x, out.y, op, n(t + 0.3), "big");
  if (big) note("The code's output", out.x, out.y + op + 10, n(t + 0.3));
  else note("The code's output", out.x + op + 14, oy - 11, n(t + 0.3));
  t += 1;

  // Back up into the noise.
  const w3 = `M${out.x - 7} ${oy}H${m + 12}Q${m} ${oy} ${m} ${oy - 12}V${n(B.y + 12)}Q${m} ${n(B.y)} ${m + 12} ${n(B.y)}H${n(B.x - 14)}${head(B.x - 14, B.y, 1, 0)}`;
  rail(w3);
  lit(w3, "a-ai", t, 0.9);
  const bx = B.x + (big ? 16 : 26);
  // A late fork on a narrow figure would push its label into the result.
  note(s.back, task === "ti2i" ? bx : Math.max(m + 26, Math.min(bx, W - R - 10 - s.back.length * 8.2)), B.y - 36, t, "ai");
  t += 0.9;
  // Down again along a new path. It is a branch of the trajectory, not a step of the agent: it leaves the fork
  // along the first path's tangent and has no arrowhead.
  const run = end.x - B.x;
  const dl = Math.hypot(dir.x, dir.y) || 1;
  const ux = dir.x / dl;
  const uy = dir.y / dl;
  end.y = Math.max(end.y, Math.min(yb, n(B.y + Math.max(4, Math.min(16, (yb - B.y) / 2)))));
  const reach = Math.max(8, Math.min(run * 0.3, uy > 0.01 ? ((end.y - B.y) * 0.9) / uy : run * 0.3));
  const again = `M${n(B.x)} ${n(B.y)}C${n(B.x + ux * reach)} ${n(B.y + uy * reach)} ${n(end.x - run * 0.45)} ${end.y} ${end.x} ${end.y}`;
  rail(again);
  lit(again, "a-ai", t, 1.3);
  dots += `<circle class="dot a-ai on" cx="${n(B.x)}" cy="${n(B.y)}" r="5"/>`;
  note(s.model, W, ry - R / 2 - 30, n(t + 0.4), "end");
  t += 1.3;
  pic(s.result, W - R, ry - R / 2, R, n(t), "big");

  fig.style.height = `${Math.round(H)}px`;
  fig.innerHTML = `<svg width="${W}" height="${Math.round(H)}" viewBox="0 0 ${W} ${Math.round(H)}" aria-hidden="true">${svg}${dots}</svg>${html}`;
  st.total = t + 3.4;
  flow.t0 = performance.now();
  fig.style.setProperty("--s", "99");
  flowKick();
}

function flowKick() {
  if (!REDUCED && !flow.raf && flow.visible) flow.raf = requestAnimationFrame(flowFrame);
}

// Both figures run on one clock, so they start over together.
function flowFrame(now) {
  flow.raf = 0;
  const live = ["t2i", "ti2i"].filter((task) => flow.figs[task] && flow.figs[task].key);
  if (!flow.visible || !live.length) return;
  const total = Math.max(...live.map((task) => flow.figs[task].total));
  const s = ((now - flow.t0) / 1000) % total;
  for (const task of live) {
    const fig = $(task === "ti2i" ? "flowTi2i" : "flowT2i");
    fig.style.setProperty("--s", s.toFixed(3));
    fig.style.setProperty("--fade", String(Math.round(clamp01((total - s) / 0.5) * 100) / 100));
  }
  flow.raf = requestAnimationFrame(flowFrame);
}

function initFlow() {
  for (const task of ["t2i", "ti2i"]) new ResizeObserver(() => buildFlow(task)).observe($(task === "ti2i" ? "flowTi2i" : "flowT2i"));
  if (!("IntersectionObserver" in window)) return;
  new IntersectionObserver((entries) => {
    const was = flow.visible;
    flow.visible = entries[entries.length - 1].isIntersecting;
    if (flow.visible && !was) flow.t0 = performance.now();
    if (!flow.visible) for (const id of ["flowT2i", "flowTi2i"]) $(id).style.setProperty("--s", "99");
    flowKick();
  }, { threshold: 0.25 }).observe($("how"));
}

/* ---------- What the code changes: one before and after for each kind of edit ---------- */

const CAP_T2I = [
  ["case01_four_sheep_trumpet", "Count"],
  ["case09_qwen_checkered_cups", "Layout"],
  ["case02_five_sparkling_trumpets", "Wrong object"],
  ["case04_cookie_bears_cars", "Color and shape"],
];
const CAP_TI2I = { "subject-replace": "Replace", "subject-remove": "Remove", "subject-add": "Add", text_change: "Text", material_alter: "Material", style_change: "Style", background_change: "Background", motion_change: "Pose" };
const caps = { sig: "" };

function buildCaps() {
  const sec = $("caps");
  const want = [];
  for (const [id, name] of CAP_T2I) if (state.cases.some((c) => c.id === id)) want.push({ id, name });
  const used = new Set();
  for (const c of state.cases) {
    if ((c.task || "t2i") !== "ti2i") continue;
    const known = (state.staticGallery && state.staticGallery[c.id]) || tz.trees[c.id];
    if (known === undefined) tzFetch(c.id);
    const name = CAP_TI2I[c.category || (known && known.category)];
    if (!name || used.has(name)) continue;
    used.add(name);
    want.push({ id: c.id, name });
  }
  const tiles = [];
  for (const w of want) {
    const tree = (state.staticGallery && state.staticGallery[w.id]) || tz.trees[w.id];
    if (tree === undefined) tzFetch(w.id);
    if (!tree) continue;
    const ex = { id: w.id, tree };
    const root = tree.branches[tree.root_branch];
    const ti2i = tree.task === "ti2i";
    const after = ti2i ? tree.branches[tree.selected_branch] || tzPick(tree)[1] : (tzPick(tree) || [])[1];
    if (!root || !after || !root.final_image || !after.final_image) continue;
    tiles.push({ ...w, prompt: tree.prompt || "", before: tzUrl(ex, root.final_image, FRAME_W), after: tzUrl(ex, after.final_image, FRAME_W), kind: ti2i ? "Image editing" : "Text to image" });
  }
  sec.hidden = tiles.length < 4;
  const sig = tiles.map((x) => `${x.id}|${x.after}`).join(",");
  if (sec.hidden || sig === caps.sig) return;
  caps.sig = sig;
  $("capGrid").innerHTML = tiles
    .map((x) => `<button class="cap" type="button" data-case="${escapeHtml(x.id)}"><span class="cap-pair"><img src="${escapeHtml(x.before)}" alt="Before" loading="lazy"><img src="${escapeHtml(x.after)}" alt="After" loading="lazy"></span><b>${x.name}</b><span class="cap-ask">${escapeHtml(x.prompt)}</span></button>`)
    .join("");
}

/* ---------- One sampler: real edits, pinned on the dial where the model set it ---------- */

// v = (1 - lam) * v_tar + lam * (v_tar - v_src + v_lin): lam = 0 is SDEdit, lam = 1 is FlowEdit. Each card is one
// gallery edit at the lam it really ran with: the photo that went in, and the picture the edit ended on.
const MIX_MS = { glide: 900, hold: 2400 };
const mix = { key: "", d: null, t0: 0, raf: 0, visible: false, sd: -1, on: -2 };

// One edit per gallery case: the last sampled round on the way to its chosen result.
function mixStops() {
  const out = [];
  const add = (id, tree, b, tip) => {
    const k = editKnobs(tree, b);
    if (k.mode !== "code_only" && b.final_image && (b.draft_view || b.draft)) out.push({ id, tree, b, k, tip: tip || b });
    return out.length;
  };
  if (!state.cases.length) {
    if (hasTree() && state.tree.task === "ti2i") for (const b of editOrder(state.tree).rows) add(null, state.tree, b);
    return out;
  }
  let waiting = false;
  for (const c of state.cases) {
    if ((c.task || "t2i") !== "ti2i") continue;
    const tree = (state.staticGallery && state.staticGallery[c.id]) || tz.trees[c.id];
    if (tree === undefined) {
      waiting = true;
      tzFetch(c.id);
      continue;
    }
    const chain = tree ? tzPick(tree) || [] : [];
    for (let i = chain.length - 1; i > 0; i--) {
      const had = out.length;
      if (add(c.id, tree, chain[i], chain[chain.length - 1]) > had) break;
    }
  }
  return waiting ? null : out;
}

function buildMix() {
  const sec = $("mix");
  const all = mixStops();
  if (!all) return;
  if (!all.length) {
    sec.hidden = true;
    mix.key = "";
    mix.d = null;
    return;
  }
  sec.hidden = false;
  // Up to four, spread as far apart on the dial as the gallery allows.
  const pool = all.slice().sort((a, c) => a.k.lam - c.k.lam);
  let stops = pool;
  if (pool.length > 4) {
    stops = [pool[0], pool[pool.length - 1]];
    while (stops.length < 4) {
      let best = null;
      let gap = -1;
      for (const c of pool) {
        if (stops.includes(c)) continue;
        const g = Math.min(...stops.map((x) => Math.abs(x.k.lam - c.k.lam)));
        if (g > gap) {
          gap = g;
          best = c;
        }
      }
      stops.push(best);
    }
    stops.sort((a, c) => a.k.lam - c.k.lam);
  }
  const dial = $("mixDial");
  const W = Math.floor(dial.clientWidth);
  const key = `${stops.map((x) => `${x.id || ""}:${x.b.id}:${x.tree.updated_at || ""}`).join(",")}|${W}`;
  if (W <= 0 || key === mix.key) return;
  mix.key = key;

  $("mixCards").innerHTML = stops
    .map((x) => {
      const ex = { id: x.id, tree: x.tree };
      const root = x.tree.branches[x.tree.root_branch];
      const src = tzUrl(ex, (root && root.final_image) || "", FRAME_W);
      const fin = tzUrl(ex, x.tip.final_image || x.b.final_image, FRAME_W);
      return `<button class="cap mixc" type="button"${x.id ? ` data-case="${escapeHtml(x.id)}"` : ""} style="--lam:${x.k.lam}"><span class="cap-pair"><img src="${escapeHtml(src)}" alt="Before" loading="lazy"><img src="${escapeHtml(fin)}" alt="After" loading="lazy"></span><i class="mix-mini"></i><b>λ = ${x.k.lam.toFixed(2)}</b><span class="cap-ask">${escapeHtml(x.tree.prompt || "")}</span></button>`;
    })
    .join("");
  const cards = Array.from($("mixCards").children);
  // On a wide page the cards sit in one row under the dial, and a line ties each to its pin.
  const row = cards.length > 1 && cards.every((c) => c.offsetTop === cards[0].offsetTop);
  const n = (v) => Math.round(v * 10) / 10;
  const H = row ? 76 : 28;
  const d = { stops: stops.map((x, i) => ({ lam: x.k.lam, x: n(11 + x.k.lam * (W - 22)), el: cards[i], lead: null })) };
  let svg = `<path class="rail" d="M11 14H${W - 11}"/>`;
  if (row) {
    d.stops.forEach((st, i) => {
      const cx = n(st.el.offsetLeft - dial.offsetLeft + st.el.offsetWidth / 2);
      svg += `<path class="mix-lead" data-i="${i}" d="M${st.x} 14C${st.x} ${n(H * 0.6)} ${cx} ${n(H * 0.4)} ${cx} ${H}"/>`;
    });
  }
  for (const st of d.stops) svg += `<circle class="dot a-ai on" cx="${st.x}" cy="14" r="5"/>`;
  const el = $("mixSvg");
  el.setAttribute("width", W);
  el.setAttribute("height", H);
  el.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el.innerHTML = svg;
  for (const path of el.querySelectorAll(".mix-lead")) d.stops[Number(path.dataset.i)].lead = path;

  mix.d = d;
  mix.sd = -1;
  mix.on = -2;
  mix.t0 = performance.now();
  mixApply(0, "hold", 1);
  if (!REDUCED && mix.visible && !mix.raf) mix.raf = requestAnimationFrame(mixFrame);
}

function mixFrame(now) {
  mix.raf = 0;
  const d = mix.d;
  if (!d || !mix.visible || $("mix").hidden) return;
  const per = MIX_MS.hold + MIX_MS.glide;
  const t = (now - mix.t0) % (per * d.stops.length);
  const i = Math.floor(t / per);
  const u = t - i * per;
  // Rest on a pin, then slide to the next one.
  if (u < MIX_MS.hold) mixApply(i, "hold", u / MIX_MS.hold);
  else mixApply((i + 1) % d.stops.length, "glide", (u - MIX_MS.hold) / MIX_MS.glide);
  mix.raf = requestAnimationFrame(mixFrame);
}

function mixApply(i, k, f) {
  const d = mix.d;
  if (!d) return;
  const st = d.stops[i];
  const from = d.stops[(i + d.stops.length - 1) % d.stops.length];
  const e = k === "glide" ? ease(f) : 1;
  const lam = from.lam + (st.lam - from.lam) * e;
  $("mixKnob").style.transform = `translate(${Math.round((from.x + (st.x - from.x) * e) * 10) / 10}px,14px)`;
  const fe = Math.round(lam * 100);
  if (fe !== mix.sd) {
    mix.sd = fe;
    $("mixSd").textContent = `${100 - fe}%`;
    $("mixFe").textContent = `${fe}%`;
  }
  const on = k === "hold" ? i : -1;
  if (on !== mix.on) {
    mix.on = on;
    d.stops.forEach((x, j) => {
      x.el.classList.toggle("on", j === on);
      if (x.lead) x.lead.classList.toggle("on", j === on);
    });
  }
}

function initMix() {
  new ResizeObserver(() => buildMix()).observe($("mixDial"));
  if (!("IntersectionObserver" in window)) {
    mix.visible = true;
    return;
  }
  new IntersectionObserver((entries) => {
    const was = mix.visible;
    mix.visible = entries[entries.length - 1].isIntersecting;
    if (!mix.visible || was) return;
    mix.t0 = performance.now();
    if (!REDUCED && mix.d && !mix.raf) mix.raf = requestAnimationFrame(mixFrame);
  }, { threshold: 0.2 }).observe($("mix"));
}

/* ---------- Full-screen picture ---------- */

const lb = { items: [], idx: 0 };

/* ---------- Benchmarks: the paper's tables, shown whole ---------- */

// Every model the paper compares, as [row label, kind, shorter label for the teaser chart]. Kinds: ours; code (ours with part of the method switched off);
// open (other open text-to-image models), tuned (fine-tuned editors), free (training-free samplers on FLUX.1-dev);
// closed (closed models: listed apart, and ranked only in a table where they were scored by the same judges as the rest).
const BENCH_MODELS = {
  h3_tts: ["Code as Pixels (MiniMax-H3-Image, TTS)", "ours", "CaP (MiniMax-H3 TTS)"],
  h3: ["Code as Pixels (MiniMax-H3-Image)", "ours", "CaP (MiniMax-H3)"],
  qwen: ["Code as Pixels (Qwen-Image)", "ours", "CaP (Qwen)"],
  flux: ["Code as Pixels (FLUX.1-dev)", "ours", "CaP (FLUX.1)"],
  lcat: ["Code as Pixels (LongCat-Image)", "ours", "CaP (LongCat)"],
  code: ["Code edit only (GPT\u20116.2\u00a0Sol)", "code", "Code edit only"],
  h30: ["MiniMax-H3-Image alone", "open"],
  qwen0: ["Qwen-Image alone", "open"],
  flux0: ["FLUX.1-dev alone", "open"],
  longcat0: ["LongCat-Image alone", "open"],
  h3base: ["MiniMax-H3-Image", "tuned"],
  qie: ["Qwen-Image-Edit", "tuned"],
  qie2511: ["Qwen-Image-Edit-2511", "tuned"],
  longcat: ["LongCat-Image-Edit", "tuned"],
  step1x: ["Step1X-Edit v1.1", "tuned"],
  kontext: ["FLUX.1 Kontext [dev]", "tuned"],
  omnigen2: ["OmniGen2", "tuned"],
  mtforcing: ["MT-Forcing", "mt"],
  mtopsd: ["MT-OPSD", "mt"],
  vincie: ["VINCIE-3B", "mt"],
  flowedit: ["FlowEdit", "free"],
  ode: ["ODE Inversion", "free"],
  sdedit: ["SDEdit", "free"],
  rfinv: ["RF-Inversion", "free"],
  gpt: ["GPT-Image-2", "closed", "GPT-Image-2 medium"],
  nano: ["Nano-Banana-Pro", "closed"],
  nano3: ["Nano-Banana-3", "closed"],
  nano2: ["Nano-Banana-2", "closed"],
  nanov1: ["Nano-Banana", "closed"],
  sd35: ["SD3.5-Medium alone", "open"],
  fresh: ["Code edit, fresh noise", "code"],
  sde: ["Code edit, fresh noise + SDE", "code"],
  reuse: ["Code edit, reused noise", "ours"],
  r1: ["Closed loop, round 1 only", "code"],
  pass: ["One diffusion pass, no loop", "code"],
  full: ["Code as Pixels, three rounds", "ours"],
  m_fe: ["Fixed FlowEdit (\u03bb=1, \u03c3=0.85)", "code"],
  m_sd64: ["Masked SDEdit (\u03bb=0, \u03c3=0.64)", "code"],
  m_sd78: ["Masked SDEdit (\u03bb=0, \u03c3=0.78)", "code"],
  m_sd86: ["Masked SDEdit (\u03bb=0, \u03c3=0.86)", "code"],
  m_nomask: ["Full-image, no mask (\u03c3=0.89)", "code"],
  m_cap: ["Adaptive CaP (mask, \u03c3\u2096, \u03bb)", "ours"],
};
// The frozen model each of ours runs on: its gain over that model alone is printed under its score.
const BENCH_BASE = { qwen: "qwen0", flux: "flux0", lcat: "longcat0", h3: "h30" };
// One table each. cols are [heading, decimals, summary?]; heads group the columns as [heading, span]; rows are [group label, models];
// v holds one score per column, null where none is reported. mark is how many places are marked, the best in bold and with 2
// the second underlined: among the models that are not closed, or with all set among every model in the table.
const BENCH = {
  t2i: {
    fig: "benchT2i", mark: 2, gain: true, all: true,
    cols: [["GenEval", 2], ["GenEval 2", 2], ["DPG-Bench", 2], ["GenAI-Bench", 2], ["CVTG-2K", 2], ["OneIG", 2], ["WISE", 2], ["Average", 2, true]],
    rows: [
      ["Ours vs. frozen open-weight backbones", ["qwen", "qwen0", "lcat", "longcat0", "h3", "h30", "flux", "flux0"]],
      ["Closed-source models (reference)", ["gpt", "nano", "nanov1"]],
    ],
    v: {
      qwen: [88.79, 77.98, 88.86, 85.51, 86.77, 56.35, 74.9, 79.88],
      qwen0: [86.92, 41.18, 88.99, 80.46, 83.32, 53.74, 54.7, 69.9],
      lcat: [84.01, 72.35, 86.79, 85.04, 88.09, 55.58, 76.3, 78.31],
      longcat0: [75.74, 31.4, 86.82, 81.11, 85.87, 51.33, 60.0, 67.47],
      h3: [80.53, 72.47, 85.29, 83.86, 83.91, 57.41, 77.0, 77.21],
      h30: [71.58, 28.19, 84.91, 77.28, 80.88, 56.23, 46.0, 63.58],
      flux: [80.87, 68.05, 84.56, 82.3, 78.82, 54.91, 74.5, 74.86],
      flux0: [67.79, 22.72, 83.81, 74.34, 50.9, 44.68, 44.9, 55.59],
      gpt: [89.0, 81.0, 85.98, 88.83, 90.03, 51.6, 82.6, 81.29],
      nano: [78.06, 59.0, 87.16, 87.08, 77.9, 58.3, 87.6, 76.44],
      nanov1: [75.4, 44.6, null, null, 73.64, 55.0, null, null],
    },
  },
  // All 20 models are scored by the same official judges, including Nano-Banana-3, Nano-Banana-2, and GPT-Image-2.
  ti2i: {
    fig: "benchTi2i", mark: 2, all: true,
    heads: [["GEditBench v2 (20-model)", 2], ["RISEBench++, %", 2], ["ImgEdit-Bench", 2], ["GEdit-Bench v1", 3]],
    cols: [["Elo", 1], ["Wins, %", 1], ["Accuracy", 2], ["Score", 2], ["Macro", 3], ["Micro", 3], ["Semantic", 3], ["Quality", 3], ["Overall", 3]],
    rows: [
      ["Ours (training-free)", ["h3_tts", "h3", "lcat", "qwen", "flux", "code"]],
      ["Closed-source models (same judges)", ["nano3", "nano2", "gpt", "nanov1"]],
      ["Fine-tuned open-source editors", ["h3base", "longcat", "qie", "kontext", "step1x", "omnigen2"]],
      ["Training-free samplers on FLUX.1-dev", ["flowedit", "sdedit", "rfinv", "ode"]],
    ],
    v: {
      h3_tts: [1134.1, 67.92, 42.5, 79.8, 3.973, 4.038, 7.31, 7.046, 7.011],
      h3: [1109.6, 64.76, 42.0, 79.46, 3.972, 4.007, 7.283, 7.047, 7.006],
      lcat: [1048.0, 56.4, 36.6, 75.78, 3.942, 4.015, 7.098, 6.991, 6.892],
      qwen: [1032.8, 54.3, 36.7, 76.87, 3.8, 3.822, 7.22, 6.905, 6.885],
      flux: [1030.4, 53.9, 34.7, 74.76, 3.769, 3.78, 6.861, 6.859, 6.611],
      code: [1014.7, 51.7, 31.6, 70.58, 3.243, 3.217, 6.381, 6.677, 6.056],
      nano3: [1133.6, 67.85, 40.6, 77.67, 4.007, 4.016, 7.054, 7.084, 6.853],
      nano2: [1089.8, 62.1, 29.8, 70.64, 4.04, 4.105, 7.248, 7.009, 6.962],
      gpt: [1085.4, 61.5, 31.9, 69.0, 4.074, 4.127, 7.294, 7.076, 7.077],
      nanov1: [1044.1, 55.9, 23.5, 64.58, 3.979, 4.006, 6.617, 6.859, 6.447],
      h3base: [1041.4, 55.5, 13.6, 51.88, 3.757, 3.811, 6.635, 6.989, 6.433],
      longcat: [1017.9, 52.2, 9.3, 48.08, 3.98, 4.042, 7.299, 7.079, 7.091],
      qie: [1014.5, 51.7, 11.7, 48.98, 3.883, 3.885, 7.308, 7.142, 7.1],
      kontext: [995.4, 49.0, 10.1, 46.25, 3.719, 3.715, 5.848, 6.9, 5.75],
      step1x: [965.8, 44.9, 7.5, 45.52, 3.647, 3.658, 6.839, 6.983, 6.706],
      omnigen2: [934.4, 40.6, 4.4, 36.07, 3.401, 3.329, 5.826, 6.831, 5.804],
      flowedit: [876.1, 33.0, 10.3, 49.55, 3.384, 3.41, 5.021, 7.215, 5.304],
      sdedit: [867.4, 31.9, 8.1, 42.8, 2.938, 2.864, 2.608, 7.303, 3.105],
      rfinv: [812.4, 25.5, 7.3, 45.83, 3.271, 3.234, 4.583, 7.345, 5.1],
      ode: [752.3, 19.4, 8.8, 47.23, 3.433, 3.429, 4.919, 7.372, 5.64],
    },
  },
  // Multi-session editing across LME-Bench (10 turns), MSE-Bench (5 turns), and EdiVal-Bench (3 turns).
  ms: {
    fig: "benchMs", mark: 2, all: true,
    heads: [["LME-Bench (10 turns, %)", 4], ["MSE-Bench (5 turns, %)", 3], ["EdiVal-Bench (3 turns, %)", 3]],
    cols: [["SR@3", 1], ["SR@5", 1], ["SR@8", 1], ["SR@10", 1], ["SR@1", 1], ["SR@3", 1], ["SR@5", 1], ["SR@3", 2], ["Obj-DINO", 2], ["Bg-DINO", 2]],
    rows: [
      ["Ours (training-free, frozen T2I)", ["h3", "qwen", "lcat", "flux"]],
      ["Closed-source models", ["gpt", "nano3", "nano2", "nanov1"]],
      ["Multi-turn fine-tuned editors", ["mtforcing", "mtopsd", "vincie"]],
      ["Single-turn recursive editors", ["qie2511", "kontext", "qie", "longcat", "h3base"]],
    ],
    v: {
      h3: [100.0, 100.0, 99.0, 96.0, 100.0, 97.0, 96.0, 41.08, 90.6, 96.23],
      qwen: [99.0, 98.0, 98.0, 98.0, 100.0, 95.0, 85.0, 37.24, 90.02, 96.34],
      lcat: [99.0, 99.0, 98.0, 92.0, 99.0, 94.0, 88.0, 37.94, 89.99, 96.56],
      flux: [96.0, 96.0, 93.0, 90.0, 98.0, 94.0, 79.0, 40.03, 90.64, 95.93],
      gpt: [100.0, 100.0, 100.0, 99.0, 98.0, 97.0, 97.0, 37.06, 84.76, 94.64],
      nano3: [97.0, 95.0, 87.0, 86.0, 97.0, 93.0, 88.0, 42.13, 87.59, 94.68],
      nano2: [100.0, 99.0, 96.0, 92.0, 98.0, 97.0, 89.0, 38.61, 85.25, 91.97],
      nanov1: [74.0, 66.0, 61.0, 51.0, 99.0, 96.0, 89.0, 35.35, 84.38, 94.58],
      mtforcing: [100.0, 100.0, 93.0, 83.0, 98.0, 94.0, 90.0, 38.99, 82.99, 92.66],
      mtopsd: [100.0, 92.0, 70.0, 55.0, 99.0, 91.0, 75.0, 31.29, 73.34, 89.94],
      vincie: [84.0, 76.0, 57.0, 45.0, 89.0, 72.0, 55.0, 23.78, 70.9, 91.47],
      qie2511: [99.0, 44.0, 11.0, 7.0, 100.0, 79.0, 38.0, 34.62, 71.98, 90.72],
      kontext: [77.0, 54.0, 14.0, 3.0, 92.0, 71.0, 55.0, 16.61, 85.29, 95.14],
      qie: [86.0, 23.0, 5.0, 2.0, 95.0, 76.0, 47.0, 22.55, 68.51, 87.45],
      longcat: [79.0, 32.0, 6.0, 1.0, 99.0, 57.0, 22.0, 28.67, 75.55, 88.85],
      h3base: [67.0, 33.0, 3.0, 0.0, 94.0, 63.0, 34.0, 21.33, 76.25, 89.71],
    },
  },
  // Masking & unified velocity ablation (Paper Table 2, Qwen-Image on GEdit-Bench v1).
  ablMask: {
    fig: "ablMask", mark: 1,
    cols: [["Semantic", 2], ["Quality", 2], ["Overall", 2], ["Human", 2], ["Style", 2], ["Text", 2]],
    rows: [["", ["code", "m_fe", "m_sd64", "m_sd78", "m_sd86", "m_nomask", "m_cap"]]],
    v: {
      code: [6.38, 6.68, 6.06, 3.31, 4.85, 7.71],
      m_fe: [7.03, 6.67, 6.67, 5.52, 6.14, 7.68],
      m_sd64: [7.03, 6.71, 6.7, 5.81, 6.4, 6.98],
      m_sd78: [7.03, 6.79, 6.75, 5.9, 6.65, 6.94],
      m_sd86: [6.87, 6.81, 6.71, 6.23, 6.66, 6.82],
      m_nomask: [6.32, 7.11, 6.58, 6.3, 6.66, 6.44],
      m_cap: [7.22, 6.91, 6.89, 6.37, 6.43, 7.82],
    },
  },
  // Ablations keep the paper's row order: each row is one variant of the same run.
  ablT2i: {
    fig: "ablT2i", mark: 1,
    cols: [["Overall", 1], ["One object", 1], ["Two objects", 1], ["Counting", 1], ["Colors", 1], ["Position", 1], ["Color binding", 1]],
    rows: [["", ["sd35", "fresh", "sde", "reuse"]]],
    v: {
      sd35: [68.7, 99.4, 85.4, 60, 81.6, 26.3, 59.5],
      fresh: [80.2, 99.4, 89.1, 78.7, 85.9, 63, 65],
      sde: [79.7, 99.4, 88.9, 77.8, 85.1, 61.3, 65.5],
      reuse: [80.3, 99.4, 88.6, 79.7, 87.2, 63.5, 63.5],
    },
  },
  ablTi2i: {
    fig: "ablTi2i", mark: 1,
    cols: [["Overall", 3], ["Semantic", 3], ["Quality", 3], ["Portrait", 3], ["Style", 3], ["Tone", 3], ["Motion", 3]],
    rows: [["", ["code", "r1", "pass", "full"]]],
    v: {
      code: [6.056, 6.381, 6.677, 3.313, 4.845, 5.064, 6.004],
      r1: [6.166, 6.266, 6.928, 4.496, 5.404, 5.487, 5.579],
      pass: [6.258, 6.395, 6.882, 4.586, 4.613, 6.581, 6.016],
      full: [6.611, 6.861, 6.859, 5.013, 5.714, 6.517, 6.535],
    },
  },
};
const bench = { built: false, tips: new WeakMap() };

const benchNum = (v, d) => v.toFixed(d).replace("-", "−");

function benchTable(key) {
  const t = BENCH[key];
  const ids = t.rows.flatMap((g) => g[1]);
  const marks = t.cols.map((_, c) => {
    const vals = new Set(ids.filter((id) => t.all || BENCH_MODELS[id][1] !== "closed").map((id) => t.v[id][c]).filter((v) => v !== null));
    return vals.size > 1 ? [...vals].sort((a, b) => b - a).slice(0, t.mark) : [];
  });
  // The first column of each benchmark, so the groups stand apart.
  const starts = new Set();
  let at = 0;
  for (const [, span] of t.heads || []) {
    starts.add(at);
    at += span;
  }
  for (let c = 0; c < t.cols.length; c++) if (t.cols[c][2]) starts.add(c);
  const cls = (c) => (starts.has(c) ? ' class="g"' : "");
  const top = t.heads ? `<tr class="bt-top"><td></td>${t.heads.map(([name, span]) => `<th class="g" colspan="${span}" scope="colgroup"><span>${name}</span></th>`).join("")}</tr>` : "";
  const head = `${top}<tr><td></td>${t.cols.map(([name], c) => `<th scope="col"${cls(c)}>${name}</th>`).join("")}</tr>`;
  const row = (id) => {
    const [name, kind] = BENCH_MODELS[id];
    const base = t.gain ? BENCH_BASE[id] : "";
    const cells = t.cols.map(([, d], c) => {
      const v = t.v[id][c];
      if (v === null) return `<td${cls(c)}><span class="bt-na" aria-label="Not reported">–</span></td>`;
      const place = kind === "closed" && !t.all ? -1 : marks[c].indexOf(v);
      const num = benchNum(v, d);
      const gain = base && t.v[base][c] !== null ? `<small>${v >= t.v[base][c] ? "+" : ""}${benchNum(v - t.v[base][c], d)}</small>` : "";
      return `<td${cls(c)}>${place === 0 ? `<b>${num}</b>` : place === 1 ? `<u>${num}</u>` : num}${gain}</td>`;
    }).join("");
    const note = base ? `<small>Gain over ${escapeHtml(BENCH_MODELS[base][0])}</small>` : "";
    return `<tr class="k-${kind}"><th scope="row">${escapeHtml(name)}${note}</th>${cells}</tr>`;
  };
  const body = t.rows.map(([label, list]) => `${label ? `<tr class="bt-sub"><th colspan="${t.cols.length + 1}" scope="rowgroup"><span>${label}</span></th></tr>` : ""}${list.map(row).join("")}`).join("");
  $(t.fig).innerHTML = `<table class="bt" style="--n:${t.cols.length}"><colgroup><col class="bt-name"></colgroup><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

// The teaser's two charts, drawn from the tables: a frozen model alone and with the code, on the benchmarks where the code
// adds the most to FLUX.1-dev, and the leading editors by GEditBench v2 arena Elo, as bars from the arena average of 1000.
// The rows stay put when the backbone is switched, so only the bars move.
const TOP = { models: [["h3", "MiniMax-H3", "MiniMax-H3-Image"], ["qwen", "Qwen", "Qwen-Image"], ["lcat", "LongCat", "LongCat-Image"], ["flux", "FLUX", "FLUX.1-dev"]], benchmarks: 5, editors: 8, zero: 1000 };

function benchTopModel(ours) {
  const t = BENCH.t2i;
  const base = BENCH_BASE[ours];
  const alone = BENCH_MODELS[base][0];
  const box = $("tzStats");
  for (const b of box.querySelectorAll("[data-top]")) b.setAttribute("aria-pressed", String(b.dataset.top === ours));
  box.querySelector(".tc-g .k-rest span").textContent = alone;
  for (const el of box.querySelectorAll('[data-tip^="t2i:"]')) {
    const c = Number(el.dataset.tip.split(":")[1]);
    const [name, d] = t.cols[c];
    const [from, to] = [t.v[base][c], t.v[ours][c]];
    const g = Number((to - from).toFixed(d));
    el.querySelector(".k-rest").style.setProperty("--f", from / 100);
    el.querySelector(".k-ours").style.setProperty("--f", to / 100);
    el.querySelector(".tc-val span").textContent = benchNum(from, d);
    el.querySelector(".tc-val b").textContent = benchNum(to, d);
    bench.tips.set(el, [[benchNum(to, d), BENCH_MODELS[ours][0]], [benchNum(from, d), alone], [`${g >= 0 ? "+" : ""}${benchNum(g, d)}`, `on ${name}`]]);
    el.setAttribute("aria-label", `${name}: ${benchNum(from, d)} for ${alone}, ${benchNum(to, d)} with Code as Pixels`);
  }
}

const ARENA_BARS = [
  { id: "h3_tts",  label: "CaP (MiniMax-H3 TTS)", color: "#1d5fd6", icon: "cap",       cap: true },
  { id: "nano3",   label: "Nano-Banana-3",        color: "#269a4e", icon: "google",    cap: false },
  { id: "h3",      label: "CaP (MiniMax-H3)",     color: "#1d5fd6", icon: "cap",       cap: true },
  { id: "nano2",   label: "Nano-Banana-2",        color: "#269a4e", icon: "google",    cap: false },
  { id: "gpt",     label: "GPT-Image-2 medium",   color: "#23262b", icon: "openai",    cap: false },
  { id: "lcat",    label: "CaP (LongCat)",        color: "#1d5fd6", icon: "cap",       cap: true },
  { id: "nanov1",  label: "Nano-Banana",          color: "#269a4e", icon: "google",    cap: false },
  { id: "h3base",  label: "MiniMax-H3-Image",     color: "#e83e5c", icon: "minimax",   cap: false },
  { id: "qwen",    label: "CaP (Qwen)",           color: "#1d5fd6", icon: "cap",       cap: true },
  { id: "longcat", label: "LongCat-Image-Edit",   color: "#ffc300", icon: "longcat",   cap: false },
  { id: "code",    label: "Code edit only",       color: "#eff6ff", icon: "code_only", cap: false, isCode: true },
  { id: "qie",     label: "Qwen-Image-Edit",      color: "#6c5ce7", icon: "qwen",      cap: false },
];

function arenaIconSvg(kind, cx, cy) {
  const s = 12.5;
  const tx = (cx - s / 2).toFixed(2);
  const ty = (cy - s / 2).toFixed(2);
  const k = (s / 11).toFixed(4);
  if (kind === "cap") {
    return `<g transform="translate(${tx},${ty}) scale(${k})"><rect width="11" height="11" rx="2.5" fill="#1d5fd6"/><rect x="7.6" y="1" width="1.1" height="1.1" rx=".25" fill="#93c5fd"/><rect x="9" y="1" width="1.1" height="1.1" rx=".25" fill="#fff"/><rect x="9" y="2.4" width="1.1" height="1.1" rx=".25" fill="#93c5fd"/><path d="M3.7 4.4 1.8 6 3.7 7.6M7.3 4.4 9.2 6 7.3 7.6M6.1 3.7 4.9 8.3" fill="none" stroke="#fff" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/></g>`;
  }
  if (kind === "code_only") {
    return `<g transform="translate(${tx},${ty}) scale(${k})"><rect x=".5" y=".5" width="10" height="10" rx="2.3" fill="#eff6ff" stroke="#1d5fd6" stroke-width=".95"/><path d="M3.7 3.9 1.7 5.5 3.7 7.1M7.3 3.9 9.3 5.5 7.3 7.1M6.1 3.2 4.9 7.8" fill="none" stroke="#1d5fd6" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/></g>`;
  }
  if (kind === "google") {
    return `<g transform="translate(${tx},${ty}) scale(${(s / 24).toFixed(4)})"><path fill="#4285F4" d="M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.5h6.5c-.3 1.5-1.1 2.8-2.4 3.6v3h3.9c2.3-2.1 3.5-5.2 3.5-8.8z"/><path fill="#34A853" d="M12 24c3.2 0 6-1.1 8-2.9l-3.9-3c-1.1.7-2.5 1.2-4.1 1.2-3.2 0-5.8-2.1-6.8-5H1.2v3.1C3.2 21.3 7.3 24 12 24z"/><path fill="#FBBC05" d="M5.2 14.3c-.2-.7-.4-1.5-.4-2.3s.1-1.6.4-2.3V6.6H1.2C.4 8.2 0 10.1 0 12s.4 3.8 1.2 5.4l4-3.1z"/><path fill="#EA4335" d="M12 4.8c1.8 0 3.3.6 4.6 1.8l3.4-3.4C17.9 1.2 15.2 0 12 0 7.3 0 3.2 2.7 1.2 6.6l4 3.1c1-2.9 3.6-4.9 6.8-4.9z"/></g>`;
  }
  if (kind === "openai") {
    return `<g transform="translate(${tx},${ty}) scale(${(s / 24).toFixed(4)})"><path fill="#181b20" d="M22.28 9.82a5.98 5.98 0 0 0-.52-4.91 6.05 6.05 0 0 0-6.51-2.9A6.07 6.07 0 0 0 4.98 4.18a5.98 5.98 0 0 0-4 2.9 6.05 6.05 0 0 0 .74 7.1 5.98 5.98 0 0 0 .51 4.91 6.05 6.05 0 0 0 6.51 2.9A5.98 5.98 0 0 0 13.26 24a6.06 6.06 0 0 0 5.77-4.21 5.99 5.99 0 0 0 4-2.9 6.06 6.06 0 0 0-.75-7.07zm-9.02 12.61a4.48 4.48 0 0 1-2.88-1.04l.14-.08 4.78-2.76a.8.8 0 0 0 .39-.68v-6.74l2.02 1.17a.07.07 0 0 1 .04.05v5.58a4.5 4.5 0 0 1-4.49 4.5zm-9.66-4.13a4.47 4.47 0 0 1-.54-3.01l.14.09 4.78 2.76a.77.77 0 0 0 .78 0l5.84-3.37v2.33a.08.08 0 0 1-.03.06l-4.84 2.79a4.5 4.5 0 0 1-6.13-1.65zM2.34 7.9a4.49 4.49 0 0 1 2.37-1.97V11.6a.77.77 0 0 0 .39.68l5.81 3.35-2.02 1.17a.08.08 0 0 1-.07 0L4 14.01a4.5 4.5 0 0 1-1.66-6.11zm16.6 3.86-5.84-3.38 2.02-1.16a.08.08 0 0 1 .07 0l4.83 2.79a4.49 4.49 0 0 1-.68 8.1v-5.67a.79.79 0 0 0-.4-.68zm2.01-3.02-.14-.09-4.77-2.78a.78.78 0 0 0-.79 0L9.41 9.23V6.9a.07.07 0 0 1 .03-.06l4.83-2.79a4.5 4.5 0 0 1 6.68 4.69zm-12.64 4.14L6.29 11.7a.08.08 0 0 1-.04-.06V6.07a4.5 4.5 0 0 1 7.38-3.45l-.14.08-4.78 2.76a.8.8 0 0 0-.39.68zm1.1-2.37 2.6-1.5 2.6 1.5v3l-2.6 1.5-2.6-1.5z"/></g>`;
  }
  if (kind === "minimax") {
    return `<g transform="translate(${tx},${ty}) scale(${k})"><rect width="11" height="11" rx="2.5" fill="#e83e5c"/><rect x="2.2" y="4.2" width="1.15" height="3.2" rx=".5" fill="#fff"/><rect x="4.1" y="2.6" width="1.15" height="5.8" rx=".5" fill="#fff"/><rect x="6" y="3.5" width="1.15" height="4.4" rx=".5" fill="#fff"/><rect x="7.9" y="2.9" width="1.15" height="5.2" rx=".5" fill="#fff"/></g>`;
  }
  if (kind === "longcat") {
    return `<g transform="translate(${tx},${ty}) scale(${k})"><path d="M1.3 9.2V3.6L3.6 1.8l1.9 2.7 1.9-2.7 2.3 1.8v5.6H8V5.7L5.5 8.2 3 5.7v3.5z" fill="#22c55e"/><circle cx="4.1" cy="8.1" r=".6" fill="#14532d"/><circle cx="6.9" cy="8.1" r=".6" fill="#14532d"/></g>`;
  }
  return `<g transform="translate(${tx},${ty}) scale(${k})"><path d="M5.5.8 7.3 3l2.9.2-1.4 2.5 1.4 2.5-2.9.2-1.8 2.2-1.8-2.2-2.9-.2 1.4-2.5L.8 3.2 3.7 3z" fill="#635bff"/><circle cx="5.5" cy="5.7" r="1.5" fill="#fff"/></g>`;
}

function arenaArcSvg(p0, p1, p2, p3, px, py, text) {
  const [x0, y0] = p0, [x1, y1] = p1, [x2, y2] = p2, [x3, y3] = p3;
  const tx = x3 - x2, ty = y3 - y2, tl = Math.hypot(tx, ty) || 1;
  const ux = tx / tl, uy = ty / tl, nx = -uy, ny = ux;
  const lx = x3 - 6.2 * ux + 2.8 * nx, ly = y3 - 6.2 * uy + 2.8 * ny;
  const mx = x3 - 4.5 * ux, my = y3 - 4.5 * uy;
  const rx = x3 - 6.2 * ux - 2.8 * nx, ry = y3 - 6.2 * uy - 2.8 * ny;
  const d = `M${x0.toFixed(1)} ${y0.toFixed(1)} C${x1.toFixed(1)} ${y1.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)} ${x3.toFixed(1)} ${y3.toFixed(1)}`;
  const pw = 32, ph = 14;
  return `<g class="ar-arc" aria-hidden="true">`
    + `<path d="${d}" fill="none" stroke="var(--band,#f5f5f7)" stroke-width="4.0" stroke-linecap="round"/>`
    + `<path d="${d}" fill="none" stroke="#141820" stroke-width="1.45" stroke-linecap="round"/>`
    + `<circle cx="${x0.toFixed(1)}" cy="${y0.toFixed(1)}" r="2.2" fill="#fff" stroke="#141820" stroke-width="1.2"/>`
    + `<polygon points="${x3.toFixed(1)},${y3.toFixed(1)} ${lx.toFixed(1)},${ly.toFixed(1)} ${mx.toFixed(1)},${my.toFixed(1)} ${rx.toFixed(1)},${ry.toFixed(1)}" fill="#141820"/>`
    + `<rect x="${(px - pw / 2).toFixed(1)}" y="${(py - ph / 2).toFixed(1)}" width="${pw}" height="${ph}" rx="7" fill="#fff" stroke="#141820" stroke-opacity=".55" stroke-width=".9"/>`
    + `<text x="${px.toFixed(1)}" y="${(py + 3.2).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#141820">${text}</text>`
    + `</g>`;
}

function buildArenaSvg(e, ELO) {
  const yBase = 178, yPerElo = 0.98;
  const x0Start = 58, xStep = 37.2, bw = 23.5, br = 4;
  const yOf = (v) => yBase - (v - 1000) * yPerElo;

  const ticks = [1000, 1040, 1080, 1120].map((tv) => {
    const y = yOf(tv);
    const grid = tv > 1000 ? `<line x1="48" y1="${y.toFixed(1)}" x2="498" y2="${y.toFixed(1)}" stroke="#cbd5e1" stroke-width=".85" stroke-dasharray="2 2.5"/>` : "";
    return `${grid}<g transform="translate(43,${(y + 3.5).toFixed(1)}) rotate(-30)"><text x="0" y="0" text-anchor="end" font-size="9" fill="#5f6876">${tv}</text></g>`;
  }).join("");

  const geom = [];
  const bars = ARENA_BARS.map((b, i) => {
    const v = e.v[b.id][ELO];
    const x0 = x0Start + i * xStep;
    const cx = x0 + bw / 2;
    const yt = yOf(v);
    const h = yBase - yt;
    geom.push({ cx, yt, v });
    const r = Math.min(br, h);
    const path = `M${x0.toFixed(1)} ${yBase} V${(yt + r).toFixed(1)} Q${x0.toFixed(1)} ${yt.toFixed(1)} ${(x0 + r).toFixed(1)} ${yt.toFixed(1)} H${(x0 + bw - r).toFixed(1)} Q${(x0 + bw).toFixed(1)} ${yt.toFixed(1)} ${(x0 + bw).toFixed(1)} ${(yt + r).toFixed(1)} V${yBase} Z`;
    const valFill = (b.cap || b.isCode) ? "#1d5fd6" : "#0f172a";
    const strokeAttr = b.isCode ? ` stroke="#1d5fd6" stroke-width="1.45"` : "";
    return `<g class="ar-bar" tabindex="0" data-tip="elo:${b.id}">`
      + `<rect x="${(x0 - 4).toFixed(1)}" y="14" width="${(bw + 8).toFixed(1)}" height="248" fill="transparent"/>`
      + `<path class="ar-rect" d="${path}" fill="${b.color}"${strokeAttr} style="transform-origin:${cx.toFixed(1)}px ${yBase}px"/>`
      + `<text x="${cx.toFixed(1)}" y="${(yt - 4).toFixed(1)}" text-anchor="middle" font-size="8.8" font-weight="700" fill="${valFill}">${benchNum(v, 1)}</text>`
      + arenaIconSvg(b.icon, cx, yBase + 10.5)
      + `</g>`;
  }).join("");

  const baseline = `<line x1="48" y1="${yBase}" x2="498" y2="${yBase}" stroke="#cbd5e1" stroke-width="1.25"/>`;

  const labels = ARENA_BARS.map((b, i) => {
    const cx = geom[i].cx;
    const lblFill = (b.cap || b.isCode) ? "#1d5fd6" : "#374151";
    const lblWt = b.cap ? "700" : "500";
    return `<g class="ar-bar" data-tip="elo:${b.id}" transform="translate(${(cx + 2.5).toFixed(1)},${yBase + 23}) rotate(-36)"><text x="0" y="0" text-anchor="end" font-size="8.5" font-weight="${lblWt}" fill="${lblFill}">${escapeHtml(b.label)}</text></g>`;
  }).join("");

  const g = (idx) => geom[idx];
  const dTts = `+${benchNum(g(0).v - g(2).v, 1)}`;
  const dH3  = `+${benchNum(g(2).v - g(7).v, 1)}`;
  const dLc  = `+${benchNum(g(5).v - g(9).v, 1)}`;
  const dQw  = `+${benchNum(g(8).v - g(11).v, 1)}`;

  const arcs = [
    // Qwen-Image-Edit (11) -> CaP (Qwen) (8)
    arenaArcSvg([g(11).cx, g(11).yt - 16], [g(11).cx - 9, g(8).yt - 26], [g(8).cx + 22, g(8).yt - 26], [g(8).cx + 4, g(8).yt - 15], g(10).cx + 3, g(8).yt - 20, dQw),
    // LongCat-Image-Edit (9) -> CaP (LongCat) (5)
    arenaArcSvg([g(9).cx, g(9).yt - 16], [g(9).cx - 17, g(5).yt - 48], [g(5).cx + 34, g(5).yt - 46], [g(5).cx + 4, g(5).yt - 15], g(8).cx - 4, g(5).yt - 30, dLc),
    // MiniMax-H3-Image (7) -> CaP (MiniMax-H3) (2)
    arenaArcSvg([g(7).cx, g(7).yt - 16], [g(7).cx - 12, g(2).yt - 33], [g(2).cx + 46, g(2).yt - 28], [g(2).cx + 7, g(2).yt - 15.5], (g(4).cx + g(5).cx) / 2, g(2).yt - 24, dH3),
    // CaP (MiniMax-H3) (2) -> CaP (MiniMax-H3 TTS) (0)
    arenaArcSvg([g(2).cx - 2, g(2).yt - 16.5], [g(2).cx - 5, 16], [g(0).cx + 26, 15.5], [g(0).cx + 4.5, g(0).yt - 15], g(2).cx - 9, 26, dTts),
  ].join("");

  return `<svg class="ar-svg" viewBox="-14 0 516 264" role="img" aria-label="GEditBench v2 Elo bar chart">${ticks}${bars}${baseline}${labels}${arcs}</svg>`;
}

function benchTop() {
  const t = BENCH.t2i;
  const first = TOP.models[0][0];
  const gain = (c) => t.v[first][c] - t.v[BENCH_BASE[first]][c];
  const order = t.cols.map((col, c) => (col[2] ? -1 : c)).filter((c) => c >= 0).sort((a, b) => gain(b) - gain(a)).slice(0, TOP.benchmarks);
  const pairs = order.map((c) => `<div class="tc-row" tabindex="0" data-tip="t2i:${c}"><span class="tc-name">${t.cols[c][0]}</span><span class="tc-pair"><i class="k-rest"></i><i class="k-ours"></i></span><span class="tc-val"><span></span><em>→</em><b></b></span></div>`).join("");
  const seg = `<span class="fseg tc-seg" role="group" aria-label="Frozen model">${TOP.models.map(([id, name, full]) => `<button type="button" data-top="${id}" title="${escapeHtml(full || name)}">${name}</button>`).join("")}</span>`;

  const e = BENCH.ti2i;
  const ELO = e.cols.findIndex(([name]) => name === "Elo");
  const arenaSvg = buildArenaSvg(e, ELO);

  const box = $("tzStats");
  box.innerHTML = `<div class="tz-charts">`
    + `<div class="tc tc-g"><h2>Text to image${seg}</h2><p><span class="k-rest"><i></i><span></span></span><span class="k-ours"><i></i>with Code as Pixels</span></p>${pairs}</div>`
    + `<div class="tc tc-e"><h2>Image editing</h2><p>GEditBench v2 Elo (20-model unified arena)</p>${arenaSvg}</div></div>`;

  const WIN = e.cols.findIndex(([name]) => name === "Wins, %");
  for (const el of box.querySelectorAll('[data-tip^="elo:"]')) {
    const id = el.dataset.tip.split(":")[1];
    bench.tips.set(el, [[benchNum(e.v[id][ELO], 1), BENCH_MODELS[id][0]], [`${benchNum(e.v[id][WIN], 1)}%`, "of its matches won"]]);
    el.setAttribute("aria-label", `${BENCH_MODELS[id][0]}: Elo ${benchNum(e.v[id][ELO], 1)}`);
  }
  benchTopModel(first);
  if (REDUCED) box.classList.add("on");
  else requestAnimationFrame(() => requestAnimationFrame(() => box.classList.add("on")));
}

// One radar a task, drawn from the same tables. One axis a score, as [column of the table, benchmark, which of its scores,
// the lowest score it can give, the highest, a shorter name for a narrow screen]: the centre of an axis is the lowest score and the rim the highest, so no axis is
// stretched to fit the models; with best set, the best score drawn on an axis sits at that share of the radius instead, a
// little inside the rim. One outline a model, as [model, colour, drawn at first]: ours is filled, and a frozen model alone is dashed in the
// colour of ours on it. A kind in place of a model stands for every model of that kind in the table, as one outline: on
// each axis, the best score among them. With groups set the legend keeps the table's groups. The colours are checked pair by pair for readers with
// and without colour vision deficiency; n is the neutral, for a model that is neither ours nor closed.
const RADAR_HUE = { a: "#1d5fd6", b: "#e64980", c: "#e8a200", d: "#19b5d6", e: "#9c36b5", f: "#12805c", n: "#4f565e" };
const RADAR = {
  t2i: {
    fig: "radarT2i",
    axes: BENCH.t2i.cols.map(([name, , summary], c) => (summary ? null : [c, name, "", 0, 100])).filter(Boolean),
    best: 1.0,
    groups: true,
    series: [["qwen", "a", true], ["qwen0", "a", true], ["lcat", "b", true], ["longcat0", "b", true], ["h3", "f", true], ["h30", "f", true], ["flux", "e", false], ["flux0", "e", false], ["gpt", "c", false], ["nano", "d", false]],
  },
  ti2i: {
    fig: "radarTi2i",
    axes: [[1, "GEditBench v2", "wins, %", 0, 100, "GEdit v2"], [2, "RISEBench++", "accuracy, %", 0, 100, "RISE++"], [3, "RISEBench++", "score", 0, 100, "RISE++"],
      [4, "ImgEdit-Bench", "macro", 1, 5, "ImgEdit"], [5, "ImgEdit-Bench", "micro", 1, 5, "ImgEdit"], [6, "GEdit-Bench v1", "semantic", 0, 10, "GEdit v1"],
      [7, "GEdit-Bench v1", "quality", 0, 10, "GEdit v1"], [8, "GEdit-Bench v1", "overall", 0, 10, "GEdit v1"]],
    best: 1.0,
    series: [["h3", "a", true], ["lcat", "b", true], ["qwen", "f", false], ["flux", "n", false], ["nano3", "d", true], ["gpt", "c", true], ["nano2", "f", false], ["tuned", "e", true], ["free", "n", false]],
  },
  ms: {
    fig: "radarMs",
    axes: [[0, "LME-Bench", "SR@3, %", 0, 100, "LME@3"], [1, "LME-Bench", "SR@5, %", 0, 100, "LME@5"], [2, "LME-Bench", "SR@8, %", 0, 100, "LME@8"], [3, "LME-Bench", "SR@10, %", 0, 100, "LME@10"],
      [6, "MSE-Bench", "SR@5, %", 0, 100, "MSE@5"], [7, "EdiVal", "SR@3, %", 0, 100, "EdiVal@3"], [8, "EdiVal", "Obj-DINO", 0, 100, "Obj-DINO"], [9, "EdiVal", "Bg-DINO", 0, 100, "Bg-DINO"]],
    best: 1.0,
    series: [["h3", "a", true], ["qwen", "b", true], ["lcat", "f", false], ["flux", "f", false], ["gpt", "c", true], ["nano3", "d", true], ["nano2", "f", false], ["mt", "e", true], ["tuned", "n", true]],
  },
};
// The kinds drawn as one outline, as [name in the legend, name beside the model that leads an axis].
const RADAR_FAMILY = {
  tuned: ["Fine-tuned single-turn editors (best on each axis)", "Single-turn editors"],
  mt: ["Multi-turn fine-tuned editors (best on each axis)", "Multi-turn editors"],
  free: ["Training-free samplers (best of 4 on each axis)", "Training-free samplers"],
};
// Drawn in this order, so ours lies on top.
const RADAR_Z = { open: 0, free: 0, tuned: 1, mt: 1, closed: 2, code: 3, ours: 4 };
const RADAR_RINGS = 5;
const radar = { off: {}, w: {}, ctx: null };

function radarWidth(text, font) {
  radar.ctx = radar.ctx || document.createElement("canvas").getContext("2d");
  radar.ctx.font = font;
  return radar.ctx.measureText(text).width;
}

const radarOf = (id) => (BENCH_MODELS[id] ? BENCH_MODELS[id][1] : id);
const radarKind = (id) => (radarOf(id) === "ours" ? "ours" : Object.values(BENCH_BASE).includes(id) ? "dash" : "");
const radarName = (id) => (BENCH_MODELS[id] ? BENCH_MODELS[id][0] : RADAR_FAMILY[id][0]);
// The model an outline stands at on one column of the table: itself, or the best of its kind.
function radarLead(key, id, c) {
  const v = BENCH[key].v;
  if (v[id]) return id;
  return BENCH[key].rows.flatMap((g) => g[1]).filter((m) => BENCH_MODELS[m][1] === id).reduce((a, m) => (v[m][c] > v[a][c] ? m : a));
}
const radarVal = (key, id, c) => BENCH[key].v[radarLead(key, id, c)][c];

function buildRadar(key, force) {
  const cfg = RADAR[key];
  const t = BENCH[key];
  const box = $(cfg.fig);
  const W = Math.floor(box.clientWidth);
  if (!W || (!force && radar.w[key] === W)) return;
  radar.w[key] = W;
  const n = cfg.axes.length;
  const ang = (i) => -Math.PI / 2 + (i * 2 * Math.PI) / n;
  const small = W < 440;
  const size = small ? 12 : 15;
  const [lh, gap] = [size * 1.3, small ? 8 : 12];
  const fam = getComputedStyle(box).fontFamily;
  // The radius is what the labels beside the chart leave of the width.
  let R = 160;
  const names = cfg.axes.map((a) => (small && a[5]) || a[1]);
  cfg.axes.forEach(([, , sub], i) => {
    const w = Math.max(radarWidth(names[i], `600 ${size}px ${fam}`), sub ? radarWidth(sub, `400 ${size - 2}px ${fam}`) : 0);
    const c = Math.abs(Math.cos(ang(i)));
    if (c > 0.3) R = Math.min(R, (W / 2 - w - 2) / c - gap);
  });
  R = Math.max(44, Math.floor(R));
  // Room for a label of two lines above and below, in both charts, so they sit level.
  const pad = gap + 2 * lh + 2;
  const [H, cx, cy] = [Math.ceil(2 * (R + pad)), W / 2, pad + R];
  const at = (i, f) => [cx + R * f * Math.cos(ang(i)), cy + R * f * Math.sin(ang(i))];
  const xy = (p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`;
  const shown = cfg.series.filter(([id]) => !radar.off[key].has(id));
  const pool = shown.length ? shown : cfg.series;
  const rim = cfg.axes.map(([c, , , lo, hi]) => (cfg.best ? lo + (Math.max(...pool.map(([id]) => radarVal(key, id, c))) - lo) / cfg.best : hi));
  const frac = (id, i) => {
    const [c, , , lo] = cfg.axes[i];
    return (radarVal(key, id, c) - lo) / (rim[i] - lo);
  };

  const rings = Array.from({ length: RADAR_RINGS }, (_, k) => `<circle class="rd-ring${k === RADAR_RINGS - 1 ? " out" : ""}" cx="${cx}" cy="${cy}" r="${((R * (k + 1)) / RADAR_RINGS).toFixed(1)}"/>`).join("");
  const spokes = cfg.axes.map((_, i) => `<path class="rd-spoke" d="M${xy([cx, cy])}L${xy(at(i, 1))}"/>`).join("");
  // The rings are numbered between the last axis and the first, clear of both.
  const mid = ang(0) - Math.PI / n;
  const ticks = (cfg.ticks || []).map((v) => `<text class="rd-tick" text-anchor="middle" x="${(cx + ((R * v) / 100) * Math.cos(mid)).toFixed(1)}" y="${(cy + ((R * v) / 100) * Math.sin(mid) + 4).toFixed(1)}">${v}</text>`).join("");
  const order = [...shown].sort((a, b) => RADAR_Z[radarOf(a[0])] - RADAR_Z[radarOf(b[0])]);
  const shapes = order.map(([id, hue]) => {
    const pts = cfg.axes.map((_, i) => at(i, frac(id, i)));
    const kind = radarKind(id);
    const dots = kind === "ours" ? pts.map((p) => `<circle class="rd-v" data-id="${id}" cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3"/>`).join("") : "";
    return `<g style="--c:${RADAR_HUE[hue]}"><path class="rd-s ${kind}" data-id="${id}" d="M${pts.map(xy).join("L")}Z"/>${dots}</g>`;
  }).join("");
  const far = W + H;
  const axes = cfg.axes.map(([, , sub], i) => {
    const [c, sn] = [Math.cos(ang(i)), Math.sin(ang(i))];
    const [x, y] = [cx + (R + gap) * c, cy + (R + gap) * sn];
    const anchor = Math.abs(c) < 0.3 ? "middle" : c > 0 ? "start" : "end";
    const lines = sub ? 2 : 1;
    const y0 = sn > 0.3 ? y + size * 0.8 : sn < -0.3 ? y - 3 - (lines - 1) * lh : y + size * 0.35 - ((lines - 1) * lh) / 2;
    const label = `<text class="rd-lab" text-anchor="${anchor}" font-size="${size}" x="${x.toFixed(1)}" y="${y0.toFixed(1)}">${escapeHtml(names[i])}${sub ? `<tspan class="u" x="${x.toFixed(1)}" dy="${lh.toFixed(1)}">${escapeHtml(sub)}</tspan>` : ""}</text>`;
    const [a0, a1] = [ang(i) - Math.PI / n, ang(i) + Math.PI / n];
    const hit = `<path class="rd-hit" d="M${xy([cx, cy])}L${xy([cx + far * Math.cos(a0), cy + far * Math.sin(a0)])}A${far} ${far} 0 0 1 ${xy([cx + far * Math.cos(a1), cy + far * Math.sin(a1)])}Z"/>`;
    const dots = order.map(([id, hue]) => {
      const p = at(i, frac(id, i));
      return `<circle class="rd-dot ${radarKind(id)}" style="--c:${RADAR_HUE[hue]}" cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4.5"/>`;
    }).join("");
    return `<g class="rd-ax" tabindex="0" data-tip="rd:${key}:${i}">${hit}<path class="rd-hot" d="M${xy([cx, cy])}L${xy(at(i, 1))}"/>${label}${dots}</g>`;
  }).join("");
  box.innerHTML = `<svg class="rd-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="group" aria-label="${key === "t2i" ? "Text-to-image" : key === "ms" ? "Multi-session editing" : "Image-editing"} scores, one axis a benchmark">`
    + `${rings}${spokes}<g class="rd-shapes" style="transform-origin:${cx}px ${cy}px">${shapes}</g>${ticks}${axes}</svg>`;

  box.querySelectorAll(".rd-ax").forEach((el, i) => {
    const [c, name, sub] = cfg.axes[i];
    const d = t.cols[c][1];
    const rows = [...shown].sort((a, b) => radarVal(key, b[0], c) - radarVal(key, a[0], c)).map(([id, hue]) => {
      const lead = radarLead(key, id, c);
      return [benchNum(t.v[lead][c], d), lead === id ? radarName(id) : `${RADAR_FAMILY[id][1]} (${BENCH_MODELS[lead][0]})`, RADAR_HUE[hue], radarKind(id) === "dash"];
    });
    const title = sub ? `${name}, ${sub}` : name;
    bench.tips.set(el, [["", title], ...rows]);
    el.setAttribute("aria-label", `${title}: ${rows.map(([v, model]) => `${model} ${v}`).join(", ")}`);
  });
}

function radarKeys(key) {
  const cfg = RADAR[key];
  const chip = ([id, hue]) => `<button type="button" class="rd-key" data-rd="${key}:${id}" aria-pressed="${!radar.off[key].has(id)}" style="--c:${RADAR_HUE[hue]}">`
    + `<svg viewBox="0 0 24 10" aria-hidden="true"><path class="${radarKind(id)}" d="M2 5H22"/></svg>${escapeHtml(radarName(id))}</button>`;
  const row = ([label, ids]) => `<div class="rd-row">${label ? `<span>${escapeHtml(label)}</span>` : ""}${ids.map((id) => cfg.series.find((x) => x[0] === id)).filter(Boolean).map(chip).join("")}</div>`;
  $(`${cfg.fig}Keys`).innerHTML = cfg.groups ? BENCH[key].rows.map(row).join("") : cfg.series.map(chip).join("");
}

// A model in the legend, pointed at: its outline stands out from the rest.
function radarHot(btn) {
  for (const svg of document.querySelectorAll(".rd-svg")) {
    svg.classList.remove("dim");
    for (const el of svg.querySelectorAll(".hot")) el.classList.remove("hot");
  }
  if (!btn || btn.getAttribute("aria-pressed") !== "true") return;
  const [key, id] = btn.dataset.rd.split(":");
  const svg = $(RADAR[key].fig).querySelector(".rd-svg");
  if (!svg) return;
  svg.classList.add("dim");
  for (const el of svg.querySelectorAll(`[data-id="${id}"]`)) el.classList.add("hot");
}

function initRadar() {
  const grid = $("rdGrid");
  for (const key of Object.keys(RADAR)) {
    radar.off[key] = new Set(RADAR[key].series.filter((x) => !x[2]).map((x) => x[0]));
    radarKeys(key);
    new ResizeObserver(() => buildRadar(key)).observe($(RADAR[key].fig));
  }
  grid.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-rd]");
    if (!btn) return;
    const [key, id] = btn.dataset.rd.split(":");
    const off = radar.off[key];
    if (!off.has(id) && off.size === RADAR[key].series.length - 1) return;
    if (!off.delete(id)) off.add(id);
    btn.setAttribute("aria-pressed", String(!off.has(id)));
    buildRadar(key, true);
    radarHot(btn);
  });
  grid.addEventListener("pointerover", (e) => radarHot(e.target.closest("[data-rd]")));
  grid.addEventListener("focusin", (e) => radarHot(e.target.closest("[data-rd]")));
  grid.addEventListener("focusout", () => radarHot(null));
  if (REDUCED) return grid.classList.add("on");
  const io = new IntersectionObserver((entries) => {
    if (!entries.some((x) => x.isIntersecting)) return;
    grid.classList.add("on");
    io.disconnect();
  }, { threshold: 0.25 });
  io.observe(grid);
}

// The tip sits up and to the right of the point, or on the side given: on a radar, away from the centre, clear of the outlines.
function benchTip(el, x, y, left = false, below = false) {
  const tip = $("benchTip");
  const lines = el && bench.tips.get(el);
  if (!lines) return tip.classList.remove("on");
  tip.textContent = "";
  for (const [v, label, color, hollow] of lines) {
    const p = document.createElement("div");
    if (v === "") {
      p.className = "bench-tip-h";
      p.textContent = label;
      tip.append(p);
      continue;
    }
    if (color) {
      const i = document.createElement("i");
      i.style.cssText = hollow ? `box-shadow:inset 0 0 0 2px ${color}` : `background:${color}`;
      p.append(i);
    }
    const b = document.createElement("b");
    b.textContent = v;
    p.append(b, document.createTextNode(label));
    tip.append(p);
  }
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - r.width - 8, left ? x - r.width - 14 : x + 14))}px`;
  tip.style.top = `${Math.max(8, Math.min(window.innerHeight - r.height - 8, below ? y + 16 : y - r.height - 12))}px`;
  tip.classList.add("on");
}

function initBench() {
  const box = $("tzStats");
  for (const el of [box, $("rdGrid")]) {
    el.addEventListener("pointermove", (e) => {
      const svg = e.target.closest(".rd-svg");
      const r = svg && svg.getBoundingClientRect();
      benchTip(e.target.closest("[data-tip]"), e.clientX, e.clientY, r && e.clientX < r.left + r.width / 2, r && e.clientY > r.top + r.height / 2);
    });
    el.addEventListener("pointerleave", () => benchTip(null));
    el.addEventListener("focusin", (e) => {
      const tipped = e.target.closest("[data-tip]");
      if (!tipped) return;
      const r = (tipped.querySelector(".rd-lab") || tipped).getBoundingClientRect();
      benchTip(tipped, r.left + r.width / 2, r.top);
    });
    el.addEventListener("focusout", () => benchTip(null));
  }
  initRadar();
  box.addEventListener("click", (e) => {
    const b = e.target.closest("[data-top]");
    if (b) benchTopModel(b.dataset.top);
  });
}

function buildBench() {
  const sec = $("bench");
  sec.hidden = !state.cases.length;
  if (sec.hidden || bench.built) return;
  bench.built = true;
  for (const key of Object.keys(BENCH)) benchTable(key);
  benchTop();
}

function branchPictures(bid) {
  const b = state.tree && state.tree.branches[bid];
  if (!b) return [];
  const items = [];
  if (b.parent_branch && (b.draft || b.draft_view)) items.push({ key: "draft", src: mediaUrl(b.draft || b.draft_view, LIGHTBOX_W) });
  if (b.parent_branch && (b.mask_overlay || b.mask)) items.push({ key: "mask", src: mediaUrl(b.mask_overlay || b.mask, LIGHTBOX_W) });
  for (const f of b.frames || []) {
    const fin = Number(f.step) >= (state.tree.steps || 50);
    const src = fin ? b.final_image || f.full_preview || f.preview : f.preview || f.full_preview;
    if (src) items.push({ key: `s${Number(f.step)}`, src: mediaUrl(src, LIGHTBOX_W) });
  }
  if (b.diff_vs_parent) items.push({ key: "heat", src: mediaUrl(b.diff_vs_parent, LIGHTBOX_W) });
  return items;
}

function openLightbox(items, idx = 0) {
  if (!items.length) return;
  lb.items = items;
  lb.idx = Math.max(0, Math.min(items.length - 1, idx));
  $("lbImg").src = lb.items[lb.idx];
  $("lbPrev").hidden = $("lbNext").hidden = items.length < 2;
  if (!$("lightbox").open) $("lightbox").showModal();
}

function stepLightbox(d) {
  if (!lb.items.length) return;
  lb.idx = (lb.idx + d + lb.items.length) % lb.items.length;
  $("lbImg").src = lb.items[lb.idx];
}

/* ---------- Live controls ---------- */

function renderControls() {
  const tree = state.tree;
  const treeTi2i = Boolean(tree && tree.task === "ti2i");
  const showDock = state.live && hasTree();
  $("dock").hidden = !showDock;
  $("newSessionBtn").disabled = state.busy;
  $("stageBar").hidden = !state.busy;
  if ($("ti2iStartBtn")) $("ti2iStartBtn").disabled = state.busy || !state.ti2iUploadB64;
  if ($("ti2iRunBtn")) $("ti2iRunBtn").disabled = state.busy || !state.ti2iUploadB64;
  if (!showDock) return;
  const off = state.busy;
  const ft = state.forkTarget;
  $("genBaseBtn").disabled = off;
  $("aiBtn").disabled = off || !state.selected;
  if ($("advT2i")) $("advT2i").hidden = treeTi2i;
  if ($("advTi2i")) $("advTi2i").hidden = !treeTi2i;
  if (treeTi2i) {
    const parentId = state.selected || tree.root_branch;
    const pBranch = parentId && tree && tree.branches ? tree.branches[parentId] : null;
    const pLabel = pBranch ? (pBranch.label || parentId) : "branch";
    const canSteer = Boolean(pBranch);
    $("humanInstrInput").disabled = off || !canSteer;
    $("humanInstrInput").placeholder = canSteer ? `Steer from ${pLabel} with a custom prompt` : "Load an image to steer";
    $("previewDraftBtn").disabled = off || !canSteer;
    $("forkDenoiseBtn").disabled = off || !canSteer;
  } else {
    $("humanInstrInput").disabled = off || !ft;
    $("humanInstrInput").placeholder = ft ? `Change something at step ${ft.step}` : "Pick a step on the tree";
    $("previewDraftBtn").disabled = off || !ft;
    $("forkDenoiseBtn").disabled = off || !ft;
  }
  $("rerunCodeBtn").disabled = off;
}

function showError(msg) {
  const el = $("errorBanner");
  el.hidden = !msg;
  el.textContent = msg || "";
}

function setProgress(active, step = 0, total = 0, message = "") {
  const bar = $("stageBar");
  const status = $("stageStatus");
  bar.hidden = !active;
  bar.classList.toggle("wait", !(total > 0));
  bar.style.setProperty("--f", total > 0 ? Math.min(1, step / total) : 0);
  status.hidden = !active;
  const label = active ? (message || status.textContent || "Working…") : "";
  if (status.textContent !== label) status.textContent = label;
  if (active) $("viewer").hidden = false;
}

async function apiPost(url, payload = {}) {
  showError("");
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function numOrNull(id) {
  const v = $(id).value;
  return v === "" ? null : Number(v);
}

async function switchCase(caseId) {
  if (!caseId || caseId === state.activeCase || state.busy) return;
  if (state.staticGallery && state.staticGallery[caseId]) {
    applyPayload({ live: false, busy: false, config: {}, active_case: caseId, cases: state.cases, tree: state.staticGallery[caseId] });
    return;
  }
  if (STATIC_SITE) {
    try {
      const res = await fetch(`${STATIC_SITE}/cases/${encodeURIComponent(caseId)}/tree.json`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const tree = await res.json();
      state.staticGallery = state.staticGallery || {};
      state.staticGallery[caseId] = tree;
      applyPayload({ live: false, busy: false, config: {}, active_case: caseId, cases: state.cases, tree });
    } catch (e) {
      showError(e.message);
    }
    return;
  }
  try {
    applyPayload(await apiPost("/api/switch-case", { case_id: caseId }));
  } catch (e) {
    showError(e.message);
  }
}

function clearSessionInputs() {
  $("promptInput").value = "";
  $("ti2iInstrInput").value = "";
  $("humanInstrInput").value = "";
  $("ti2iFileInput").value = "";
  $("ti2iThumb").removeAttribute("src");
  $("ti2iThumb").hidden = true;
  $("ti2iUploadTxt").textContent = "Upload image";
  state.ti2iUploadB64 = "";
  state.ti2iUploadName = "";
}

async function newSession(task) {
  if (!state.live || state.busy) return;
  try {
    const payload = await apiPost("/api/new-session", { task });
    clearSessionInputs();
    applyPayload(payload);
  } catch (err) {
    showError(err.message);
  }
}

/* ---------- State in, screen out ---------- */

function applyPayload(payload) {
  const oldCase = state.activeCase;
  state.live = Boolean(payload.live);
  state.busy = Boolean(payload.busy);
  state.config = payload.config || {};
  if (Array.isArray(payload.cases)) state.cases = payload.cases;
  if (payload.active_case !== undefined) state.activeCase = payload.active_case;
  state.tree = payload.tree;
  if (state.live && state.activeCase !== oldCase) clearSessionInputs();
  if (state.tree && state.tree.task) state.task = state.tree.task;
  if (state.activeCase) state.lastCaseByTask[state.task] = state.activeCase;

  const tree = state.tree;
  const ok = hasTree();
  const root = ok ? tree.branches[tree.root_branch] : null;
  const key = ok ? [state.activeCase, tree.prompt, tree.seed, tree.root_branch, root && root.created_at].join("|") : "";
  const fresh = key !== view.key;
  view.key = key;
  if (fresh) {
    fitStage();
    if (state.live) $("seedInput").value = tree.seed ?? state.config.seed ?? 42;
  }

  let grown = false;
  if (!ok) {
    state.selected = null;
    state.forkTarget = null;
    state.draft = null;
  } else {
    const previousSelected = state.selected;
    if (fresh) {
      state.forkTarget = null;
      state.draft = null;
    }
    if (view.pendingSelect && tree.branches[view.pendingSelect]) {
      grown = view.pendingSelect !== state.selected;
      state.selected = view.pendingSelect;
    } else if (fresh || !tree.branches[state.selected]) {
      state.selected = tree.branches[tree.selected_branch] ? tree.selected_branch : tree.root_branch;
    }
    if (tree.task === "ti2i" && state.selected !== previousSelected) {
      state.forkTarget = null;
      state.draft = null;
    }
    if (state.forkTarget && !tree.branches[state.forkTarget.branchId]) state.forkTarget = null;
    if (state.live && !state.forkTarget && state.selected && tree.branches[state.selected]) {
      const selB = tree.branches[state.selected];
      if (tree.task === "ti2i") {
        state.forkTarget = { branchId: state.selected, step: 0, src: mediaUrl(selB.final_image || "", FULL_W) };
      } else {
        const T = Number(tree.steps || 50);
        const cached = (selB.frames || []).filter((f) => f.has_latent && Number(f.step) > 0 && Number(f.step) < T);
        if (cached.length) {
          const mid = cached.reduce((best, f) => (Math.abs(Number(f.step) - 25) < Math.abs(Number(best.step) - 25) ? f : best), cached[0]);
          state.forkTarget = { branchId: state.selected, step: Number(mid.step), src: mediaUrl(mid.preview || mid.full_preview || selB.final_image || "", FULL_W) };
        }
      }
    }
  }
  view.pendingSelect = null;

  playTok++;
  view.playing = false;
  view.stop = null;
  view.hover = null;
  $("ghost").hidden = true;
  setPlayIcon();

  renderHero();
  const progress = payload.status || {};
  setProgress(state.busy, progress.step || 0, progress.total || 0, progress.message || "");
  $("viewer").hidden = !ok && !state.busy;
  if (fresh) {
    stage.src = "";
    view.u = 0;
  }
  renderTree();
  renderEdit();
  renderControls();
  if (!view.chain) return;
  if (fresh) play(0);
  else if (grown) play(forkU(view.chain));
  else play(Infinity);
}

async function refreshState() {
  const res = await fetch("/api/state");
  applyPayload(await res.json());
}

function connectEvents() {
  const es = new EventSource("/api/events");
  es.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (_) {
      return;
    }
    if (msg.event === "job_start" || msg.event === "status" || msg.event === "progress") {
      state.busy = true;
      setProgress(true, msg.step || 0, msg.total || 0, msg.message || "");
      renderControls();
    } else if (msg.event === "branch_done") {
      if (msg.branch) view.pendingSelect = msg.branch.id;
      refreshState();
    } else if (msg.event === "job_done" || msg.event === "ai_accept") {
      state.busy = false;
      setProgress(false);
      refreshState();
    } else if (msg.event === "job_error") {
      state.busy = false;
      setProgress(false);
      showError(msg.message || "Generation failed.");
      renderControls();
    } else if (msg.event === "tree_updated") {
      refreshState();
    }
  };
}

/* ---------- Wiring ---------- */

function bindUI() {
  setPlayIcon();
  $("copyCodeBtn").innerHTML = ICON.copy;
  initCurtain();
  setCurtain(50);
  initTeaser();
  initFlow();
  initMix();
  initBench();

  const treeEl = $("tree");
  treeEl.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const hit = hitTest(e.clientX, e.clientY);
    if (hit && view.playing) stopPlay();
    const h = view.hover;
    if ((hit && h && hit.bid === h.bid && hit.kind === h.kind && hit.step === h.step) || (!hit && !h)) return;
    setHover(hit);
  });
  treeEl.addEventListener("pointerleave", () => view.hover && setHover(null));
  treeEl.addEventListener("click", (e) => {
    const tn = e.target.closest(".tn");
    let hit = hitTest(e.clientX, e.clientY);
    if (tn && (!hit || hit.bid !== tn.dataset.bid || hit.kind !== tn.dataset.kind)) {
      const ln = view.L.lanes[tn.dataset.bid];
      const fin = ln.keys.find((k) => k.fin);
      hit = tn.dataset.kind === "final"
        ? { kind: "final", bid: ln.b.id, step: view.L.T, src: fin ? fin.src : "" }
        : { kind: tn.dataset.kind, bid: ln.b.id, step: ln.root ? 0 : Number(ln.b.edit_step), src: ln.startSrc };
    }
    if (!hit) return;
    const same = hit.bid === state.selected;
    if (!same) selectBranch(hit.bid);
    if (state.live && hit.kind === "frame" && hit.latent) setForkTarget(hit);
    else if (same) present(hit);
  });

  $("treeNotes").addEventListener("click", (e) => {
    const nt = e.target.closest(".nt");
    if (nt && nt.dataset.bid !== state.selected) selectBranch(nt.dataset.bid);
  });

  const ro = new ResizeObserver(() => {
    if (!view.L || !view.chain || Math.floor(treeEl.clientWidth) === view.L.W) return;
    const resume = view.playing;
    const done = view.chain.total ? view.u / view.chain.total : 1;
    playTok++;
    renderTree();
    if (view.chain) play(resume ? done * view.chain.total : Infinity);
  });
  ro.observe($("treeCard"));

  $("playBtn").addEventListener("click", () => (view.playing ? stopPlay() : play(0)));
  $("stage").addEventListener("click", () => {
    const cur = view.hover || view.stop;
    const items = branchPictures((cur && cur.bid) || state.selected);
    const key = cur ? (cur.kind === "draft" ? "draft" : `s${cur.step}`) : "";
    const idx = items.findIndex((it) => it.key === key);
    if (idx >= 0) openLightbox(items.map((it) => it.src), idx);
    else if (stage.src) openLightbox([stage.src], 0);
  });
  $("cmp").addEventListener("dblclick", () => {
    const srcs = [$("cmpBefore").src, $("cmpAfter").src].filter((s, i) => s && (i === 1 || $("cmp").classList.contains("two")));
    openLightbox(srcs, srcs.length - 1);
  });

  $("lbClose").addEventListener("click", () => $("lightbox").close());
  $("lbPrev").addEventListener("click", () => stepLightbox(-1));
  $("lbNext").addEventListener("click", () => stepLightbox(1));
  $("lightbox").addEventListener("click", (e) => e.target === $("lightbox") && $("lightbox").close());
  $("lightbox").addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") stepLightbox(-1);
    else if (e.key === "ArrowRight") stepLightbox(1);
  });

  $("cases").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-case]");
    if (btn) switchCase(btn.dataset.case);
  });
  $("savedSessions").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-case]");
    if (btn) switchCase(btn.dataset.case);
  });
  $("newSessionBtn").addEventListener("click", () => newSession(state.task));
  const openCase = (e) => {
    const btn = e.target.closest("[data-case]");
    if (!btn || state.busy) return;
    state.bbFilter = "all";
    switchCase(btn.dataset.case);
    $("viewer").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
  };
  $("capGrid").addEventListener("click", openCase);
  $("mixCards").addEventListener("click", openCase);
  // A section starts under the bar, at its first line rather than at its top padding.
  $("navLinks").addEventListener("click", (e) => {
    const a = e.target.closest("a");
    const sec = a && $(a.getAttribute("href").slice(1));
    if (!sec) return;
    e.preventDefault();
    const pad = parseFloat(getComputedStyle(sec).paddingTop) || 0;
    window.scrollTo({ top: sec.getBoundingClientRect().top + window.scrollY + pad - 84, behavior: REDUCED ? "auto" : "smooth" });
  });
  if ($("taskSeg")) {
    $("taskSeg").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-task]");
      if (!btn || state.busy) return;
      const nextTask = btn.dataset.task;
      if (nextTask === state.task) return;
      if (state.live) {
        newSession(nextTask);
        return;
      }
      state.task = nextTask;
      state.bbFilter = "all";
      const list = state.cases.filter((c) => (c.task || "t2i") === nextTask);
      const preferred = state.lastCaseByTask[nextTask];
      const target = list.find((c) => c.id === preferred) || list[0];
      if (target) switchCase(target.id);
      else {
        renderHero();
        renderControls();
      }
    });
  }
  if ($("liveBbSeg")) {
    $("liveBbSeg").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-live-bb]");
      if (!btn || state.busy || !state.live) return;
      try {
        applyPayload(await apiPost("/api/set-backbone", { backbone: btn.dataset.liveBb }));
      } catch (err) {
        showError(err.message);
      }
    });
  }
  if ($("ti2iFileInput")) {
    $("ti2iFileInput").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        if ($("ti2iFileInput").files[0] !== file) return;
        state.ti2iUploadB64 = String(reader.result || "");
        state.ti2iUploadName = file.name;
        if ($("ti2iThumb")) {
          $("ti2iThumb").src = state.ti2iUploadB64;
          $("ti2iThumb").hidden = false;
        }
        if ($("ti2iUploadTxt")) $("ti2iUploadTxt").textContent = file.name.slice(0, 14);
        renderControls();
      };
      reader.readAsDataURL(file);
    });
  }
  const submitTi2iInit = async (autoRun) => {
    if (!state.ti2iUploadB64) return showError("Please upload a source image first.");
    const instr = $("ti2iInstrInput") ? $("ti2iInstrInput").value.trim() : "";
    if (!instr) return showError("Please enter an edit instruction.");
    try {
      const res = await apiPost("/api/ti2i-init", {
        image_b64: state.ti2iUploadB64,
        instruction: instr,
        seed: Number($("seedInput") ? $("seedInput").value || 42 : 42),
        backbone: (state.config && state.config.backbone) || "qwen",
        profile: "v2",
        auto_run: autoRun,
        rounds: 3,
      });
      applyPayload(res);
    } catch (err) {
      showError(err.message);
    }
  };
  if ($("ti2iStartBtn")) $("ti2iStartBtn").addEventListener("click", () => submitTi2iInit(false));
  if ($("ti2iComposer")) {
    $("ti2iComposer").addEventListener("submit", (e) => {
      e.preventDefault();
      submitTi2iInit(true);
    });
  }
  if ($("bbSeg")) {
    $("bbSeg").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-bb]");
      if (!btn || state.busy) return;
      const nextBb = btn.dataset.bb;
      if (nextBb === state.bbFilter) return;
      state.bbFilter = nextBb;
      const taskCases = state.cases.filter((c) => (c.task || "t2i") === state.task);
      const filtered = nextBb === "all" ? taskCases : taskCases.filter((c) => String(c.backbone || "flux").toLowerCase() === nextBb);
      if (filtered.length && !filtered.some((c) => c.id === state.activeCase)) switchCase(filtered[0].id);
      else renderHero();
    });
  }
  $("viewSeg").addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn || btn.disabled) return;
    state.view = btn.dataset.view;
    renderEdit();
  });
  $("strategySeg").addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    state.strategy = btn.dataset.strategy;
    for (const b of $("strategySeg").children) b.setAttribute("aria-pressed", String(b === btn));
  });
  $("advBtn").addEventListener("click", () => {
    $("adv").hidden = !$("adv").hidden;
    $("advBtn").setAttribute("aria-expanded", String(!$("adv").hidden));
  });
  $("errorBanner").addEventListener("click", () => showError(""));

  $("copyCodeBtn").addEventListener("click", async () => {
    const text = $("draftCodeEditor").hidden ? $("codeVal").textContent : $("draftCodeEditor").value;
    await navigator.clipboard.writeText(text || "");
    $("copyCodeBtn").innerHTML = ICON.check;
    setTimeout(() => { $("copyCodeBtn").innerHTML = ICON.copy; }, 1200);
  });

  const loadDemo = async () => {
    try {
      applyPayload(await apiPost("/api/demo"));
    } catch (e) {
      showError(e.message);
    }
  };
  $("demoBtn").addEventListener("click", loadDemo);
  $("heroDemoBtn").addEventListener("click", loadDemo);

  $("composer").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiPost("/api/generate-base", { prompt: $("promptInput").value.trim(), seed: Number($("seedInput").value || 42) });
    } catch (err) {
      showError(err.message);
    }
  });

  $("aiBtn").addEventListener("click", async () => {
    try {
      if (state.tree && state.tree.task === "ti2i") {
        await apiPost("/api/ti2i-ai-takeover", { branch_id: state.selected || state.tree.root_branch, rounds: 3, profile: state.tree.profile || "v2" });
      } else {
        await apiPost("/api/ai-takeover", { branch_id: state.selected, strategy: state.strategy, rounds: 2 });
      }
    } catch (e) {
      showError(e.message);
    }
  });

  $("previewDraftBtn").addEventListener("click", async () => {
    const treeTi2i = Boolean(state.tree && state.tree.task === "ti2i");
    if (treeTi2i) {
      const parentBranch = state.selected || state.tree.root_branch;
      if (!parentBranch) return;
      try {
        setProgress(true);
        const res = await apiPost("/api/ti2i-human-draft", {
          parent_branch: parentBranch,
          instruction: $("humanInstrInput").value.trim(),
          profile: state.tree.profile || "v2",
        });
        if ((state.selected || state.tree.root_branch) !== parentBranch) return;
        state.draft = res.draft;
        const pBr = state.tree.branches[parentBranch];
        state.forkTarget = { branchId: parentBranch, step: res.draft.edit_step, src: pBr ? mediaUrl(pBr.final_image, FULL_W) : "" };
        if (res.draft.controls) {
          if ($("advTi2iMode")) $("advTi2iMode").value = res.draft.controls.mode || "";
          if ($("advTi2iRegion")) $("advTi2iRegion").value = res.draft.controls.region_mode || "";
          if ($("advTi2iStart")) $("advTi2iStart").value = res.draft.controls.start_step ?? "";
          if ($("advTi2iLam")) $("advTi2iLam").value = res.draft.controls.lam ?? "";
          if ($("advTi2iCfg")) $("advTi2iCfg").value = res.draft.controls.tar_cfg ?? "";
          if ($("advTi2iBeta")) $("advTi2iBeta").value = res.draft.controls.beta ?? "";
        }
        showStage(mediaUrl(res.draft.overlay_image || res.draft.draft_image, FULL_W));
        renderEdit();
      } catch (e) {
        showError(e.message);
      } finally {
        setProgress(false);
      }
      return;
    }
    const ft = state.forkTarget;
    if (!ft) return;
    try {
      setProgress(true);
      const res = await apiPost("/api/human-draft", { parent_branch: ft.branchId, edit_step: ft.step, instruction: $("humanInstrInput").value.trim() });
      state.draft = res.draft;
      $("advReentry").value = res.draft.reentry_step;
      showStage(mediaUrl(res.draft.overlay_image || res.draft.draft_image, FULL_W));
      renderEdit();
    } catch (e) {
      showError(e.message);
    } finally {
      setProgress(false);
    }
  });

  $("rerunCodeBtn").addEventListener("click", async () => {
    if (!state.draft) return;
    try {
      const res = await apiPost("/api/human-rerun-code", { draft_id: state.draft.id, code: $("draftCodeEditor").value });
      state.draft = { ...res.draft, rev: Date.now() };
      renderEdit();
    } catch (e) {
      showError(e.message);
    }
  });

  $("steerForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const treeTi2i = Boolean(state.tree && state.tree.task === "ti2i");
    if (treeTi2i) {
      const parentBranch = state.selected || state.tree.root_branch;
      if (!parentBranch) return;
      const draft = state.draft?.parent_branch === parentBranch ? state.draft : null;
      try {
        await apiPost("/api/ti2i-human-fork", {
          parent_branch: parentBranch,
          instruction: $("humanInstrInput").value.trim(),
          draft_id: draft ? draft.id : null,
          code: draft ? $("draftCodeEditor").value : null,
          mode: $("advTi2iMode") ? ($("advTi2iMode").value || null) : null,
          region_mode: $("advTi2iRegion") ? ($("advTi2iRegion").value || null) : null,
          start_step: numOrNull("advTi2iStart"),
          lam: numOrNull("advTi2iLam"),
          tar_cfg: numOrNull("advTi2iCfg"),
          beta: numOrNull("advTi2iBeta"),
          profile: state.tree.profile || "v2",
        });
        state.draft = null;
      } catch (err) {
        showError(err.message);
      }
      return;
    }
    const ft = state.forkTarget;
    if (!ft) return;
    try {
      const reentry = Number($("advReentry").value || 0);
      await apiPost("/api/human-fork", {
        parent_branch: ft.branchId,
        edit_step: ft.step,
        instruction: $("humanInstrInput").value.trim(),
        draft_id: state.draft ? state.draft.id : null,
        code: state.draft ? $("draftCodeEditor").value : null,
        reentry_step: reentry > 0 ? reentry : null,
        eps_mode: $("advEps").value || null,
        sde_steps: numOrNull("advSdeSteps"),
        eta: numOrNull("advEta"),
      });
      state.draft = null;
    } catch (err) {
      showError(err.message);
    }
  });
}

function loadGithubStars() {
  const wrap = $("ghStars");
  const val = $("ghStarVal");
  if (!wrap || !val) return;
  const show = (n) => {
    if (typeof n !== "number" || !Number.isFinite(n)) return;
    val.textContent = n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k` : String(n);
    wrap.hidden = false;
  };
  try {
    const cached = JSON.parse(sessionStorage.getItem("cap_gh_stars") || "null");
    if (cached && Date.now() - cached.t < 600000) return show(cached.n);
  } catch (_) {}
  fetch("https://api.github.com/repos/Hongyang-Du/code_as_pixels", { headers: { Accept: "application/vnd.github+json" } })
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (!d || typeof d.stargazers_count !== "number") return;
      show(d.stargazers_count);
      try { sessionStorage.setItem("cap_gh_stars", JSON.stringify({ n: d.stargazers_count, t: Date.now() })); } catch (_) {}
    })
    .catch(() => {});
}

document.addEventListener("DOMContentLoaded", () => {
  document.body.classList.toggle("studio-app", IS_STUDIO_APP);
  if (IS_STUDIO_APP) {
    document.title = "Code as Pixels";
    for (const id of ["navLinks", "ghBtn", "paperBadge", "teaser", "how", "mix", "caps", "bench"]) {
      const el = $(id);
      if (el) el.hidden = true;
    }
  }
  bindUI();
  if (!IS_STUDIO_APP) loadGithubStars();
  if (window.__CAP_STATIC_GALLERY__) {
    state.staticGallery = window.__CAP_STATIC_GALLERY__;
    const ids = Object.keys(state.staticGallery);
    const cases = ids.map((id) => {
      const tr = state.staticGallery[id];
      const bs = tr.branches || {};
      const sel = bs[tr.selected_branch] || bs[tr.root_branch];
      return { id, task: tr.task || "t2i", category: tr.category || "", prompt: tr.prompt || id, backbone: tr.backbone || "flux", n_branches: Object.keys(bs).length, thumb: sel ? sel.final_image || "" : "" };
    });
    applyPayload({ live: false, busy: false, config: {}, active_case: ids[0], cases, tree: state.staticGallery[ids[0]] });
  } else if (STATIC_SITE) {
    fetch(`${STATIC_SITE}/manifest.json`)
      .then((r) => r.json())
      .then(async (m) => {
        const cases = Array.isArray(m.cases) ? m.cases : [];
        const initId = m.active_case || (cases[0] && cases[0].id);
        if (!initId) return;
        const tree = await fetch(`${STATIC_SITE}/cases/${encodeURIComponent(initId)}/tree.json`).then((r) => r.json());
        state.staticGallery = { [initId]: tree };
        applyPayload({ live: false, busy: false, config: {}, active_case: initId, cases, tree });
      })
      .catch((e) => showError(e.message || "Failed to load showcase gallery."));
  } else if (window.__CAP_STATIC_TREE__) {
    applyPayload({ live: false, busy: false, config: {}, tree: window.__CAP_STATIC_TREE__ });
  } else {
    refreshState();
    connectEvents();
  }
});
