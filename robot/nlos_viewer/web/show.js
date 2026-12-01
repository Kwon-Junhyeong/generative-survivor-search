/* Presentation screen of the NLOS robot (show.html, served at /show by viewer_node.py): for an audience, read-only.
   It reads /api/stream, /api/map, /api/robot, /api/search_pred, /api/search_hyp and /api/camera.mjpg and never sends
   a request that changes anything on the robot. Left: the map with the symbols of the operator console (icons.js)
   and a legend; the view frames itself (known map, robot, target, likely source positions). Right: what the robot
   is doing in words (state.js), one small map per generated hypothesis with its weight, and a few facts.
   With ?demo, demo.js supplies a synthetic state instead of the robot. */
"use strict";

const $ = id => document.getElementById(id);
const KS = () => Math.max(1, Math.min(2, innerWidth / 1280));     // symbols and labels grow with the screen
let st = null, lastMsg = -1e9, robot = null;
let grid = null, gridImg = null, mapSeq = -1, box = null;          // box: extent of the known cells (m)
let predImg = null, predGrid = null, predT = null, hatchCv = null;
let hyp = null, hypT = null, hypKey = "";
const view = { x: 0, y: 0, scale: 40, init: false, cy: 0 };   // cy: screen row of the view center
const trail = [];
let traveled = 0, camOk = false;
const DEMO = typeof NLOSDemo !== "undefined" && NLOSDemo.enabled;

// ======================= data (read only) =======================
function connect() {
  const es = new EventSource("/api/stream");
  es.onmessage = e => {
    st = JSON.parse(e.data); lastMsg = performance.now();
    if (st.map_seq !== mapSeq) loadMap();
    const se = st.search || {};
    if (se.pred_t && se.pred_t !== predT) loadPred(se.pred_t);
    else if (!se.pred_t && predT !== null) { predImg = null; predGrid = null; predT = null; }   // search state cleared (map reset, new search)
    if (se.hyp_t && se.hyp_t !== hypT) loadHyp(se.hyp_t);
    else if (!se.hyp_t && hypT !== null) { hyp = null; hypT = null; hypKey = ""; }
  };
  es.onerror = () => { es.close(); setTimeout(connect, 1000); };
}
async function loadRobot() {
  try { robot = await (await fetch("/api/robot")).json(); } catch (e) { setTimeout(loadRobot, 2000); }
}
function knownBox(g, isKnown) {                                     // extent of the known cells of a grid, in meters
  let i0 = g.w, i1 = -1, j0 = g.h, j1 = -1;
  for (let j = 0; j < g.h; j++) for (let i = 0; i < g.w; i++) if (isKnown(j * g.w + i)) {
    if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j;
  }
  return i1 < 0 ? null : { x0: g.ox + i0 * g.res, x1: g.ox + (i1 + 1) * g.res, y0: g.oy + j0 * g.res, y1: g.oy + (j1 + 1) * g.res };
}
// binary /map (as in app.js loadMap), plus the extent of its known cells for framing the view
let mapBusy = false, mapAsked = -2;
async function loadMap() {
  if (mapBusy || (st && st.map_seq === mapAsked)) return;
  mapBusy = true; if (st) mapAsked = st.map_seq;
  try {
    const r = await fetch("/api/map?seq=" + mapSeq, { cache: "no-store" });
    if (r.status === 200) {
      const buf = await r.arrayBuffer(), dv = new DataView(buf);
      const seq = dv.getUint32(0, true), w = dv.getUint32(4, true), h = dv.getUint32(8, true);
      const res = dv.getFloat32(12, true), ox = dv.getFloat32(16, true), oy = dv.getFloat32(20, true);
      const cells = new Int8Array(buf, 32, w * h);
      const off = document.createElement("canvas"); off.width = w; off.height = h;
      const oc = off.getContext("2d"), img = oc.createImageData(w, h), px = img.data;
      for (let j = 0; j < h; j++) {
        const row = (h - 1 - j) * w;                                // grid row 0 is the bottom of the map
        for (let i = 0; i < w; i++) {
          const v = cells[j * w + i], k = (row + i) * 4;
          const c = v < 0 ? [18, 18, 20] : v >= 65 ? [236, 236, 238] : v <= 25 ? [44, 44, 48] : [112, 112, 118];
          px[k] = c[0]; px[k + 1] = c[1]; px[k + 2] = c[2]; px[k + 3] = 255;
        }
      }
      oc.putImageData(img, 0, 0);
      grid = { w, h, res, ox, oy }; gridImg = off; mapSeq = seq; box = knownBox(grid, c => cells[c] >= 0);
    }
  } catch (e) {}
  mapBusy = false;
}
// mean predicted free space (one byte per model cell) as the alpha of a white image, hatched when drawn
async function loadPred(t) {
  predT = t;
  try {
    const r = await fetch("/api/search_pred", { cache: "no-store" });
    if (r.status !== 200) return;
    const d = await r.json(), n = d.grid.n, raw = atob(d.pred);
    const off = document.createElement("canvas"); off.width = n; off.height = n;
    const oc = off.getContext("2d"), img = oc.createImageData(n, n);
    for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
      const k = ((n - 1 - row) * n + col) * 4;                      // grid row 0 = bottom
      img.data[k] = img.data[k + 1] = img.data[k + 2] = 255; img.data[k + 3] = Math.round(raw.charCodeAt(row * n + col) * 0.7);
    }
    oc.putImageData(img, 0, 0); predImg = off; predGrid = d.grid;
  } catch (e) {}
}
// the map hypotheses of the last decision: bits, row 0 = bottom, most significant bit first
function bits(b64, count) {
  const raw = atob(b64), out = new Uint8Array(count);
  for (let i = 0; i < count; i++) out[i] = (raw.charCodeAt(i >> 3) >> (7 - (i & 7))) & 1;
  return out;
}
async function loadHyp(t) {
  hypT = t;
  try {
    const r = await fetch("/api/search_hyp", { cache: "no-store" });
    if (r.status !== 200) return;
    const d = await r.json(), n = d.grid.n, m = n * n, free = bits(d.free, d.k * m);
    hyp = { k: d.k, n, grid: d.grid, of: bits(d.of, m), oo: bits(d.oo, m),
            free: Array.from({ length: d.k }, (_, i) => free.subarray(i * m, (i + 1) * m)) };
  } catch (e) {}
}

// ======================= map =======================
function sizeCanvas(cv) {
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return [w, h];
}
// the view frames the known map, the robot, the target and the likely source positions, and eases towards it
function frameView(W, H) {
  let b = box ? Object.assign({}, box) : null;
  const add = (x, y) => {
    if (!b) b = { x0: x, x1: x, y0: y, y1: y };
    b.x0 = Math.min(b.x0, x); b.x1 = Math.max(b.x1, x); b.y0 = Math.min(b.y0, y); b.y1 = Math.max(b.y1, y);
  };
  const se = st && st.search;
  if (st && st.pose) add(st.pose[0], st.pose[1]);
  if (se && st.frame === "map") {
    if (se.target) add(se.target[0], se.target[1]);
    const ws = (se.info && se.info.weights) || [];
    (se.goals_xy || []).forEach((g, i) => { if (g && (ws[i] || 0) >= 0.1) add(g[0], g[1]); });
  }
  const lg = $("legend"), cam = $("camBox"), dp = window.devicePixelRatio || 1;
  const strip = Math.max(lg.offsetParent ? lg.offsetHeight : 0, cam.offsetParent && !cam.classList.contains("big") ? cam.offsetHeight : 0);
  const Hm = H - (strip ? (strip + 28) * dp : 0);                         // rows above the legend and the camera
  view.cy = Hm / 2;
  if (!b) return;
  const pad = 1.6, tx = (b.x0 + b.x1) / 2, ty = (b.y0 + b.y1) / 2;
  const ts = Math.max(8, Math.min(W / (b.x1 - b.x0 + 2 * pad), Hm / (b.y1 - b.y0 + 2 * pad)));
  if (!view.init) { view.x = tx; view.y = ty; view.scale = ts; view.init = true; return; }
  view.x += (tx - view.x) * 0.05; view.y += (ty - view.y) * 0.05; view.scale += (ts - view.scale) * 0.05;
}
function drawMap() {
  const cv = $("map"), ctx = cv.getContext("2d"), [W, H] = sizeCanvas(cv), d = NLOSIcons.dpr(), I = NLOSIcons;
  ctx.fillStyle = "#0c0c0d"; ctx.fillRect(0, 0, W, H);
  frameView(W, H);
  const S = view.scale, w2s = (x, y) => [W / 2 + (x - view.x) * S, view.cy - (y - view.y) * S];
  const pose = st && st.pose, inMap = st && st.frame === "map", se = st && st.search, nav = st && st.nav;
  if (gridImg && inMap) {
    const [sx, sy] = w2s(grid.ox, grid.oy + grid.h * grid.res);
    ctx.imageSmoothingEnabled = S * grid.res < 3;
    ctx.drawImage(gridImg, sx, sy, grid.w * grid.res * S, grid.h * grid.res * S);
  }
  if (predImg && inMap) {                                           // predicted (not observed) free space: hatch
    const n = predGrid.n, c = predGrid.cell, [ox, oy] = predGrid.origin, [sx, sy] = w2s(ox, oy + n * c);
    if (!hatchCv || hatchCv.width !== W || hatchCv.height !== H) { hatchCv = document.createElement("canvas"); hatchCv.width = W; hatchCv.height = H; }
    const hc = hatchCv.getContext("2d");
    hc.globalCompositeOperation = "source-over"; hc.clearRect(0, 0, W, H);
    hc.imageSmoothingEnabled = true; hc.imageSmoothingQuality = "high";
    hc.drawImage(predImg, sx, sy, n * c * S, n * c * S);
    hc.globalCompositeOperation = "source-in"; hc.fillStyle = I.hatchPattern(hc); hc.fillRect(0, 0, W, H);
    hc.globalCompositeOperation = "source-over";
    ctx.drawImage(hatchCv, 0, 0);
  }
  if (pose) {
    const last = trail[trail.length - 1];
    if (!last || Math.hypot(pose[0] - last[0], pose[1] - last[1]) > 0.05) {
      if (last && Math.hypot(pose[0] - last[0], pose[1] - last[1]) < 1.0) traveled += Math.hypot(pose[0] - last[0], pose[1] - last[1]);
      trail.push([pose[0], pose[1]]); if (trail.length > 4000) trail.shift();
    }
  }
  if (trail.length > 1) {
    ctx.save(); ctx.strokeStyle = "rgba(160,160,170,.75)"; ctx.lineWidth = 1.5 * d; ctx.lineJoin = "round";
    ctx.beginPath(); trail.forEach(([x, y], i) => { const [a, b] = w2s(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }); ctx.stroke();
    ctx.restore();
  }
  if (nav && inMap && nav.plan && nav.plan.length >= 4) {
    const pts = []; for (let i = 0; i < nav.plan.length; i += 2) pts.push(w2s(nav.plan[i], nav.plan[i + 1]));
    I.route(ctx, pts);
  }
  if (pose) {
    const c = Math.cos(pose[2]), s = Math.sin(pose[2]), tf = (x, y) => w2s(pose[0] + c * x - s * y, pose[1] + s * x + c * y);
    if (st.scan) {
      ctx.fillStyle = "#6aa6ff"; const r = Math.max(1.8 * d, S * 0.02);
      for (let i = 0; i < st.scan.length; i += 2) { const [a, b] = tf(st.scan[i], st.scan[i + 1]); ctx.fillRect(a - r / 2, b - r / 2, r, r); }
    }
    if (st.audio && st.audio.doa) {                                 // heard direction with its error (26.5 deg)
      const t = st.audio.doa[0], [a, b] = tf(0, 0), [e, f] = tf(Math.cos(t), Math.sin(t));
      I.bearing(ctx, a, b, Math.atan2(f - b, e - a), 26.5 * Math.PI / 180, Math.min(260 * d, Math.max(90 * d, 4.0 * S)), null);        // named in the legend
    }
  }
  if (se && inMap) {
    const goals = se.goals_xy || [], ws = (se.info && se.info.weights) || [], best = ws.length ? ws.indexOf(Math.max(...ws)) : -1;
    goals.map((g, i) => [g, ws[i] || 0, i]).filter(([g]) => g).sort((p, q) => p[1] - q[1]).forEach(([g, w, i]) => {
      const [a, b] = w2s(g[0], g[1]);
      I.victim(ctx, a, b, w, { best: i === best, label: w >= 0.1 ? Math.round(w * 100) + "%" : null });
    });
    if (se.waypoint) { const [a, b] = w2s(se.waypoint[0], se.waypoint[1]); I.waypoint(ctx, a, b, "Next stop"); }
    if (se.target) { const [a, b] = w2s(se.target[0], se.target[1]); I.objective(ctx, a, b, "Target"); }
    (se.failed_xy || []).forEach(([fx, fy], i) => { const [a, b] = w2s(fx, fy); I.blocked(ctx, a, b, i ? null : "Blocked"); });
  }
  if (pose) {
    const c = Math.cos(pose[2]), s = Math.sin(pose[2]);
    I.robot(ctx, (x, y) => w2s(pose[0] + c * x - s * y, pose[1] + s * x + c * y), S, robot, { listening: !!(st.audio && st.audio.active) });
  }
  // scale bar, top left (the legend and the camera take the bottom)
  const m = S < 18 * d ? 5 : 1, bw = m * S, x0 = 22 * d, y0 = 40 * d;
  ctx.fillStyle = "#f3f3f4"; ctx.fillRect(x0, y0, bw, 2 * d);
  ctx.fillRect(x0, y0 - 4 * d, 1.5 * d, 6 * d); ctx.fillRect(x0 + bw - 1.5 * d, y0 - 4 * d, 1.5 * d, 6 * d);
  ctx.font = `500 ${12 * d}px Pretendard, system-ui`; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText(m + " m", x0, y0 - 9 * d);
}

// ======================= legend: the console's own symbols =======================
function buildLegend() {
  const I = NLOSIcons, items = [
    ["Robot", (c, w, h) => I.arrow(c, (x, y) => [w / 2 + x * 10, h / 2 - y * 10], 1, {})],
    ["Walls seen by LiDAR", (c, w, h, d) => { c.fillStyle = "#ececee"; c.fillRect(w * 0.12, h / 2 - 1.5 * d, w * 0.76, 3 * d); c.fillStyle = "#6aa6ff"; for (const u of [0.25, 0.5, 0.75]) c.fillRect(w * u - 1.5 * d, h / 2 - 5 * d, 3 * d, 3 * d); }],
    ["Predicted free space", (c, w, h) => { c.fillStyle = I.hatchPattern(c); c.fillRect(w * 0.12, h * 0.15, w * 0.76, h * 0.7); }],
    ["Heard sound direction and error", (c, w, h) => I.bearing(c, w * 0.12, h * 0.78, -0.45, 0.42, w * 0.78, null)],
    ["Candidate source positions and weights", (c, w, h) => I.victim(c, w / 2, h / 2, 0.25, { best: false })],
    ["Next listening stop", (c, w, h) => I.waypoint(c, w / 2, h / 2, null)],
    ["Frontier it is heading to", (c, w, h) => I.objective(c, w / 2, h / 2, null)],
    ["Path driven · planned path", (c, w, h, d) => { c.strokeStyle = "rgba(160,160,170,.85)"; c.lineWidth = 1.5 * d; c.beginPath(); c.moveTo(w * 0.1, h / 2); c.lineTo(w * 0.45, h / 2); c.stroke(); I.route(c, [[w * 0.5, h / 2], [w * 0.92, h / 2]]); }],
  ];
  const el = $("legend"); el.innerHTML = "";
  const k = KS(), dp = window.devicePixelRatio || 1, cw = 40 * k, ch = 24 * k;
  for (const [name, fn] of items) {
    const row = document.createElement("div"), cv = document.createElement("canvas");
    cv.width = Math.round(cw * dp); cv.height = Math.round(ch * dp); cv.style.width = cw + "px"; cv.style.height = ch + "px";
    fn(cv.getContext("2d"), cv.width, cv.height, I.dpr());
    row.appendChild(cv); row.appendChild(document.createTextNode(name)); el.appendChild(row);
  }
}

// ======================= the predicted maps, one small map per hypothesis =======================
// sorted by weight, cropped to the observed and generated cells; redrawn when hypotheses, weights, width or pose change
function drawHyps() {
  const el = $("hyps"), se = (st && st.search) || {}, ws = (se.info && se.info.weights) || [];
  if (!hyp) {
    if (hypKey !== "none") { hypKey = "none"; el.innerHTML = '<div class="empty">Shown here after the first decision.</div>'; $("hypN").textContent = ""; }
    return;
  }
  const key = [hypT, ws.join(","), Math.round(el.clientWidth), st && st.pose ? st.pose.map(v => v.toFixed(1)).join(",") : ""].join("|");
  if (key === hypKey) return;
  hypKey = key;
  const { k, n, of, oo, free, grid: g } = hyp, m = n * n;
  let i0 = n, i1 = -1, j0 = n, j1 = -1;                             // crop: observed cells and every generated free cell
  for (let c = 0; c < m; c++) {
    let on = of[c] || oo[c];
    for (let h = 0; h < k && !on; h++) on = free[h][c];
    if (on) { const i = c % n, j = (c / n) | 0; if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j; }
  }
  if (i1 < 0) return;
  const side = Math.min(n, Math.max(i1 - i0, j1 - j0) + 7);         // square with a margin of 3 cells
  const ci = Math.max(0, Math.min(n - side, Math.round((i0 + i1 + 1 - side) / 2))), cj = Math.max(0, Math.min(n - side, Math.round((j0 + j1 + 1 - side) / 2)));
  const order = Array.from({ length: k }, (_, h) => h).sort((a, b) => (ws[b] || 0) - (ws[a] || 0));
  const wmax = Math.max(1e-6, ...order.map(h => ws[h] || 0)), goals = se.goals_xy || [];
  $("hypN").textContent = "(" + k + ")";
  el.innerHTML = "";
  order.forEach((h, rank) => {
    const w = ws[h] || 0, fig = document.createElement("figure"), cv = document.createElement("canvas");
    if (rank === 0 && ws.length) fig.className = "best";
    const off = document.createElement("canvas"); off.width = off.height = side;
    const oc = off.getContext("2d"), img = oc.createImageData(side, side), px = img.data, a = 0.28 + 0.62 * (w / wmax);
    for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) {
      const c = (cj + j) * n + ci + i, q = ((side - 1 - j) * side + i) * 4;       // row 0 = bottom
      let r = 18, gg = 18, b = 20;
      if (oo[c]) { r = 236; gg = 236; b = 238; }
      else if (of[c]) { r = 62; gg = 62; b = 67; }
      else if (free[h][c]) { r = 18 + (240 - 18) * a; gg = 18 + (169 - 18) * a; b = 20 + (59 - 20) * a; }   // generated: amber, brighter with weight
      px[q] = r; px[q + 1] = gg; px[q + 2] = b; px[q + 3] = 255;
    }
    oc.putImageData(img, 0, 0);
    fig.appendChild(cv);
    const cap = document.createElement("figcaption");
    cap.textContent = ws.length ? Math.round(w * 100) + "%" : "—";
    fig.appendChild(cap); el.appendChild(fig);
    const dp = window.devicePixelRatio || 1, px2 = Math.max(32, Math.round(cv.getBoundingClientRect().width * dp));
    cv.width = cv.height = px2;
    const ctx = cv.getContext("2d"), s = px2 / side;
    ctx.imageSmoothingEnabled = false; ctx.drawImage(off, 0, 0, px2, px2);
    const cell = (x, y) => [((x - g.origin[0]) / g.cell - ci) * s, px2 - ((y - g.origin[1]) / g.cell - cj) * s];
    if (goals[h]) {                                                 // likely source position in this map
      const [x, y] = cell(goals[h][0], goals[h][1]);
      ctx.strokeStyle = "#f3f3f4"; ctx.lineWidth = 1.5 * dp; ctx.beginPath(); ctx.arc(x, y, 3.5 * dp, 0, 2 * Math.PI); ctx.stroke();
    }
    if (st && st.pose) {
      const [x, y] = cell(st.pose[0], st.pose[1]);
      ctx.fillStyle = "#5b9dff"; ctx.beginPath(); ctx.arc(x, y, 3 * dp, 0, 2 * Math.PI); ctx.fill();
    }
  });
}

// ======================= words =======================
// right column: story and progress, who drives, facts, camera inset, hypothesis maps
function panel() {
  const alive = performance.now() - lastMsg < 3000;
  $("lost").hidden = alive || !st;
  const s = NLOSState.story(st, alive || !st), a = NLOSState.authority(st, alive);
  $("title").textContent = s.title; $("sub").textContent = s.sub || "";
  const pr = $("prog"); pr.classList.toggle("on", s.progress != null);
  if (s.progress != null) pr.firstElementChild.style.width = Math.round(s.progress * 100) + "%";
  [...$("steps").children].forEach((li, i) => li.classList.toggle("on", i === s.step));
  const who = $("who"); who.className = "who " + a.key; who.innerHTML = `<i></i>${a.text}`;
  const se = (st && st.search) || {}, ws = (se.info && se.info.weights) || [];
  const rows = [
    ["Method", NLOSState.METHOD[se.method] || "—"],
    ["Decisions", se.step ? `${se.step}` + (se.plan_s != null ? ` · ${Number(se.plan_s).toFixed(1)} s each` : "") : "—"],
    ["Heard direction", se.heard != null ? `${String(Math.round(se.heard)).padStart(3, "0")}° (map frame) · from ${se.n_obs || 0} stops` : "—"],
    ["Distance driven", traveled > 0.05 ? traveled.toFixed(1) + " m" : "—"],
  ];
  $("facts").innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join("");
  // camera inset: the stream is opened while the camera publishes (a GET; nothing is sent to the robot)
  const cam = st && st.rates && st.rates.camera, live = !DEMO && !!(cam && cam.age !== null && cam.age < 3);
  $("camBox").hidden = !(live || DEMO); $("camBox").classList.toggle("ph", DEMO);
  if (live && !camOk) { $("cam").src = "/api/camera.mjpg?" + Date.now(); camOk = true; }
  if (!live && camOk) { $("cam").removeAttribute("src"); camOk = false; }
  drawHyps();
}

// ======================= loop =======================
// map every animation frame, panel every 200 ms; legend and hypothesis maps are redrawn when the symbol scale changes
let lastPanel = 0, lastK = 0;
function frame(t) {
  if (KS() !== lastK) { lastK = KS(); NLOSIcons.scale(lastK); buildLegend(); hypKey = ""; }
  drawMap();
  if (t - lastPanel > 200) { lastPanel = t; panel(); }
  requestAnimationFrame(frame);
}
loadRobot();
$("camBox").onclick = () => $("camBox").classList.toggle("big");   // local view only: larger camera picture
if (DEMO) {                                                        // ?demo: synthetic state, for design checks without the robot
  NLOSDemo.start(s => { st = s; lastMsg = performance.now(); },
                 (g, img, known) => { grid = g; gridImg = img; mapSeq = 1; box = known; },
                 (pg, img) => { predGrid = pg; predImg = img; },
                 h => { hyp = h; hypT = 1; });
} else connect();
requestAnimationFrame(frame);
