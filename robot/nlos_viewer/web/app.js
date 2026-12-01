/* Operator console of the NLOS robot (index.html, served at / by viewer_node.py): 2D map with the search overlays,
   LiDAR and sound-direction polar plots, sensor / process / search panels, joystick and keyboard driving,
   emergency stop, Nav2 goals by map click, map save / reset and rosbag recording.
   Reads /api/stream (server-sent events, 10 Hz), /api/map, /api/search_pred, /api/robot and /api/camera.mjpg;
   sends POST /api/cmd, /api/estop, /api/goal, /api/proc, /api/search_start ... (see make_handler in viewer_node.py).
   Robot frame: x forward, y left, angles counter-clockwise from the front. Map: meters in the map frame.
   With ?demo, demo.js supplies a synthetic state instead of the robot. */
"use strict";

const $ = id => document.getElementById(id);
const DPR = () => window.devicePixelRatio || 1;
let st = null, lastMsg = -1e9, robot = null;
let grid = null, gridImg = null, mapSeq = -1, mapTime = null;
const view = { x: 0, y: 0, scale: 60, follow: true, layers: { map: true, scan: true, sound: true, grid: true, pred: true } };
let predImg = null, predGrid = null, predT = null, hatchCv = null;
let goalHidden = null;             // xy of the map-click goal that was on the map when it was erased: not drawn again
let speed = 0.4, lidarRange = 5;
// shared with the 3D view (view3d.js, ES module)
window.NLOS = {
  mode: "2d",
  get st() { return st; }, get robot() { return robot; },
  get grid() { return grid; }, get gridImg() { return gridImg; }, get mapSeq() { return mapSeq; },
};

// ======================= data =======================
// stream: a new map, a new prediction or a cleared search state triggers its fetch; reconnects after 1 s
function connect() {
  const es = new EventSource("/api/stream");
  es.onmessage = e => {
    st = JSON.parse(e.data); lastMsg = performance.now();
    if (st.map_seq !== mapSeq) loadMap();
    if (st.search && st.search.pred_t && st.search.pred_t !== predT) loadPred(st.search.pred_t);
    else if (st.search && !st.search.pred_t && predT !== null) { predImg = null; predGrid = null; predT = null; }   // search state cleared (map reset, new search)
  };
  es.onerror = () => { es.close(); setTimeout(connect, 1000); };
}
async function loadRobot() {
  try { robot = await (await fetch("/api/robot")).json(); } catch (e) { setTimeout(loadRobot, 2000); }
}
// binary /map (header layout: Console.on_map in viewer_node.py) painted into an offscreen canvas, top row = largest y
let mapBusy = false, mapAsked = -2;
async function loadMap() {
  if (mapBusy || (st && st.map_seq === mapAsked)) return;     // one request per new map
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
        const row = (h - 1 - j) * w;                     // grid row 0 is the bottom of the map
        for (let i = 0; i < w; i++) {
          const v = cells[j * w + i], k = (row + i) * 4;
          let r_, g_, b_;
          // operations palette: dark unknown, mid-gray free, light walls (walls carry the information)
          if (v < 0) { r_ = 18; g_ = 18; b_ = 20; }                  // unknown
          else if (v >= 65) { r_ = 236; g_ = 236; b_ = 238; }        // occupied
          else if (v <= 25) { r_ = 44; g_ = 44; b_ = 48; }           // free
          else { r_ = 112; g_ = 112; b_ = 118; }
          px[k] = r_; px[k + 1] = g_; px[k + 2] = b_; px[k + 3] = 255;
        }
      }
      oc.putImageData(img, 0, 0);
      const first = !grid;
      grid = { w, h, res, ox, oy }; gridImg = off; mapSeq = seq; mapTime = performance.now();
      if (first && !view.follow) fitMap();
    }
  } catch (e) {}
  mapBusy = false;
}

// predicted free space of the unknown cells (mean of the generated map hypotheses), model grid 0.2 m;
// one byte per cell (0..255) becomes the alpha of the hatch
async function loadPred(t) {
  predT = t;
  try {
    const r = await fetch("/api/search_pred", { cache: "no-store" });
    if (r.status !== 200) return;
    const d = await r.json(), n = d.grid.n, raw = atob(d.pred);
    const off = document.createElement("canvas"); off.width = n; off.height = n;
    const oc = off.getContext("2d"), img = oc.createImageData(n, n);
    for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
      const v = raw.charCodeAt(row * n + col), k = ((n - 1 - row) * n + col) * 4;   // grid row 0 = bottom
      img.data[k] = 96; img.data[k + 1] = 165; img.data[k + 2] = 250; img.data[k + 3] = Math.round(v * 0.7);
    }
    oc.putImageData(img, 0, 0); predImg = off; predGrid = d.grid;
  } catch (e) {}
}

// ======================= helpers =======================
// canvas backing store in device pixels; returns [width, height]
function sizeCanvas(cv) {
  const r = cv.getBoundingClientRect(), d = DPR();
  const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return [w, h];
}
const fmt = (v, n = 2) => (v === undefined || v === null || isNaN(v)) ? "—" : Number(v).toFixed(n);
const deg = r => { let d = Math.round(r * 180 / Math.PI) % 360; return d < 0 ? d + 360 : d; };

// chassis outline (base_link meters) from robot.yaml
function chassisPolygon() {
  const c = robot && robot.chassis; if (!c) return null;
  const F = c.front, R = -c.rear, H = c.half_width, fw = c.front_wells, rw = c.rear_wells;
  return [[F, -H], [F, H], [fw.x1, H], [fw.x1, H - fw.depth], [fw.x0, H - fw.depth], [fw.x0, H],
          [rw.x1, H], [rw.x1, H - rw.depth], [rw.x0, H - rw.depth], [rw.x0, H], [R, H],
          [R, -H], [rw.x0, -H], [rw.x0, -H + rw.depth], [rw.x1, -H + rw.depth], [rw.x1, -H],
          [fw.x0, -H], [fw.x0, -H + fw.depth], [fw.x1, -H + fw.depth], [fw.x1, -H]];
}
// draws the robot (icons.js); tf(x, y) maps base_link meters to canvas pixels, s = pixels per meter
function drawRobot(ctx, tf, s) {
  NLOSIcons.robot(ctx, tf, s, robot, { listening: !!(st && st.audio && st.audio.active) });
}
// robot trail (map frame), kept in the page
const trail = [];
function addTrail(p) {
  const last = trail[trail.length - 1];
  if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.05) { trail.push([p[0], p[1]]); if (trail.length > 4000) trail.shift(); }
}

// ======================= map view =======================
const mcv = $("map"), mctx = mcv.getContext("2d");
// map meters <-> canvas pixels: view.x / view.y at the center, view.scale pixels per meter, y up
function w2s(x, y, W, H) { return [W / 2 + (x - view.x) * view.scale, H / 2 - (y - view.y) * view.scale]; }
function s2w(px, py, W, H) { return [view.x + (px - W / 2) / view.scale, view.y - (py - H / 2) / view.scale]; }
function fitMap() {
  if (!grid) return;
  const [W, H] = sizeCanvas(mcv), mw = grid.w * grid.res, mh = grid.h * grid.res;
  view.x = grid.ox + mw / 2; view.y = grid.oy + mh / 2;
  view.scale = Math.max(8, Math.min(W / mw, H / mh) * 0.92);
}
function drawMap() {
  const [W, H] = sizeCanvas(mcv), d = DPR();
  mctx.fillStyle = "#0c0c0d"; mctx.fillRect(0, 0, W, H);
  const pose = st && st.pose, inMap = st && st.frame === "map";
  if (view.follow && pose) { view.x = pose[0]; view.y = pose[1]; }
  if (view.layers.map && gridImg && inMap) {
    const [sx, sy] = w2s(grid.ox, grid.oy + grid.h * grid.res, W, H);
    mctx.imageSmoothingEnabled = view.scale * grid.res < 3;
    mctx.drawImage(gridImg, sx, sy, grid.w * grid.res * view.scale, grid.h * grid.res * view.scale);
  }
  if (view.layers.pred && predImg && inMap) {         // generated (not observed) free space: hatch, density = probability
    const n = predGrid.n, c = predGrid.cell, [ox, oy] = predGrid.origin;
    const [sx, sy] = w2s(ox, oy + n * c, W, H);
    if (!hatchCv || hatchCv.width !== W || hatchCv.height !== H) { hatchCv = document.createElement("canvas"); hatchCv.width = W; hatchCv.height = H; }
    const hc = hatchCv.getContext("2d");
    hc.globalCompositeOperation = "source-over"; hc.clearRect(0, 0, W, H);
    hc.imageSmoothingEnabled = true; hc.imageSmoothingQuality = "high";
    hc.drawImage(predImg, sx, sy, n * c * view.scale, n * c * view.scale);
    hc.globalCompositeOperation = "source-in"; hc.fillStyle = NLOSIcons.hatchPattern(hc); hc.fillRect(0, 0, W, H);
    hc.globalCompositeOperation = "source-over";
    mctx.drawImage(hatchCv, 0, 0);
  }
  if (view.layers.grid) {                              // 1 m grid
    const [x0, y1] = s2w(0, 0, W, H), [x1, y0] = s2w(W, H, W, H);
    const step = view.scale < 18 ? 5 : 1;
    mctx.strokeStyle = "rgba(255,255,255,.045)"; mctx.lineWidth = 1;
    mctx.beginPath();
    for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) { const [a] = w2s(x, 0, W, H); mctx.moveTo(a, 0); mctx.lineTo(a, H); }
    for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) { const [, b] = w2s(0, y, W, H); mctx.moveTo(0, b); mctx.lineTo(W, b); }
    mctx.stroke();
  }
  const se = st && st.search, nav = st && st.nav;
  // traveled trail
  if (pose) addTrail(pose);
  if (trail.length > 1) {
    mctx.save(); mctx.strokeStyle = "rgba(160,160,170,.75)"; mctx.lineWidth = 1.5 * d; mctx.lineJoin = "round";
    mctx.beginPath(); trail.forEach(([x, y], i) => { const [a, b] = w2s(x, y, W, H); i ? mctx.lineTo(a, b) : mctx.moveTo(a, b); }); mctx.stroke();
    mctx.restore();
  }
  // Nav2 planned path (map frame), drawn under the symbols
  if (nav && inMap && nav.plan && nav.plan.length >= 4) {
    const pts = []; for (let i = 0; i < nav.plan.length; i += 2) pts.push(w2s(nav.plan[i], nav.plan[i + 1], W, H));
    NLOSIcons.route(mctx, pts);
  }
  if (pose) {
    const c = Math.cos(pose[2]), s = Math.sin(pose[2]);
    const tf = (x, y) => w2s(pose[0] + c * x - s * y, pose[1] + s * x + c * y, W, H);
    if (view.layers.scan && st.scan) {
      mctx.fillStyle = "#6aa6ff"; const r = Math.max(1.8 * d, view.scale * 0.02);
      for (let i = 0; i < st.scan.length; i += 2) { const [a, b] = tf(st.scan[i], st.scan[i + 1]); mctx.fillRect(a - r / 2, b - r / 2, r, r); }
    }
    if (view.layers.sound && st.audio && st.audio.doa) {     // heard direction with the bearing error (26.5 deg)
      const t = st.audio.doa[0], [a, b] = tf(0, 0), [e, f] = tf(Math.cos(t), Math.sin(t));
      const mapDeg = (Math.round((pose[2] + t) * 180 / Math.PI) % 360 + 360) % 360;
      NLOSIcons.bearing(mctx, a, b, Math.atan2(f - b, e - a), 26.5 * Math.PI / 180, Math.min(260 * d, Math.max(90 * d, 4.0 * view.scale)),
                        `Sound ${String(mapDeg).padStart(3, "0")}° ±27°`);
    }
  }
  // search: possible survivors (one per map hypothesis), chosen frontier, next stop
  if (se && inMap && view.layers.pred) {
    const goals = se.goals_xy || [], ws = (se.info && se.info.weights) || [];
    const best = ws.length ? ws.indexOf(Math.max(...ws)) : -1;
    goals.map((g, i) => [g, ws[i] || 0, i]).filter(([g]) => g).sort((p, q) => p[1] - q[1]).forEach(([g, w, i]) => {
      const [a, b] = w2s(g[0], g[1], W, H);
      NLOSIcons.victim(mctx, a, b, w, { best: i === best, label: w >= 0.1 ? "V " + Math.round(w * 100) + "%" : null });
    });
    if (se.waypoint) { const [a, b] = w2s(se.waypoint[0], se.waypoint[1], W, H); NLOSIcons.waypoint(mctx, a, b, "Next stop"); }
    if (se.target) { const [a, b] = w2s(se.target[0], se.target[1], W, H); NLOSIcons.objective(mctx, a, b, "Target frontier"); }
  }
  if (se && inMap) {                                         // places the robot failed to reach: avoided afterwards
    (se.failed_xy || []).forEach(([fx, fy], i) => { const [a, b] = w2s(fx, fy, W, H); NLOSIcons.blocked(mctx, a, b, i ? null : "Blocked"); });
  }
  if (nav && nav.goal && inMap && !(se && se.running) && JSON.stringify(nav.goal.xy) !== goalHidden) {     // goal set by a map click (not the one of an erased map)
    const [a, b] = w2s(nav.goal.xy[0], nav.goal.xy[1], W, H); NLOSIcons.objective(mctx, a, b, "Destination · " + nav.goal.status);
  }
  if (pose) {
    const c = Math.cos(pose[2]), s = Math.sin(pose[2]);
    drawRobot(mctx, (x, y) => w2s(pose[0] + c * x - s * y, pose[1] + s * x + c * y, W, H), view.scale);
  }
  // scale bar
  const m = view.scale < 18 ? 5 : 1, bw = m * view.scale;
  mctx.fillStyle = "#f3f3f4"; mctx.fillRect(18 * d, H - 18 * d, bw, 2 * d);          // bar with end ticks, no box
  mctx.fillRect(18 * d, H - 22 * d, 1.5 * d, 6 * d); mctx.fillRect(18 * d + bw - 1.5 * d, H - 22 * d, 1.5 * d, 6 * d);
  mctx.font = `500 ${12 * d}px Pretendard, system-ui`; mctx.textAlign = "left"; mctx.textBaseline = "alphabetic";
  mctx.fillText(m + " m", 18 * d, H - 27 * d);
  // hint
  $("maphint").textContent = !st ? "Connecting to the robot…" : !pose ? "No robot pose: start Drive in the System card" :
    (!inMap ? "No SLAM map: shown in odometry (odom) coordinates" : "");
}

// map gestures: drag = pan, wheel / pinch = zoom
const wrap = $("mapwrap"), pts = new Map(); let pinch0 = null;
const is3d = () => window.NLOS.mode !== "2d";     // 3D or pipeline view: no map gestures
let goalMode = false, downAt = null;
wrap.addEventListener("pointerdown", e => {
  if (is3d()) return; pts.set(e.pointerId, [e.clientX, e.clientY]); wrap.setPointerCapture(e.pointerId);
  downAt = pts.size === 1 ? [e.clientX, e.clientY] : null;
});
// a click (no drag) in goal mode sends a NavigateToPose goal facing away from the robot
wrap.addEventListener("pointerup", async e => {
  if (is3d() || !goalMode || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 6) return;
  const r = mcv.getBoundingClientRect(), d = DPR();
  const [x, y] = s2w((e.clientX - r.left) * d, (e.clientY - r.top) * d, mcv.width, mcv.height);
  const p = st && st.pose, yaw = p ? Math.atan2(y - p[1], x - p[0]) : 0;
  try { const res = await (await post("/api/goal", { x, y, yaw })).json(); toast(res.ok ? `Goal (${x.toFixed(2)}, ${y.toFixed(2)}) sent` : "Goal failed: " + res.text); }
  catch (err) { toast("Goal failed: disconnected"); }
  setGoalMode(false);
});
function setGoalMode(on) { goalMode = on; $("goalMode").classList.toggle("on", on); mcv.style.cursor = on ? "crosshair" : ""; }
wrap.addEventListener("pointermove", e => {
  if (is3d()) return;
  const r = mcv.getBoundingClientRect(), d = DPR();
  hoverXY = s2w((e.clientX - r.left) * d, (e.clientY - r.top) * d, mcv.width, mcv.height);
  if (!pts.has(e.pointerId)) return;
  const prev = pts.get(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]);
  if (pts.size === 1) { setFollow(false); view.x -= (e.clientX - prev[0]) * d / view.scale; view.y += (e.clientY - prev[1]) * d / view.scale; }
  else if (pts.size === 2) {
    const [p, q] = [...pts.values()], dist = Math.hypot(p[0] - q[0], p[1] - q[1]);
    if (pinch0) zoom(dist / pinch0); pinch0 = dist;
  }
});
const endPt = e => { pts.delete(e.pointerId); if (pts.size < 2) pinch0 = null; };
wrap.addEventListener("pointerup", endPt); wrap.addEventListener("pointercancel", endPt);
wrap.addEventListener("pointerleave", () => { hoverXY = null; });
wrap.addEventListener("wheel", e => { if (is3d()) return; e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15); }, { passive: false });
// 2D map / 3D robot tabs
for (const b of document.querySelectorAll("#viewTabs button")) b.onclick = () => {
  const m = b.dataset.view; window.NLOS.mode = m;
  document.querySelectorAll("#viewTabs button").forEach(o => o.classList.toggle("on", o === b));
  $("view3d").hidden = m !== "3d"; $("tools3d").hidden = m !== "3d"; $("tools2d").hidden = m !== "2d"; $("pipe").hidden = m !== "pipe";
  $("map").style.visibility = m === "2d" ? "visible" : "hidden"; $("maphint").hidden = m !== "2d";
  window.dispatchEvent(new CustomEvent("nlos-mode", { detail: m }));
};
let hoverXY = null;
function zoom(f) { view.scale = Math.min(600, Math.max(4, view.scale * f)); }
function setFollow(on) { view.follow = on; $("follow").classList.toggle("on", on); }
$("follow").onclick = () => setFollow(!view.follow);
$("goalMode").onclick = () => {
  if (!(st && st.nav && st.nav.ready)) { toast("Nav2 off: start it in the System card"); return; }
  if (!(st && st.frame === "map")) { toast("Setting a goal needs a SLAM map"); return; }
  setGoalMode(!goalMode); if (goalMode) toast("Click a goal point on the map");
};
$("goalCancel").onclick = async () => {
  try { const r = await (await post("/api/goal_cancel")).json(); toast(r.text); } catch (e) { toast("Cancel failed: disconnected"); }
};
$("fit").onclick = () => { setFollow(false); fitMap(); };
$("zoomIn").onclick = () => zoom(1.3); $("zoomOut").onclick = () => zoom(1 / 1.3);
for (const b of document.querySelectorAll("#layers button")) b.onclick = () => {
  const k = b.dataset.layer; view.layers[k] = !view.layers[k]; b.classList.toggle("on", view.layers[k]);
};

// ======================= polar views =======================
// robot frame -> polar canvas: front = up, left = left
function polarFrame(cv) {
  const [W, H] = sizeCanvas(cv), cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 16 * DPR();
  return { W, H, cx, cy, R };
}
function drawLidarPolar() {
  const cv = $("lidarPolar"), ctx = cv.getContext("2d"), { W, H, cx, cy, R } = polarFrame(cv), d = DPR();
  ctx.clearRect(0, 0, W, H);
  const s = R / lidarRange, tf = (x, y) => [cx - y * s, cy - x * s];
  ctx.strokeStyle = "#2e2e33"; ctx.fillStyle = "#8e8e97"; ctx.lineWidth = 1; ctx.font = `${10 * d}px Pretendard, system-ui`;
  const rings = lidarRange <= 2 ? [0.5, 1, 1.5, 2] : lidarRange <= 5 ? [1, 2, 3, 4, 5] : [2, 4, 6, 8, 10];
  for (const r of rings) { ctx.beginPath(); ctx.arc(cx, cy, r * s, 0, 2 * Math.PI); ctx.stroke(); ctx.fillText(r + " m", cx + 3 * d, cy - r * s - 3 * d); }
  ctx.beginPath(); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.stroke();
  if (st && st.scan) {
    ctx.fillStyle = "#6aa6ff"; const r = 2.2 * d;
    for (let i = 0; i < st.scan.length; i += 2) {
      const x = st.scan[i], y = st.scan[i + 1]; if (Math.hypot(x, y) > lidarRange) continue;
      const [a, b] = tf(x, y); ctx.fillRect(a - r / 2, b - r / 2, r, r);
    }
    const n = st.scan_info && st.scan_info.nearest;
    if (n && n[0] <= lidarRange) {
      const t = n[1] * Math.PI / 180, [a, b] = tf(n[0] * Math.cos(t), n[0] * Math.sin(t));
      ctx.strokeStyle = "#e6e9ed"; ctx.lineWidth = 1.5 * d; ctx.beginPath(); ctx.arc(a, b, 5 * d, 0, 2 * Math.PI); ctx.stroke();
    }
  }
  drawRobot(ctx, tf, s);
}
function drawDoaPolar() {
  const cv = $("doaPolar"), ctx = cv.getContext("2d"), { W, H, cx, cy, R } = polarFrame(cv), d = DPR();
  ctx.clearRect(0, 0, W, H);
  const P = (t, r) => [cx - Math.sin(t) * r, cy - Math.cos(t) * r];
  ctx.strokeStyle = "#2e2e33"; ctx.lineWidth = 1;
  for (const f of [0.33, 0.66, 1]) { ctx.beginPath(); ctx.arc(cx, cy, R * f, 0, 2 * Math.PI); ctx.stroke(); }
  for (let k = 0; k < 8; k++) { const [a, b] = P(k * Math.PI / 4, R); ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(a, b); ctx.stroke(); }
  ctx.fillStyle = "#b9b9c0"; ctx.font = `${11 * d}px Pretendard, system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  [["F", 0], ["L", Math.PI / 2], ["B", Math.PI], ["R", -Math.PI / 2]].forEach(([s, t]) => { const [a, b] = P(t, R + 9 * d); ctx.fillText(s, a, b); });
  const au = st && st.audio, spec = au && au.spectrum;
  if (spec && spec.length) {
    const n = spec.length, r0 = R * 0.12;
    ctx.beginPath();
    for (let i = 0; i <= n; i++) { const t = (i % n) * 2 * Math.PI / n, [a, b] = P(t, r0 + (R - r0) * spec[i % n]); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }
    ctx.closePath(); ctx.fillStyle = au.active ? "rgba(232,163,61,.14)" : "rgba(139,151,166,.10)"; ctx.fill();
    ctx.strokeStyle = au.active ? "#e8a33d" : "rgba(139,151,166,.6)"; ctx.lineWidth = 1.2 * d; ctx.stroke();
  }
  if (au && au.doa) {
    const [a, b] = P(au.doa[0], R * 0.95);
    ctx.strokeStyle = "#f0a93b"; ctx.lineWidth = 2 * d; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(a, b); ctx.stroke();
    ctx.fillStyle = "#f3f3f4"; ctx.font = `600 ${13 * d}px Pretendard, system-ui`; ctx.fillText(deg(au.doa[0]) + "°", cx, cy + R * 0.5);
  }
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
}

// ======================= panels =======================
const SENSORS = [
  { key: "joints", name: "Drive · Arduino Nano", topic: "/joint_states", min: 20 },
  { key: "odom", name: "Odometry (wheels + IMU fusion)", topic: "/odom", min: 20 },
  { key: "scan", name: "2D LiDAR", topic: "/scan", min: 8 },
  { key: "map", name: "SLAM map", topic: "/map", min: 0, slow: 10 },
  { key: "doa", name: "Mic array", topic: "/acoustic/spectrum", min: 2 },
  { key: "camera", name: "Camera OV5647", topic: "/camera/image_raw", min: 5 },
  { key: "imu", name: "IMU BNO085", topic: "/imu/data", min: 20 },
  { key: "nav", name: "Nav2 path planning and following", topic: "/navigate_to_pose", nav: true },
];
// dot of a sensor row from its rate: ok / warn / bad / off ("slow" topics such as /map: by age only)
function sensorLevel(s, r) {
  if (s.fixed || !r || r.age === null) return "off";
  if (s.slow) return r.age < s.slow ? "ok" : r.age < 30 ? "warn" : "bad";
  if (r.age > 3) return "bad";
  return r.hz >= s.min * 0.6 ? "ok" : "warn";
}
function buildStatus() {
  $("status").innerHTML = SENSORS.map(s =>
    `<tr id="row-${s.key}"><td class="d"><span class="dot off"></span></td><td class="name">${s.name}<span class="t">${s.topic}</span></td><td class="val dim">—</td></tr>`).join("");
}
function updateStatus() {
  let ok = 0, live = 0;
  for (const s of SENSORS) {
    const row = $("row-" + s.key); if (!row) continue;
    const r = st.rates && st.rates[s.key];
    const nav = st.nav || {};
    const lv = s.nav ? (nav.ready ? "ok" : "off") : sensorLevel(s, r);
    row.querySelector(".dot").className = "dot " + lv;
    let txt = "—";
    if (s.fixed) txt = "—";
    else if (s.nav) txt = !nav.ready ? "Off" : nav.goal ? `${nav.goal.status}` + (nav.goal.remaining != null ? ` · ${fmt(nav.goal.remaining, 1)} m left` : "") : "Idle";
    else if (!r || r.age === null) txt = "No signal";
    else if (s.key === "map") txt = `${fmt(r.age, 0)} s ago · ${st.map_info ? st.map_info[0] + "×" + st.map_info[1] : ""}`;
    else if (r.age > 3) txt = `Lost · ${fmt(r.age, 0)} s ago`;
    else {
      txt = `${fmt(r.hz, 1)} Hz`;
      if (s.key === "scan" && st.scan_info) txt += ` · ${st.scan_info.n} pts`;
      if (s.key === "camera" && st.camera) txt += ` · ${st.camera.w}×${st.camera.h}`;
    }
    const v = row.querySelector(".val"); v.textContent = txt; v.classList.toggle("dim", lv === "off");
    if (!s.fixed && !s.nav) { live++; if (lv === "ok") ok++; }
  }
  $("statusSummary").textContent = `${ok} / ${live} OK`;
}
function chip(k, v, cls = "", opt = false) { return `<div class="chip ${cls} ${opt ? "opt" : ""}"><span class="k">${k}</span><span class="v">${v}</span></div>`; }
function updateHeader() {
  const s = st.sys || {}, t = s.temp || {}, tmax = Math.max(...Object.values(t).concat([0]));
  const net = s.net || {}, ip = (net.ip || []).find(x => x[0].startsWith("wl")) || (net.ip || [])[0];
  $("chips").innerHTML =
    chip("CPU", s.cpu !== undefined ? fmt(s.cpu, 0) + "%" : "—", s.cpu > 85 ? "warn" : "") +
    chip("GPU", s.gpu !== undefined ? fmt(s.gpu, 0) + "%" : "—", "", true) +
    chip("Temp", tmax ? fmt(tmax, 0) + "°C" : "—", tmax > 85 ? "bad" : tmax > 70 ? "warn" : "") +
    chip("Memory", s.mem_total ? `${fmt(s.mem_used, 1)} / ${fmt(s.mem_total, 1)} GB` : "—", "", true) +
    chip("Power", s.power_w !== undefined ? fmt(s.power_w, 1) + " W" : "—", "", true) +
    chip("Network", (net.ssid || "Wired") + (ip ? " · " + ip[1] : ""), "", true);
  const a = NLOSState.authority(st, performance.now() - lastMsg < 1500);        // who commands the wheels
  $("ctrl").innerHTML = `<span class="k">Control</span><span class="v ${a.key}">${a.text}</span>`;
}
function updateDrive() {
  const o = st.odom || {}, w = st.wheels || {}, c = st.cmd || [0, 0];
  $("driveKv").innerHTML =
    `<span class="k">Command</span><span class="v">${fmt(c[0])} m/s · ${fmt(c[1])} rad/s</span>` +
    `<span class="k">Measured</span><span class="v">${fmt(o.v)} m/s · ${fmt(o.w)} rad/s</span>` +
    `<span class="k">Wheels L/R</span><span class="v">${fmt(w.left)} / ${fmt(w.right)} m/s</span>` +
    `<span class="k">Pose</span><span class="v">${st.pose ? fmt(st.pose[0]) + ", " + fmt(st.pose[1]) + " m · " + deg(st.pose[2]) + "°" : "—"}</span>` +
    `<span class="k">Autonomous drive</span><span class="v">${st.nav && st.nav.active ? "Nav2 commanding" : "—"}</span>`;
  const g = st.nav && st.nav.goal, moving = g && (g.status === "Moving" || g.status === "Sent");
  $("goalCancel").hidden = !moving;
}
const MICS = [["Front L", 0], ["Front R", 1], ["Rear R", 2], ["Rear L", 3]];   // order of /audio/mic_db
function buildMeters() {
  $("meters").innerHTML = MICS.map(([n, i]) => `<div class="meter"><span>${n}</span><div class="bar"><div class="fill" id="mic${i}"></div></div><span class="db" id="micv${i}">—</span></div>`).join("") +
    `<div class="meter"><span class="muted">Bearing</span><span class="mono" id="doaText">—</span><span></span></div>`;
}
function updateAudio() {
  const au = st.audio || {}, m = au.mic_db;
  if (m) MICS.forEach(([, i]) => {
    const v = m[i], f = Math.max(0, Math.min(1, (v + 5) / 60));          // bar from -5 to 55 dB
    $("mic" + i).style.width = (f * 100).toFixed(0) + "%"; $("micv" + i).textContent = fmt(v, 0) + " dB";
  });
  const b = $("doaBadge"); b.textContent = au.active ? "Sound detected" : "Idle"; b.classList.toggle("on", !!au.active);
  $("doaText").textContent = au.doa ? `${deg(au.doa[0])}° (robot frame)` : "—";
}
let camOk = false;
function updateCamera() {
  const r = st.rates && st.rates.camera, live = r && r.age !== null && r.age < 2;
  $("camPh").style.display = live ? "none" : "flex";
  $("camInfo").textContent = live && st.camera ? `${st.camera.w}×${st.camera.h} · ${fmt(r.hz, 0)} Hz` : "";
  if (live && !camOk) { $("cam").src = "/api/camera.mjpg?" + Date.now(); camOk = true; }
  if (!live && camOk) { $("cam").removeAttribute("src"); camOk = false; }
}
function updateFoot() {
  const p = st.pose, mi = st.map_info;
  let t = p ? `x ${fmt(p[0])} m · y ${fmt(p[1])} m · θ ${deg(p[2])}°` : "No pose";
  t += ` · frame ${st.frame || "—"}`;
  if (mi) t += ` · map ${mi[0]}×${mi[1]} (${mi[2]} m)`;
  if (hoverXY) t += ` · cursor ${fmt(hoverXY[0])}, ${fmt(hoverXY[1])}`;
  $("mapFoot").textContent = t;
  const si = st.scan_info;
  $("lidarFoot").textContent = si ? `${si.n} pts · nearest ${si.nearest ? fmt(si.nearest[0]) + " m, " + Math.round(si.nearest[1]) + "°" : "—"} · max ${si.max_range} m` : "No LiDAR signal";
  $("save").disabled = !st.save;
  $("resetMap").disabled = !st.reset;
}
// system card: robot processes started from the console (robot / nav2 / search / record)
function updateProcs() {
  const ps = st.procs || {}, el = $("procs");
  const keys = Object.keys(ps);
  if (el.dataset.k !== keys.join()) {
    el.dataset.k = keys.join();
    el.innerHTML = keys.map(k => `<tr id="pr-${k}"><td class="d"><span class="dot off"></span></td><td class="name">${ps[k].label}<span class="t"></span></td>` +
      `<td class="act"><button data-proc="${k}">Start</button></td></tr>`).join("");
    for (const b of el.querySelectorAll("button")) b.onclick = async () => {
      const k = b.dataset.proc, run = ps[k] && (st.procs[k] || {}).running;
      b.disabled = true;
      try { const r = await (await post("/api/proc", { name: k, action: run ? "stop" : "start" })).json(); toast(r.text); }
      catch (e) { toast("Failed: disconnected"); }
      setTimeout(() => { b.disabled = false; }, 1500);
    };
  }
  for (const k of keys) {
    const p = ps[k], row = $("pr-" + k); if (!row) continue;
    row.querySelector(".dot").className = "dot " + (p.running ? "ok" : p.rc ? "bad" : "off");
    const mins = p.since ? Math.floor((Date.now() / 1000 - p.since) / 60) : 0;
    row.querySelector(".t").textContent = p.running ? `Running · ${mins} min` + (k === "record" && p.info ? " · " + p.info.split("/").pop() : "")
      : p.rc ? `Exited (code ${p.rc}) · see ~/Documents/nlos_ws/data/logs` : "Off";
    const b = row.querySelector("button"); b.textContent = p.running ? "Stop" : "Start"; b.classList.toggle("stopbtn", p.running);
  }
}
// record button of the map toolbar: the same rosbag process as the row of the system card
function updateRec() {
  const r = (st.procs || {}).record || {}, b = $("rec"), s = r.running && r.since ? Math.max(0, Math.floor(Date.now() / 1000 - r.since)) : 0;
  b.classList.toggle("recording", !!r.running);
  b.textContent = r.running ? `● Recording ${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}` : "Record";
}
$("rec").onclick = async () => {
  const run = ((st.procs || {}).record || {}).running, b = $("rec");
  b.disabled = true;
  try { const r = await (await post("/api/proc", { name: "record", action: run ? "stop" : "start" })).json(); toast(r.text); }
  catch (e) { toast("Recording failed: disconnected"); }
  setTimeout(() => { b.disabled = false; }, 1500);
};
const PHASE = { idle: "Idle", listen: "Listening", plan: "Planning", move: "Moving", done: "Ended" };
function updateSearch() {
  const s = st.search || {}, ready = !!s.ready, b = $("searchBadge");
  b.textContent = !ready ? "Off" : (PHASE[s.phase] || "Idle"); b.classList.toggle("run", !!s.running);
  $("searchStart").disabled = !ready || !!s.running; $("searchStop").disabled = !ready || !s.running;
  $("searchMethod").disabled = !!s.running;
  if (s.running && s.method && $("searchMethod").value !== s.method) $("searchMethod").value = s.method;
  const info = s.info || {};
  $("searchKv").innerHTML =
    `<span class="k">Decisions</span><span class="v">${s.step || 0}${s.n_replans ? " · " + s.n_replans + " replans while moving" : ""}${(s.failed_xy || []).length ? " · " + s.failed_xy.length + " blocked" : ""} · plan ${s.plan_s != null ? fmt(s.plan_s, 1) + " s" : "—"}</span>` +
    `<span class="k">Heard direction</span><span class="v">${s.heard != null ? Math.round(s.heard) + "° (map frame)" : "—"} · ${s.n_onsets || 0} onsets · ${s.n_obs || 0} obs</span>` +
    `<span class="k">Target</span><span class="v">${s.target ? fmt(s.target[0]) + ", " + fmt(s.target[1]) + " m" : "—"}${info.n_frontier ? " · frontiers " + info.n_frontier : ""}</span>` +
    `<span class="k">Status</span><span class="v">${s.error ? "Error: " + s.error : s.note || s.nav || (ready ? "—" : "Start the search node in the System card")}</span>`;
  const ws = info.weights || [], best = ws.length ? ws.indexOf(Math.max(...ws)) : -1;
  $("weights").innerHTML = ws.map((w, i) => `<div class="w${i === best ? " best" : ""}" style="height:${Math.max(4, w * 100)}%"><span>${(w * 100).toFixed(0)}</span></div>`).join("");
}
async function searchCall(path, body) {
  try { const r = await (await post(path, body)).json(); toast(r.text); } catch (e) { toast("Failed: disconnected"); }
}
$("searchStart").onclick = () => searchCall("/api/search_start", { method: $("searchMethod").value });
$("searchStop").onclick = () => searchCall("/api/search_stop");

// alarm bar: a signal that was alive once raises an alarm when it stops (map after 30 s, others after 3 s)
const seen = {};
function updateAlarms() {
  const al = [], r = st.rates || {};
  const names = { scan: "LiDAR", odom: "Odometry", joints: "Drive (Nano)", doa: "Mic array", camera: "Camera", map: "SLAM map" };
  for (const [k, n] of Object.entries(names)) {
    const x = r[k];
    if (x && x.age !== null && x.age < 2) seen[k] = true;
    if (seen[k] && x && x.age !== null && x.age > (k === "map" ? 30 : 3)) al.push(`${n} signal lost (${Math.round(x.age)} s)`);
  }
  const g = st.nav && st.nav.goal; if (g && (g.status === "Failed" || g.status === "Rejected")) al.push("Nav2 goal: " + g.status);
  const se = st.search || {}; if (se.error) al.push("Search error: " + se.error);
  const t = (st.sys && st.sys.temp) || {}, tmax = Math.max(0, ...Object.values(t)); if (tmax > 85) al.push(`Jetson temp ${Math.round(tmax)}°C`);
  if (performance.now() - lastMsg > 3000) al.push("Robot connection lost");
  const el = $("alarm"); el.hidden = !al.length; el.textContent = al.length ? "Alarm  ·  " + al.join("  ·  ") : "";
}
function updateConn() {
  const alive = performance.now() - lastMsg < 1500;
  $("conn").innerHTML = `<span class="dot ${alive ? "ok" : "bad"}"></span><span>${alive ? "Connected" : "Disconnected"}</span>`;
}

// ======================= drive =======================
const pad = $("pad"), knob = $("knob");
let joy = null, sendTimer = null, keys = new Set();
const post = (url, body) => fetch(url, { method: "POST", body: JSON.stringify(body || {}) });
function send(c) { post("/api/cmd", c).catch(() => {}); }
// the held command is sent again every 100 ms: the server stops the robot after cmd_timeout without one
function startSending() { if (!sendTimer) sendTimer = setInterval(() => { if (joy) send(joy); }, 100); }
function stopDrive() {
  joy = null; clearInterval(sendTimer); sendTimer = null; keys.clear();
  knob.style.left = ""; knob.style.top = ""; send({ v: 0, w: 0 });
}
// joystick position -> {v m/s, w rad/s}: up = forward, left = turn left, scaled by the limits and the speed button
function joyFrom(e) {
  const r = pad.getBoundingClientRect(), R = r.width / 2, k = knob.offsetWidth / 2;
  let dx = (e.clientX - r.left - R) / R, dy = (e.clientY - r.top - R) / R;
  const n = Math.hypot(dx, dy); if (n > 1) { dx /= n; dy /= n; }
  knob.style.left = (R + dx * (R - k) - k) + "px"; knob.style.top = (R + dy * (R - k) - k) + "px";
  const lim = (st && st.limits) || [0.25, 1.5];
  return { v: -dy * lim[0] * speed, w: -dx * lim[1] * speed };
}
pad.addEventListener("pointerdown", e => { pad.setPointerCapture(e.pointerId); joy = joyFrom(e); send(joy); startSending(); });
pad.addEventListener("pointermove", e => { if (joy && pad.hasPointerCapture(e.pointerId)) joy = joyFrom(e); });
pad.addEventListener("pointerup", stopDrive); pad.addEventListener("pointercancel", stopDrive);
$("stop").onclick = stopDrive;
// emergency stop (header button, Esc): the joystick is released here, the server holds zero velocity for 2 s,
// stops the search and cancels the Nav2 goal
async function estop() {
  stopDrive();
  try { const r = await (await post("/api/estop")).json(); toast("Emergency stop: " + r.text); }
  catch (e) { toast("Emergency stop request failed: disconnected"); }
}
$("estop").onclick = estop;
window.addEventListener("keydown", e => { if (e.key === "Escape") { e.preventDefault(); estop(); } });
document.addEventListener("visibilitychange", () => { if (document.hidden) stopDrive(); });
window.addEventListener("blur", stopDrive);
const KEYMAP = { w: "f", arrowup: "f", s: "b", arrowdown: "b", a: "l", arrowleft: "l", d: "r", arrowright: "r" };
// keys held -> {v, w}; turning at 70 % of the joystick's rate
function keyCmd() {
  const lim = (st && st.limits) || [0.25, 1.5];
  const v = (keys.has("f") ? 1 : 0) - (keys.has("b") ? 1 : 0), w = (keys.has("l") ? 1 : 0) - (keys.has("r") ? 1 : 0);
  return { v: v * lim[0] * speed, w: w * lim[1] * speed * 0.7 };
}
window.addEventListener("keydown", e => {
  const k = KEYMAP[e.key.toLowerCase()]; if (!k || e.target.tagName === "INPUT") return;
  e.preventDefault(); keys.add(k); joy = keyCmd(); send(joy); startSending();
});
window.addEventListener("keyup", e => {
  const k = KEYMAP[e.key.toLowerCase()]; if (!k) return;
  keys.delete(k); if (keys.size) joy = keyCmd(); else stopDrive();
});
for (const b of document.querySelectorAll("#speed button")) b.onclick = () => {
  speed = parseFloat(b.dataset.s); document.querySelectorAll("#speed button").forEach(o => o.classList.toggle("on", o === b));
};
for (const b of document.querySelectorAll("#lidarRange button")) b.onclick = () => {
  lidarRange = parseFloat(b.dataset.r); document.querySelectorAll("#lidarRange button").forEach(o => o.classList.toggle("on", o === b));
};

// ======================= messages, save / reset map =======================
function toast(t) { const el = $("toast"); el.textContent = t; el.classList.add("show"); clearTimeout(el._t); el._t = setTimeout(() => el.classList.remove("show"), 3500); }
$("save").onclick = async () => {
  toast("Saving map…");
  try { const r = await (await post("/api/save_map")).json(); toast((r.ok ? "Saved: " : "Save failed: ") + r.text); }
  catch (e) { toast("Save failed: disconnected"); }
};
$("resetMap").onclick = async () => {
  if (!confirm("Erase the map and start again at the current pose?")) return;
  try {
    const r = await (await post("/api/reset_map")).json(); toast((r.ok ? "Map reset: " : "Reset failed: ") + r.text);
    // the marks of the last search belong to the erased map: with no search running, "stop" clears them (search_node.srv_stop)
    if (r.ok && st && st.search && !st.search.running) { try { await post("/api/search_stop"); } catch (e) { /* no search node */ } }
    if (r.ok && st && st.nav && st.nav.goal) goalHidden = JSON.stringify(st.nav.goal.xy);   // the finished goal of the erased map
  }
  catch (e) { toast("Reset failed: disconnected"); }
};

// ======================= loop =======================
// canvases every animation frame, panels every 200 ms
let lastPanel = 0;
function frame(t) {
  if (!is3d()) drawMap();
  drawLidarPolar(); drawDoaPolar();
  if (st && t - lastPanel > 200) {
    lastPanel = t;
    updateStatus(); updateHeader(); updateDrive(); updateAudio(); updateCamera(); updateFoot(); updateSearch(); updateAlarms(); updateProcs(); updateRec();
    if (window.NLOS.mode === "pipe") NLOSPipeline.update(st);
  }
  updateConn();
  requestAnimationFrame(frame);
}
buildStatus(); buildMeters(); loadRobot();
if (typeof NLOSDemo !== "undefined" && NLOSDemo.enabled) {            // ?demo: synthetic robot state, for design checks without the robot
  NLOSDemo.start(s => { st = s; lastMsg = performance.now(); },
                 (g, img) => { grid = g; gridImg = img; mapSeq = 1; },
                 (pg, img) => { predGrid = pg; predImg = img; });
} else connect();
requestAnimationFrame(frame);
if (location.hash === "#3d" || location.hash === "#pipe") document.querySelector(`#viewTabs button[data-view="${location.hash.slice(1)}"]`).click();
