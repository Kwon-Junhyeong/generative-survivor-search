/* 3D robot tab of the operator console (ES module, three.js from web/vendor): URDF display meshes (from the Fusion
   assembly, /meshes/<name>.stl), TF frames, LiDAR points, heard direction, search overlays and the SLAM map on the
   ground. Scene frame = map (or odom) frame, Z up, meters. Built on the first switch to the tab and paused outside it.
   Data come from app.js through window.NLOS (state stream, robot info, map image).
   Same operations palette as the 2D map (icons.js): blue = own robot and sensing, amber = acoustic evidence
   and possible victims ("V"), white = plans and objectives; flat symbols, values written as text. */
import * as THREE from "three";
import { OrbitControls } from "/vendor/OrbitControls.js";
import { STLLoader } from "/vendor/STLLoader.js";

const N = window.NLOS;
const host = document.getElementById("view3d");
const legend = document.getElementById("legend3d");
let renderer = null, scene, camera, controls;
let robotGroup, modelGroup, framesGroup, scanPoints, bearingGroup, bearingTag = null, bearingText = "";
let searchGroup, searchKey = "", mapPlane = null, mapPlaneSeq = -1;
const wheels = {}, frameNodes = {};
let showAxes = true, showLabels = true, showSearch = true, lastPose = null, built = false, modelStatus = "Loading model";
const C = { bg: "#151517", scan: "#6aa6ff", amber: "#f0a93b", white: "#f3f3f4", gray: "#8e8e97",
            label: "#111113", labelLine: "#3a3a40" };
const BEAR_ERR = 26.5 * Math.PI / 180;              // bearing error of the search (BEAR_SIGMA, nlos_search/core.py)

// flat label panel as in the 2D map (icons.js tag): dark fill, 1 px outline in the symbol color, text
function label(text, color = C.labelLine, h = 0.018, fixed = false) {     // fixed: same size on screen at any distance
  const c = document.createElement("canvas"), x = c.getContext("2d"), fs = 44;
  const font = `500 ${fs}px Pretendard, "Noto Sans KR", system-ui, sans-serif`;
  x.font = font;
  const w = Math.ceil(x.measureText(text).width) + 32;
  c.width = w; c.height = fs + 22;
  x.font = font;
  x.fillStyle = C.label; x.fillRect(0, 0, w, c.height);
  x.strokeStyle = color; x.lineWidth = 3; x.strokeRect(1.5, 1.5, w - 3, c.height - 3);
  x.fillStyle = C.white; x.textBaseline = "middle"; x.fillText(text, 16, c.height / 2 + 2);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true, sizeAttenuation: !fixed }));
  s.scale.set(h * w / c.height, h, 1); s.renderOrder = 10;
  return s;
}

// frees the geometries, materials and own textures of a removed object
function disposeTree(o) {
  o.traverse(k => {
    if (k.geometry) k.geometry.dispose();
    if (k.material) { if (k.material.map && !k.material.map.userData.shared) k.material.map.dispose(); k.material.dispose(); }
  });
}

// possible victim: "V" disc (INSARAG victim marking) standing on a thin line above its ground position
const vTex = {};
function victimTexture(best) {
  if (vTex[best]) return vTex[best];
  const n = 128, c = document.createElement("canvas"); c.width = c.height = n;
  const x = c.getContext("2d");
  x.fillStyle = "#18181a"; x.beginPath(); x.arc(n / 2, n / 2, n * 0.34, 0, 2 * Math.PI); x.fill();
  x.strokeStyle = C.amber; x.lineWidth = best ? 9 : 5; x.stroke();
  if (best) { x.lineWidth = 3; x.beginPath(); x.arc(n / 2, n / 2, n * 0.46, 0, 2 * Math.PI); x.stroke(); }
  x.fillStyle = C.amber; x.font = `800 ${n * 0.36}px Pretendard, system-ui, sans-serif`;
  x.textAlign = "center"; x.textBaseline = "middle"; x.fillText("V", n / 2, n / 2 + 3);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.userData.shared = true;
  return (vTex[best] = t);
}

// line through [x, y] points (m) at height z
function flatLine(pts, color, z, dashed = false) {
  const g = new THREE.BufferGeometry().setFromPoints(pts.map(([a, b]) => new THREE.Vector3(a, b, z)));
  const m = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.12, gapSize: 0.08 }) : new THREE.LineBasicMaterial({ color });
  const l = new THREE.Line(g, m);
  if (dashed) l.computeLineDistances();
  return l;
}

// search overlays (map frame), rebuilt only when the goals, weights, target, next stop or Nav2 plan change
function buildSearch(st) {
  const se = st.search || {}, nav = st.nav || {};
  const key = JSON.stringify([se.goals_xy, se.info && se.info.weights, se.target, se.waypoint, nav.plan]);
  if (key === searchKey) return;
  searchKey = key;
  for (const o of [...searchGroup.children]) { searchGroup.remove(o); disposeTree(o); }
  const z = 0.004;
  // planned route (Nav2 /plan): dashed white on the ground
  const pl = nav.plan || [];
  if (pl.length >= 4) {
    const pts = [];
    for (let i = 0; i < pl.length; i += 2) pts.push([pl[i], pl[i + 1]]);
    searchGroup.add(flatLine(pts, C.white, z, true));
  }
  // possible victims, one per map hypothesis; probability as text
  const goals = se.goals_xy || [], ws = (se.info && se.info.weights) || [];
  const best = ws.length ? ws.indexOf(Math.max(...ws)) : -1;
  goals.forEach((g, i) => {
    const w = ws[i] || 0, H = 0.32;
    const grp = new THREE.Group(); grp.position.set(g[0], g[1], 0);
    grp.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, H)]),
      new THREE.LineBasicMaterial({ color: C.amber, transparent: true, opacity: 0.6 })));
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.07, 0.085, 32),
      new THREE.MeshBasicMaterial({ color: C.amber, transparent: true, opacity: 0.8 }));
    ring.position.z = z; grp.add(ring);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: victimTexture(i === best), depthTest: false, transparent: true,
      opacity: 0.5 + 0.5 * Math.min(1, w / 0.25), sizeAttenuation: false }));
    const sz = i === best ? 0.05 : 0.038;
    sp.scale.set(sz, sz, 1); sp.position.z = H; sp.renderOrder = 11; grp.add(sp);
    if (w >= 0.1) {
      const t = label("V " + Math.round(w * 100) + "%", C.amber, 0.028, true);
      t.center.set(-0.45, 0.5); t.position.z = H; grp.add(t);
    }
    searchGroup.add(grp);
  });
  // chosen frontier: white reticle on the ground (label above); next stop: white square (label below)
  if (se.target) {
    const grp = new THREE.Group(); grp.position.set(se.target[0], se.target[1], z);
    grp.add(new THREE.Mesh(new THREE.RingGeometry(0.12, 0.14, 40), new THREE.MeshBasicMaterial({ color: C.white })));
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) grp.add(flatLine([[dx * 0.09, dy * 0.09], [dx * 0.2, dy * 0.2]], C.white, 0));
    const t = label("Target frontier", C.white, 0.028, true); t.center.set(-0.1, -0.6); grp.add(t);
    searchGroup.add(grp);
  }
  if (se.waypoint) {
    const [a, b] = se.waypoint, k = 0.08;
    searchGroup.add(flatLine([[a - k, b - k], [a + k, b - k], [a + k, b + k], [a - k, b + k], [a - k, b - k]], C.white, z));
    const t = label("Next stop", C.white, 0.028, true); t.position.set(a, b, z); t.center.set(0.5, 1.6); searchGroup.add(t);
  }
}

// heard direction: wedge of +-BEAR_ERR on the ground around the bearing (robot frame), value at the tip
function buildBearing() {
  bearingGroup = new THREE.Group(); bearingGroup.visible = false;
  const L = 1.2, z = 0.006;
  const fill = new THREE.Mesh(new THREE.CircleGeometry(L, 24, -BEAR_ERR, 2 * BEAR_ERR),
    new THREE.MeshBasicMaterial({ color: C.amber, transparent: true, opacity: 0.12, depthWrite: false, side: THREE.DoubleSide }));
  fill.position.z = z; bearingGroup.add(fill);
  const arc = [];
  for (let k = 0; k <= 24; k++) { const a = -BEAR_ERR + 2 * BEAR_ERR * k / 24; arc.push([L * Math.cos(a), L * Math.sin(a)]); }
  const edge = flatLine([[0, 0], ...arc, [0, 0]], C.amber, z);
  edge.material.transparent = true; edge.material.opacity = 0.75;
  bearingGroup.add(edge);
  bearingGroup.add(flatLine([[0, 0], [L, 0]], C.amber, z + 0.001));
  bearingGroup.userData.L = L;
  robotGroup.add(bearingGroup);
}

// RGB axes of one TF frame with its name
function axes(len, name) {
  const g = new THREE.Group();
  const a = new THREE.AxesHelper(len);
  a.material.depthTest = false; a.material.transparent = true; a.material.linewidth = 2; a.renderOrder = 9;
  g.add(a);
  const l = label(name); l.position.set(0, 0, len * 0.55 + 0.012); l.userData.isLabel = true;
  g.add(l);
  return g;
}

// renderer, scene, lights, ground grid and the robot group; called on the first switch to the 3D tab
function build() {
  built = true;
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.prepend(renderer.domElement);
  scene = new THREE.Scene(); scene.background = new THREE.Color(C.bg);
  camera = new THREE.PerspectiveCamera(40, 1, 0.01, 300); camera.up.set(0, 0, 1);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.12; controls.screenSpacePanning = true;
  resetView();

  // flat, even light (no highlights): parts read by their color, as in the 2D line drawing
  const hemi = new THREE.HemisphereLight(0xffffff, 0x4a515b, 1.7); hemi.position.set(0, 0, 1); scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffffff, 0.7); sun.position.set(1.2, -1.0, 2.0); scene.add(sun);

  const grid = new THREE.GridHelper(6, 30, 0x303036, 0x232327); grid.rotation.x = Math.PI / 2; grid.position.z = -0.0005;
  scene.add(grid);

  robotGroup = new THREE.Group(); scene.add(robotGroup);
  modelGroup = new THREE.Group(); robotGroup.add(modelGroup);
  framesGroup = new THREE.Group(); robotGroup.add(framesGroup);
  const base = axes(0.09, "base_link"); framesGroup.add(base); frameNodes.base_link = base;

  scanPoints = new THREE.Points(new THREE.BufferGeometry(),
    new THREE.PointsMaterial({ color: C.scan, size: 0.02, sizeAttenuation: true }));
  robotGroup.add(scanPoints);
  buildBearing();
  searchGroup = new THREE.Group(); scene.add(searchGroup);

  loadModel();
  new ResizeObserver(resize).observe(host); resize();
  renderer.setAnimationLoop(tick);
}

// waits for /api/robot, then loads each listed mesh (mm, scaled to m) onto base_link or its wheel link
async function loadModel() {
  while (!N.robot) await new Promise(r => setTimeout(r, 200));
  const loader = new STLLoader(), r = N.robot.wheel_radius || 0.03325, half = (N.robot.wheel_separation || 0.179) / 2;
  for (const side of ["left", "right"]) {             // wheel links; moved by TF when available
    const g = new THREE.Group(); g.position.set(0, side === "left" ? half : -half, r);
    modelGroup.add(g); wheels[side + "_wheel"] = g;
  }
  const list = N.robot.meshes || [];
  let done = 0, failed = [];
  const report = () => { modelStatus = `Model ${done}/${list.length}` + (failed.length ? ` · failed: ${failed.join(", ")}` : ""); };
  for (const m of list) {
    loader.load("/meshes/" + m.name + ".stl", geo => {
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: m.color, roughness: 0.95, metalness: 0 }));
      mesh.scale.setScalar(0.001);
      (m.link === "base_link" ? modelGroup : wheels[m.link] || modelGroup).add(mesh);
      done++; report();
    }, undefined, err => { failed.push(m.name + " (" + (err && err.message || err) + ")"); report(); });
  }
  report();
}

// camera behind the robot and to its right, looking at it
function resetView() {
  const p = lastPose || [0, 0, 0], c = Math.cos(p[2]), s = Math.sin(p[2]);
  const off = new THREE.Vector3(-0.55, -0.45, 0.42);        // robot frame (x forward, y left): behind and right
  camera.position.set(p[0] + c * off.x - s * off.y, p[1] + s * off.x + c * off.y, off.z);
  controls.target.set(p[0] - 0.06 * c, p[1] - 0.06 * s, 0.11);
  controls.update();
}

function resize() {
  if (!renderer) return;
  const w = host.clientWidth, h = host.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}

function setPose(obj, a) { obj.position.set(a[0], a[1], a[2]); obj.quaternion.set(a[3], a[4], a[5], a[6]); }

// SLAM map image as a textured plane on the ground (map frame only); a new texture per map seq
function updateMap(st) {
  const g = N.grid, img = N.gridImg;
  if (!g || !img || st.frame !== "map") { if (mapPlane) mapPlane.visible = false; return; }
  if (N.mapSeq !== mapPlaneSeq) {
    if (mapPlane) { scene.remove(mapPlane); mapPlane.geometry.dispose(); mapPlane.material.map.dispose(); mapPlane.material.dispose(); }
    const tex = new THREE.CanvasTexture(img); tex.magFilter = THREE.NearestFilter; tex.colorSpace = THREE.SRGBColorSpace;
    const w = g.w * g.res, h = g.h * g.res;
    mapPlane = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.92 }));
    mapPlane.position.set(g.ox + w / 2, g.oy + h / 2, -0.001);
    scene.add(mapPlane); mapPlaneSeq = N.mapSeq;
  }
  mapPlane.visible = true;
}

// per animation frame: robot pose, TF frames, LiDAR, heard direction, search overlays, map, legend
function tick() {
  const st = N.st;
  if (st) {
    // robot pose in the map / odom frame; the camera moves with the robot
    const p = st.pose || [0, 0, 0];
    if (lastPose && (p[0] !== lastPose[0] || p[1] !== lastPose[1])) {
      const dx = p[0] - lastPose[0], dy = p[1] - lastPose[1];
      camera.position.x += dx; camera.position.y += dy; controls.target.x += dx; controls.target.y += dy;
    }
    const first = !lastPose;
    lastPose = p;
    if (first) resetView();                                  // first pose: look at the robot, wherever it is
    robotGroup.position.set(p[0], p[1], 0); robotGroup.rotation.set(0, 0, p[2]);
    // TF frames relative to base_link
    for (const [name, a] of Object.entries(st.frames || {})) {
      if (wheels[name]) setPose(wheels[name], a);
      let node = frameNodes[name];
      if (!node) { node = axes(name.endsWith("wheel") ? 0.04 : 0.06, name); framesGroup.add(node); frameNodes[name] = node; }
      setPose(node, a);
    }
    framesGroup.visible = showAxes;
    framesGroup.traverse(o => { if (o.userData.isLabel) o.visible = showLabels; });
    // LiDAR points (base_link x, y) at the laser height
    const z = (st.frames && st.frames.laser) ? st.frames.laser[2] : 0.1954;
    const s = st.scan || [], pos = new Float32Array(s.length / 2 * 3);
    for (let i = 0, j = 0; i < s.length; i += 2, j += 3) { pos[j] = s[i]; pos[j + 1] = s[i + 1]; pos[j + 2] = z; }
    scanPoints.geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    scanPoints.geometry.computeBoundingSphere();
    // heard direction from the microphone array: amber while sound is detected, gray otherwise
    const au = st.audio;
    if (au && au.doa) {
      const m = (st.frames && st.frames.mic_array) || [0, 0, 0.224], col = au.active ? C.amber : C.gray;
      bearingGroup.position.set(m[0], m[1], 0); bearingGroup.rotation.set(0, 0, au.doa[0]);
      const mapDeg = ((Math.round((p[2] + au.doa[0]) * 180 / Math.PI) % 360) + 360) % 360;
      const text = `Sound ${String(mapDeg).padStart(3, "0")}° ±27°`;
      if (text !== bearingText || !bearingTag || bearingTag.userData.col !== col) {
        for (const o of bearingGroup.children) if (o !== bearingTag) o.material.color.set(col);
        if (bearingTag) { bearingGroup.remove(bearingTag); disposeTree(bearingTag); }
        bearingTag = label(text, col, 0.028, true); bearingTag.userData.col = col; bearingText = text;
        bearingTag.position.set(bearingGroup.userData.L + 0.05, 0, 0.01); bearingTag.center.set(0, 0.5);
        bearingGroup.add(bearingTag);
      }
      bearingGroup.visible = true;
    } else bearingGroup.visible = false;
    // search overlays in the map frame
    if (st.frame === "map" && showSearch) { buildSearch(st); searchGroup.visible = true; } else searchGroup.visible = false;
    updateMap(st);
  }
  controls.update();
  renderer.render(scene, camera);
  const lg = "<b>TF axes</b> <span class='x'>X red</span> · <span class='y'>Y green</span> · <span class='z'>Z blue</span><br>" +
    `Fusion assembly model (NLOS_robot) · ${modelStatus}<br><span style='color:${C.scan}'>■</span> LiDAR points · <span style='color:${C.amber}'>◢</span> Sound direction ±27° · ` +
    `<span style='color:${C.amber}'>V</span> Possible survivor positions · <span style='color:${C.white}'>◎</span> target · path`;
  if (legend.innerHTML !== lg) legend.innerHTML = lg;
}

// render only while the 3D tab is shown
function setMode(m) {
  if (m === "3d") { if (!built) build(); else { resize(); renderer.setAnimationLoop(tick); } }
  else if (renderer) renderer.setAnimationLoop(null);
}
window.addEventListener("nlos-mode", e => setMode(e.detail));
if (N.mode === "3d") setMode("3d");                     // tab chosen before this module loaded

// toolbar toggles of the 3D tab
const tgl = (id, f) => { const b = document.getElementById(id); b.onclick = () => { const on = !b.classList.contains("on"); b.classList.toggle("on", on); f(on); }; };
tgl("t3Axes", on => { showAxes = on; });
tgl("t3Labels", on => { showLabels = on; });
tgl("t3Scan", on => { if (scanPoints) scanPoints.visible = on; });
tgl("t3Model", on => { if (modelGroup) modelGroup.visible = on; });
tgl("t3Search", on => { showSearch = on; });
document.getElementById("t3Reset").onclick = () => { if (built) resetView(); };
