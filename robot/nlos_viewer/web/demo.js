/* Synthetic robot state for checking the design of both pages without the robot: open / or /show with ?demo.
   A corridor with rooms (24 x 14 m, 0.05 m cells, row 0 at y = 0); the robot drives along the corridor; LiDAR points
   are ray-cast on the true walls; the search state shows 8 map hypotheses (possible survivors), a frontier and the
   next stop. NLOSDemo.start(setState, setMap, setPred, setHyp) calls back with the same shapes as /api/stream,
   /api/map, /api/search_pred and /api/search_hyp; setHyp is used by show.js only. */
"use strict";
const NLOSDemo = (() => {
  const enabled = new URLSearchParams(location.search).has("demo");
  const RES = 0.05, W = 480, H = 280;                 // 24 m x 14 m
  const wall = new Uint8Array(W * H), known = new Uint8Array(W * H);
  const idx = (x, y) => Math.floor(y / RES) * W + Math.floor(x / RES);
  // sets the cells of the rectangle [x0, x1] x [y0, y1] (m) of `arr` to v
  function box(x0, y0, x1, y1, v, arr) {
    for (let j = Math.floor(y0 / RES); j < Math.ceil(y1 / RES); j++)
      for (let i = Math.floor(x0 / RES); i < Math.ceil(x1 / RES); i++) if (i >= 0 && j >= 0 && i < W && j < H) arr[j * W + i] = v;
  }
  function build() {
    box(0, 0, 24, 0.1, 1, wall); box(0, 13.9, 24, 14, 1, wall); box(0, 0, 0.1, 14, 1, wall); box(23.9, 0, 24, 14, 1, wall);
    box(0, 5.9, 24, 6.0, 1, wall); box(0, 8.0, 24, 8.1, 1, wall);                     // corridor walls (y 6..8)
    for (const x of [6, 12, 18]) { box(x, 0, x + 0.1, 6, 1, wall); box(x, 8, x + 0.1, 14, 1, wall); }
    for (const x of [2.5, 8.5, 14.5, 20.5]) { box(x, 5.85, x + 1.0, 6.05, 0, wall); box(x, 7.95, x + 1.0, 8.15, 0, wall); }   // doors
    box(9.5, 10.5, 10.6, 11.2, 1, wall); box(15.2, 2.2, 16.4, 3.0, 1, wall);       // furniture
    box(0, 5.8, 13.2, 8.2, 1, known); box(0, 0, 6.2, 14, 1, known); box(6, 8, 9.6, 11, 1, known); box(6, 3.5, 9.6, 6, 1, known);
  }
  // known part of the plan in the console's map palette (as app.js loadMap)
  function mapImage() {
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    const g = c.getContext("2d"), im = g.createImageData(W, H);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const s = j * W + i, k = ((H - 1 - j) * W + i) * 4;
      const v = !known[s] ? [18, 18, 20] : wall[s] ? [236, 236, 238] : [44, 44, 48];
      im.data[k] = v[0]; im.data[k + 1] = v[1]; im.data[k + 2] = v[2]; im.data[k + 3] = 255;
    }
    g.putImageData(im, 0, 0); return c;
  }
  const PG = { origin: [-0.8, -5.8], n: 128, cell: 0.2 };          // model grid, as "grid" of /search/state
  // made-up mean prediction over the unknown cells (as app.js loadPred)
  function predImage() {
    const n = PG.n, c = document.createElement("canvas"); c.width = n; c.height = n;
    const g = c.getContext("2d"), im = g.createImageData(n, n);
    for (let r = 0; r < n; r++) for (let q = 0; q < n; q++) {
      const x = PG.origin[0] + (q + 0.5) * PG.cell, y = PG.origin[1] + (r + 0.5) * PG.cell;
      if (x < 0 || y < 0 || x >= 24 || y >= 14) continue;
      const s = idx(x, y); if (known[s]) continue;
      let v = wall[s] ? 0.15 : 0.8;
      v *= 0.65 + 0.35 * Math.sin(x * 1.3 + Math.cos(y * 0.9) * 2) * Math.cos(y * 1.1);   // hypotheses disagree
      const k = ((n - 1 - r) * n + q) * 4;
      im.data[k] = 96; im.data[k + 1] = 165; im.data[k + 2] = 250; im.data[k + 3] = Math.max(0, Math.round(v * 255 * 0.7));
    }
    g.putImageData(im, 0, 0); return c;
  }
  // LiDAR points in base_link, ray-cast every 1.5 deg on the true walls up to 10 m
  function scan(px, py, yaw) {
    const out = [];
    for (let a = 0; a < 360; a += 1.5) {
      const t = a * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
      for (let r = 0.15; r < 10; r += 0.04) {
        const x = px + c * r, y = py + s * r;
        if (x < 0 || y < 0 || x >= 24 || y >= 14) break;
        if (wall[idx(x, y)]) { const lx = c * r, ly = s * r, cy = Math.cos(-yaw), sy = Math.sin(-yaw); out.push(cy * lx - sy * ly, sy * lx + cy * ly); break; }
      }
    }
    return out;
  }
  // possible survivor per hypothesis: x, y (m), weight
  const GOALS = [[21.2, 11.5, 0.42], [15.3, 11.8, 0.19], [20.6, 2.6, 0.12], [9.0, 12.6, 0.08], [15.0, 4.6, 0.07],
                 [22.6, 4.2, 0.06], [3.0, 12.4, 0.04], [10.5, 1.8, 0.02]];
  // search cycle (8 s): listen 2 s, grid, generate (DDIM 20 steps), weight, move
  function cycle(t) {
    const c = t % 8;
    if (c < 2) return { stage: "listen", listen: [Math.round(c * 10) / 10, 2, Math.floor(c * 4)], ddim: null };
    if (c < 2.1) return { stage: "grid", ddim: null };
    if (c < 3.6) return { stage: "generate", ddim: [Math.min(20, 1 + Math.floor((c - 2.1) / 1.5 * 20)), 20] };
    if (c < 3.8) return { stage: "weight", ddim: null };
    return { stage: "move", ddim: null };
  }
  // 8 map hypotheses on the model grid (presentation screen): the observed cells and, per hypothesis, the generated
  // free cells of the unknown region (the true plan with the far corridor and each room present or not)
  function hypotheses() {
    const n = PG.n, m = n * n, of = new Uint8Array(m), oo = new Uint8Array(m), free = [];
    const xy = c => [PG.origin[0] + (c % n + 0.5) * PG.cell, PG.origin[1] + (Math.floor(c / n) + 0.5) * PG.cell];
    const inside = (x, y) => x >= 0 && y >= 0 && x < 24 && y < 14;
    for (let c = 0; c < m; c++) { const [x, y] = xy(c); if (inside(x, y) && known[idx(x, y)]) (wall[idx(x, y)] ? oo : of)[c] = 1; }
    const END = [24, 24, 20, 24, 24, 17.5, 24, 15.5], ROOMS = [0b11111111, 0b10110111, 0b11011010, 0b01101111, 0b11100101, 0b00111011, 0b10011101, 0b01010110];
    for (let k = 0; k < 8; k++) {
      const f = new Uint8Array(m);
      for (let c = 0; c < m; c++) {
        if (of[c] || oo[c]) continue;
        const [x, y] = xy(c); if (!inside(x, y) || wall[idx(x, y)]) continue;
        const room = Math.min(3, Math.floor(x / 6)) + (y > 8 ? 4 : 0), corridor = y > 6 && y < 8;
        if (corridor ? x < END[k] : (x < END[k] + 1 && (ROOMS[k] >> room) & 1)) f[c] = 1;
      }
      free.push(f);
    }
    return { k: 8, n, grid: PG, of, oo, free };
  }
  function start(setState, setMap, setPred, setHyp) {
    build();
    setMap({ w: W, h: H, res: RES, ox: 0, oy: 0 }, mapImage(), { x0: 0, x1: 13.2, y0: 0, y1: 14 });
    setPred(PG, predImage());
    if (setHyp) setHyp(hypotheses());
    let t0 = performance.now();
    setInterval(() => {
      const t = (performance.now() - t0) / 1000, u = (Math.sin(t * 0.12) + 1) / 2;
      const x = 3 + u * 8.5, y = 7.0 + 0.15 * Math.sin(t * 0.7), dir = Math.cos(t * 0.12) >= 0 ? 0 : Math.PI;
      const yaw = dir + 0.08 * Math.sin(t * 0.7);
      const best = GOALS[0], heard = Math.atan2(8.0 - y, 14.0 - x) - yaw + 0.05 * Math.sin(t * 2);
      const wp = [Math.min(x + 3, 12.6), 7.0];
      setState({
        t: Date.now() / 1000, frame: "map", pose: [x, y, yaw], map_seq: 1, map_info: [W, H, RES],
        scan: scan(x, y, yaw), scan_info: { n: 240, nearest: [0.9, 90], max_range: 40 },
        odom: { v: 0.18, w: 0.02 }, wheels: { left: 0.18, right: 0.18 }, cmd: [0, 0], limits: [0.25, 1.5], save: true,
        audio: { doa: [heard, 0.1], active: true, spectrum: Array.from({ length: 72 }, (_, k) => Math.exp(-0.5 * ((((k * 5 * Math.PI / 180 - heard) + 3 * Math.PI) % (2 * Math.PI) - Math.PI) / 0.45) ** 2)), mic_db: [38, 36, 31, 33] },
        frames: { laser: [0, 0, 0.1954, 0, 0, 0, 1], mic_array: [0, 0, 0.224, 0, 0, 0, 1], camera_link: [0.043, 0, 0.1, 0, 0, 0, 1], imu_link: [0, 0, 0.0807, 0, 0, 0, 1] },
        rates: { scan: { hz: 15, age: 0.05 }, odom: { hz: 50, age: 0.02 }, joints: { hz: 50, age: 0.02 }, map: { hz: 1, age: 0.8 }, doa: { hz: 4, age: 0.1 }, camera: { hz: 13, age: 0.05 } },
        sys: { cpu: 34, gpu: 41, temp: { cpu: 55, gpu: 54, tj: 57 }, mem_used: 2.9, mem_total: 7.3, power_w: 9.8, net: { ssid: "robot-hotspot", ip: [["wlan0", "192.168.0.23"]] } },
        search: Object.assign({ ready: true, running: true, method: "cpost", n_onsets: 3, phase: "move", step: 6 + Math.floor(t / 8), plan_s: 1.6,
                  timing: { grid_ms: 38, generate_ms: 1424, weight_ms: 212 }, grid_cells: [2410, 612], heard: Math.round((heard + yaw) * 180 / Math.PI + 360) % 360, n_obs: 6,
                  info: { n_frontier: 214, weights: GOALS.map(g => g[2]) }, goals_xy: GOALS.map(g => [g[0], g[1]]),
                  target: [13.0, 7.0], waypoint: wp, nav: "Moving" }, cycle(t)),
        graph: { nodes: ["/controller_manager", "/robot_state_publisher", "/pacecat_node", "/rtabmap", "/audio_capture", "/ov5647_camera",
                         "/nlos_console", "/nlos_search", "/controller_server", "/planner_server", "/bt_navigator", "/velocity_smoother"],
                 topics: { "/scan": [1, 3], "/map": [1, 4], "/odom": [1, 3], "/joint_states": [1, 2], "/acoustic/spectrum": [1, 1],
                           "/acoustic/spectrum": [1, 1], "/acoustic/spectrum_early": [1, 1], "/camera/image_raw": [1, 1], "/search/state": [1, 1], "/cmd_vel_nav": [1, 1],
                           "/cmd_vel": [1, 1], "/plan": [1, 1], "/tf": [3, 6] } },
        procs: { robot: { label: "Drive · LiDAR · SLAM", running: true, since: Date.now() / 1000 - 760 },
                 nav2: { label: "Nav2", running: true, since: Date.now() / 1000 - 700 },
                 search: { label: "Search node", running: true, since: Date.now() / 1000 - 420 },
                 record: { label: "Experiment recording (rosbag)", running: true, since: Date.now() / 1000 - 400, info: "bags/run_20261119_141502" } },
        nav: { ready: true, active: true, goal: null, plan: [x, y, (x + wp[0]) / 2, 7.0, wp[0], wp[1]] },
      });
    }, 100);
  }
  return { enabled, start };
})();
