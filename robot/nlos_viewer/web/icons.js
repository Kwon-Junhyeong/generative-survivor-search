/* Map symbols shared by the operator console (app.js) and the presentation screen (show.js), drawn on a 2D canvas
   in operations style: flat 2D, no gradients / shadows / glow (High-Performance HMI, ISA-101); color carries
   meaning only: blue = this robot and its own sensing, amber = acoustic evidence and possible victims,
   white = plans and objectives, green / amber / red = status only. Every symbol has its value in text.
   Possible victim: "V" marker after the INSARAG victim marking (V = possible / known victim location).
   Sizes in device pixels (dpr() scales them; scale(k) enlarges every symbol for the presentation screen).
   Functions taking `tf` get a function (x, y) in base_link meters -> canvas pixels and `s` = pixels per meter. */
"use strict";
const NLOSIcons = (() => {
  let K = 1;                                         // extra scale of every symbol (presentation screen)
  const dpr = () => (window.devicePixelRatio || 1) * K;
  const C = { own: "#5b9dff", ownLine: "#a8c8ff", body: "#232327", bodyLine: "#a0a0a8", detail: "#6b6b73",
              amber: "#f0a93b", white: "#f3f3f4", text: "#f3f3f4", label: "rgba(12,12,13,.86)" };
  const poly = (ctx, tf, pts) => { ctx.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = tf(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }); ctx.closePath(); };
  const rect = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const font = (px, w = 500) => `${w} ${px * dpr()}px "Pretendard", "Noto Sans KR", system-ui, sans-serif`;

  // chassis outline in base_link meters from robot.yaml "chassis" (wheel wells cut out at both sides)
  function chassis(c) {
    const F = c.front, R = -c.rear, H = c.half_width, fw = c.front_wells, rw = c.rear_wells;
    return [[F, -H], [F, H], [fw.x1, H], [fw.x1, H - fw.depth], [fw.x0, H - fw.depth], [fw.x0, H],
            [rw.x1, H], [rw.x1, H - rw.depth], [rw.x0, H - rw.depth], [rw.x0, H], [R, H],
            [R, -H], [rw.x0, -H], [rw.x0, -H + rw.depth], [rw.x1, -H + rw.depth], [rw.x1, -H],
            [fw.x0, -H], [fw.x0, -H + fw.depth], [fw.x1, -H + fw.depth], [fw.x1, -H]];
  }

  // this robot: plan view of the real chassis (robot.yaml / Fusion), line drawing; compact symbol when small
  function robot(ctx, tf, s, info, opt = {}) {
    const d = dpr(), c = info && info.chassis;
    if (!c || (c.front + c.rear) * s < 34 * d) return arrow(ctx, tf, s, opt);
    const r = info.wheel_radius, half = info.wheel_separation / 2, ww = c.wheel_width;
    const lw = Math.max(1 * d, s * 0.0028);
    ctx.save();
    poly(ctx, tf, chassis(c)); ctx.fillStyle = C.body; ctx.fill();
    ctx.lineWidth = Math.max(1.5 * d, s * 0.004); ctx.strokeStyle = C.own; ctx.stroke();
    ctx.lineWidth = lw; ctx.strokeStyle = C.detail;
    poly(ctx, tf, rect(-0.130, -0.041, -0.074, 0.048)); ctx.stroke();                 // Jetson (rear part)
    poly(ctx, tf, rect(-0.072, -0.060, 0.042, 0.060)); ctx.stroke();                  // upper decks
    for (const sy of [1, -1]) {                                                        // drive wheels, casters
      poly(ctx, tf, rect(-r, sy * (half - ww / 2), r, sy * (half + ww / 2))); ctx.fillStyle = "#111113"; ctx.fill();
      ctx.strokeStyle = C.bodyLine; ctx.stroke();
      const [ca, cb] = tf(c.caster.x, sy * c.caster.y);
      ctx.beginPath(); ctx.arc(ca, cb, s * 0.012, 0, 2 * Math.PI); ctx.stroke();
    }
    const [ox, oy] = tf(0, 0);
    ctx.strokeStyle = C.bodyLine; ctx.beginPath(); ctx.arc(ox, oy, s * 0.05, 0, 2 * Math.PI); ctx.stroke();   // microphone board
    ctx.fillStyle = opt.listening ? C.amber : C.bodyLine;                                                        // microphones
    for (const [x, y] of [[0.033, 0.033], [0.033, -0.033], [-0.033, -0.033], [-0.033, 0.033]]) {
      const [a, b] = tf(x, y); ctx.beginPath(); ctx.arc(a, b, Math.max(1.3 * d, s * 0.0045), 0, 2 * Math.PI); ctx.fill();
    }
    ctx.strokeStyle = C.own; ctx.lineWidth = lw;                                       // LiDAR center (turning center)
    const k = Math.max(4 * d, s * 0.014);
    ctx.beginPath(); ctx.moveTo(ox - k, oy); ctx.lineTo(ox + k, oy); ctx.moveTo(ox, oy - k); ctx.lineTo(ox, oy + k); ctx.stroke();
    poly(ctx, tf, [[c.front + 0.045, 0], [c.front + 0.005, 0.03], [c.front + 0.005, -0.03]]);   // heading
    ctx.fillStyle = C.own; ctx.fill();
    ctx.restore();
  }

  // compact symbol of this robot: flat heading chevron
  function arrow(ctx, tf, s, opt) {
    const d = dpr(), [x, y] = tf(0, 0), [hx, hy] = tf(1, 0), a = Math.atan2(hy - y, hx - x), L = 11 * d;
    ctx.save(); ctx.translate(x, y); ctx.rotate(a);
    ctx.beginPath(); ctx.moveTo(L, 0); ctx.lineTo(-L * 0.8, L * 0.75); ctx.lineTo(-L * 0.4, 0); ctx.lineTo(-L * 0.8, -L * 0.75); ctx.closePath();
    ctx.fillStyle = C.own; ctx.fill(); ctx.lineWidth = 1.2 * d; ctx.strokeStyle = "#0c0c0d"; ctx.stroke();
    ctx.restore();
  }

  // value label: text on a dark backing, no border
  function tag(ctx, x, y, text, color = C.text, anchor = "left") {
    const d = dpr();
    ctx.save(); ctx.font = font(11, 600);
    const w = ctx.measureText(text).width + 8 * d, h = 16 * d, x0 = anchor === "left" ? x : anchor === "right" ? x - w : x - w / 2;
    ctx.fillStyle = C.label; ctx.beginPath(); ctx.roundRect(x0, y - h / 2, w, h, 3 * d); ctx.fill();
    ctx.fillStyle = color; ctx.textBaseline = "middle"; ctx.fillText(text, x0 + 4 * d, y + 0.5 * d);
    ctx.restore();
  }

  // possible victim (one map hypothesis): "V" marker; probability as text, emphasis by line weight
  function victim(ctx, x, y, w, opt = {}) {
    const d = dpr(), R = 8 * d;
    ctx.save();
    ctx.globalAlpha = 0.5 + 0.5 * Math.min(1, w / 0.25);
    ctx.fillStyle = "#18181a"; ctx.beginPath(); ctx.arc(x, y, R, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = C.amber; ctx.lineWidth = (opt.best ? 2.4 : 1.4) * d; ctx.stroke();
    if (opt.best) { ctx.lineWidth = 1 * d; ctx.beginPath(); ctx.arc(x, y, R + 4 * d, 0, 2 * Math.PI); ctx.stroke(); }
    ctx.fillStyle = C.amber; ctx.font = font(10, 800); ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("V", x, y + 0.5 * d);
    ctx.restore();
    if (opt.label) tag(ctx, x + R + 6 * d, y, opt.label, C.amber);
  }

  // heard direction: wedge of +-err around the bearing (screen angles), outline + faint fill, value at the tip
  function bearing(ctx, x, y, ang, err, len, text) {
    const d = dpr();
    ctx.save();
    ctx.fillStyle = "rgba(240,169,59,.10)"; ctx.strokeStyle = "rgba(240,169,59,.7)"; ctx.lineWidth = 1 * d;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.arc(x, y, len, ang - err, ang + err); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = C.amber; ctx.lineWidth = 1.8 * d;
    const ex = x + Math.cos(ang) * len, ey = y + Math.sin(ang) * len;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.restore();
    if (text) tag(ctx, ex + 6 * d * Math.cos(ang), ey + 6 * d * Math.sin(ang), text, C.amber, Math.cos(ang) >= 0 ? "left" : "right");
  }

  // objective (chosen frontier): reticle
  function objective(ctx, x, y, label) {
    const d = dpr(), R = 9 * d;
    ctx.save(); ctx.strokeStyle = C.white; ctx.lineWidth = 1.6 * d;
    ctx.beginPath(); ctx.arc(x, y, R, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath();
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x + dx * (R - 3 * d), y + dy * (R - 3 * d)); ctx.lineTo(x + dx * (R + 5 * d), y + dy * (R + 5 * d)); }
    ctx.stroke();
    ctx.fillStyle = C.white; ctx.beginPath(); ctx.arc(x, y, 1.6 * d, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
    if (label) tag(ctx, x + R + 4 * d, y - R - 6 * d, label, C.white);       // above right
  }

  // next stop: hollow square
  function waypoint(ctx, x, y, label) {
    const d = dpr(), k = 5 * d;
    ctx.save(); ctx.strokeStyle = C.white; ctx.lineWidth = 1.6 * d; ctx.strokeRect(x - k, y - k, 2 * k, 2 * k); ctx.restore();
    if (label) tag(ctx, x - k, y + k + 12 * d, label, C.white);              // below
  }

  // place the robot could not reach or pass (avoided by later decisions): amber cross in a circle
  function blocked(ctx, x, y, label) {
    const d = dpr(), k = 5 * d;
    ctx.save(); ctx.strokeStyle = C.amber; ctx.lineWidth = 1.8 * d;
    ctx.beginPath(); ctx.arc(x, y, k * 1.5, 0, 2 * Math.PI);
    ctx.moveTo(x - k, y - k); ctx.lineTo(x + k, y + k); ctx.moveTo(x + k, y - k); ctx.lineTo(x - k, y + k); ctx.stroke();
    ctx.restore();
    if (label) tag(ctx, x + 2 * k, y - 2 * k, label, C.amber);
  }

  // planned route: dashed white line
  function route(ctx, pts) {
    if (pts.length < 2) return;
    const d = dpr();
    ctx.save(); ctx.strokeStyle = C.white; ctx.lineWidth = 1.8 * d; ctx.setLineDash([7 * d, 5 * d]); ctx.lineJoin = "round";
    ctx.beginPath(); pts.forEach(([a, b], i) => i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)); ctx.stroke();
    ctx.restore();
  }

  // diagonal hatch for predicted (not observed) space
  let hatch = null;
  function hatchPattern(ctx) {
    if (hatch) return hatch;
    const d = dpr(), n = Math.round(7 * d), c = document.createElement("canvas"); c.width = c.height = n;
    const g = c.getContext("2d"); g.strokeStyle = "rgba(205,205,215,.34)"; g.lineWidth = 1 * d;   // quiet texture
    g.beginPath(); g.moveTo(0, n); g.lineTo(n, 0); g.moveTo(-n / 2, n / 2); g.lineTo(n / 2, -n / 2); g.moveTo(n / 2, n * 1.5); g.lineTo(n * 1.5, n / 2); g.stroke();
    hatch = ctx.createPattern(c, "repeat"); return hatch;
  }

  const scale = k => { K = k; hatch = null; };
  return { C, robot, arrow, tag, victim, bearing, objective, waypoint, blocked, route, hatchPattern, chassis, scale, dpr };
})();
