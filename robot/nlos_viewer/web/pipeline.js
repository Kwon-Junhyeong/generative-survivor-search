/* Pipeline tab of the operator console (NLOSPipeline.update(st), called by app.js every 200 ms while it is open):
   the processing chain of the robot (ROS 2 topics and the search node stages) with live status, the search cycle,
   the timing of the last decision, the running nodes and the topic connections (st.graph).
     LiDAR -> SLAM -> model grid  \
                                    generative model -> hypothesis weighting -> frontier -> Nav2 -> drive
     mics -> direction -> fans     /
   Block state: ok (data flowing), busy (processing now), idle (waiting), bad (was flowing, stopped),
   off (not running) */
"use strict";
const NLOSPipeline = (() => {
  const $ = id => document.getElementById(id);
  const fmt = (v, n = 0) => (v === undefined || v === null || isNaN(v)) ? "—" : Number(v).toFixed(n);
  const seen = {};
  const rate = (st, k) => (st.rates || {})[k];
  function flow(st, k, minHz) {                 // topic block state from its rate
    const r = rate(st, k);
    if (!r || r.age === null) return seen[k] ? "bad" : "off";
    if (r.age < 2) seen[k] = true;
    if (r.age > 3) return "bad";
    return r.hz >= minHz * 0.6 ? "ok" : "idle";
  }
  const BLOCKS = {
    lidar: { t: "2D LiDAR", s: "/scan" }, slam: { t: "SLAM", s: "RTAB-Map · /map" }, grid: { t: "Grid", s: "0.05 → 0.2 m, 128²" },
    mic: { t: "Mic, 4 channels", s: "XVF3800 · 16 kHz" }, doa: { t: "Direction estimate", s: "Acoustic model · /acoustic" }, fans: { t: "Direction history", s: "last 12 stops" },
    model: { t: "Generator", s: "Diffusion U-Net · DDIM" }, weight: { t: "Hypothesis weights", s: "heard-direction likelihood" },
    frontier: { t: "Frontier choice", s: "min expected travel" }, nav: { t: "Nav2", s: "path planning · following" }, drive: { t: "Drive", s: "ros2_control · Nano" },
  };
  // HTML of one block: title, subtitle, live value, progress bar
  function block(id) {
    const b = BLOCKS[id];
    return `<div class="blk" id="pb-${id}"><div class="bt">${b.t}</div><div class="bs mono">${b.s}</div>` +
           `<div class="bv mono" id="pv-${id}">—</div><div class="bar"><i id="pp-${id}"></i></div></div>`;
  }
  const arrow = '<div class="arw">→</div>';
  // the content of the tab, built on the first update
  function build() {
    $("pipe").innerHTML = `
      <div class="pipe-wrap">
        <div class="pipe-sec">Data flow <span class="muted" id="pipeNote"></span></div>
        <div class="pipe-in">
          <div class="pipe-row">${block("lidar")}${arrow}${block("slam")}${arrow}${block("grid")}</div>
          <div class="pipe-row">${block("mic")}${arrow}${block("doa")}${arrow}${block("fans")}</div>
          <div class="pipe-join">↘<br>↗</div>
        </div>
        <div class="pipe-row main">${block("model")}${arrow}${block("weight")}${arrow}${block("frontier")}${arrow}${block("nav")}${arrow}${block("drive")}</div>
        <div class="pipe-sec">Search cycle</div>
        <div class="cycle" id="cycle"><div data-p="listen">Listen</div><div data-p="plan">Plan</div><div data-p="move">Move</div></div>
        <div class="pipe-sec">Processing time of the last decision</div>
        <div class="timing" id="timing"></div>
        <div class="pipe-sec">ROS 2 nodes <span class="muted" id="nodeCount"></span></div>
        <div class="nodes mono" id="nodes"></div>
        <div class="pipe-sec">Topic links <span class="muted">(pub / sub)</span></div>
        <div class="topics mono" id="topics"></div>
      </div>`;
  }
  // state class, value text and progress (0..1, null hides the bar) of one block
  function set(id, state, value, prog) {
    const el = $("pb-" + id); if (!el) return;
    el.className = "blk " + state; $("pv-" + id).textContent = value;
    const p = $("pp-" + id); p.parentElement.style.visibility = prog == null ? "hidden" : "visible"; if (prog != null) p.style.width = (prog * 100).toFixed(0) + "%";
  }
  function update(st) {
    if (!$("pb-lidar")) build();
    const se = st.search || {}, au = st.audio || {}, nav = st.nav || {}, tm = se.timing || {};
    const stage = se.running ? se.stage : null, busy = s => stage === s;
    const r = k => rate(st, k) || {};
    set("lidar", flow(st, "scan", 8), r("scan").hz ? `${fmt(r("scan").hz, 1)} Hz · ${(st.scan_info || {}).n || 0} pts` : "No signal");
    set("slam", flow(st, "map", 0) === "idle" ? "ok" : flow(st, "map", 0), r("map").age != null ? `Updated ${fmt(r("map").age, 0)} s ago` : "No map");
    set("grid", busy("grid") ? "busy" : se.grid_cells ? "ok" : se.ready ? "idle" : "off",
        se.grid_cells ? `Free ${se.grid_cells[0]} · wall ${se.grid_cells[1]} · ${fmt(tm.grid_ms)} ms` : "Idle");
    set("mic", flow(st, "doa", 2), au.mic_db ? `${fmt(Math.max(...au.mic_db), 0)} dB` : "No signal");
    set("doa", busy("listen") ? "busy" : flow(st, "doa", 2), au.doa ? `${Math.round(((au.doa[0] * 180 / Math.PI) % 360 + 360) % 360)}° · sound detected` : "No sound",
        busy("listen") && se.listen ? se.listen[0] / se.listen[1] : null);
    set("fans", se.n_obs ? "ok" : se.ready ? "idle" : "off", `${se.n_obs || 0} obs` + (busy("listen") && se.listen ? ` · collected ${se.listen[2]}` : ""));
    const dd = se.ddim;
    set("model", busy("generate") ? "busy" : tm.generate_ms ? "ok" : se.ready ? "idle" : "off",
        busy("generate") && dd ? `Generating 8 hypotheses · step ${dd[0]}/${dd[1]}` : tm.generate_ms ? `8 hypotheses · ${fmt(tm.generate_ms / 1000, 2)} s` : "Idle",
        busy("generate") && dd ? dd[0] / dd[1] : null);
    const ws = (se.info || {}).weights || [];
    set("weight", busy("weight") ? "busy" : ws.length ? "ok" : se.ready ? "idle" : "off", ws.length ? `Top ${Math.round(Math.max(...ws) * 100)}% · ${fmt(tm.weight_ms)} ms` : "Idle");
    set("frontier", busy("weight") ? "busy" : se.target ? "ok" : se.ready ? "idle" : "off",
        se.target ? `1 of ${(se.info || {}).n_frontier || "—"}` : (se.note || "Idle"));
    set("nav", !nav.ready ? "off" : nav.active || busy("move") ? "busy" : "idle", !nav.ready ? "Off" : nav.active ? "Commanding" : (nav.goal ? nav.goal.status : "Idle"));
    set("drive", flow(st, "joints", 20), r("joints").hz ? `${fmt(r("joints").hz, 0)} Hz · ${fmt((st.odom || {}).v, 2)} m/s` : "No signal");
    $("pipeNote").textContent = se.running ? `· decision ${se.step}` : se.ready ? "· search idle" : "· search node off";
    // cycle
    const ph = se.running ? (stage === "listen" ? "listen" : stage === "move" ? "move" : "plan") : null;
    for (const el of $("cycle").children) el.className = el.dataset.p === ph ? "on" : "";
    // timing breakdown
    const parts = [["Grid", tm.grid_ms], ["Generator", tm.generate_ms], ["Weight · pick", tm.weight_ms]];
    const tot = parts.reduce((a, p) => a + (p[1] || 0), 0);
    $("timing").innerHTML = tot ? parts.map(([n, v]) =>
      `<div class="trow"><span>${n}</span><div class="tbar"><i style="width:${(100 * (v || 0) / tot).toFixed(1)}%"></i></div><span class="mono">${fmt(v)} ms</span></div>`).join("") +
      `<div class="trow total"><span>Total</span><div></div><span class="mono">${fmt(tot)} ms</span></div>` : '<div class="muted">No decision yet</div>';
    // ROS graph
    const g = st.graph || {};
    $("nodeCount").textContent = g.nodes ? `${g.nodes.length} running` : "";
    $("nodes").innerHTML = (g.nodes || []).map(n => `<span>${n}</span>`).join("");
    $("topics").innerHTML = Object.entries(g.topics || {}).map(([t, [p, s]]) =>
      `<div class="${p ? "" : "dim"}"><span>${t}</span><span>${p} / ${s}</span></div>`).join("");
  }
  return { update };
})();
