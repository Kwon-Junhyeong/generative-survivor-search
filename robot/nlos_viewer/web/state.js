/* What the robot is doing, in words. Shared by the operator console (app.js: who commands the wheels) and the
   presentation screen (show.js: one sentence for an audience). Pure functions of the stream state `st`
   (one /api/stream message): NLOSState.authority, side, story, and METHOD, the names of the search methods. */
"use strict";
const NLOSState = (() => {
  const METHOD = { cpost: "Acoustic model + computed source probability", gs: "Acoustic model + sound-conditioned generator", post: "Generative map + sound evidence weighting", pfw: "Generative + direction weighting", pf: "Generative + uniform weighting",
                   doa: "Direction-following rule", frontier: "Nearest frontier" };

  // who commands the wheels now: manual (console joystick), auto (search or a Nav2 goal), idle
  function authority(st, alive = true) {
    if (!st || !alive) return { key: "off", text: "No connection" };
    const c = st.cmd || [0, 0], se = st.search || {}, nav = st.nav || {};
    if (Math.abs(c[0]) + Math.abs(c[1]) > 1e-3) return { key: "manual", text: "Manual control" };
    if (se.running) return { key: "auto", text: "Autonomous search" };
    if (nav.active) return { key: "auto", text: "Autonomous drive" };
    return { key: "idle", text: "Stopped" };
  }

  // direction relative to the robot's heading, in words (radians, counter-clockwise from the front)
  function side(rel) {
    const d = ((rel * 180 / Math.PI) % 360 + 540) % 360 - 180, a = Math.abs(d);
    if (a < 22.5) return "front";
    if (a > 157.5) return "rear";
    const lr = d > 0 ? "left" : "right";
    return a < 67.5 ? lr + " front" : a < 112.5 ? lr : lr + " rear";
  }

  // step of the search cycle: 0 listen, 1 predict (generate the maps, weight them), 2 move; -1 none, 3 finished;
  // returns { step, title, sub, progress (0..1, optional) }
  function story(st, alive = true) {
    if (!st || !alive) return { step: -1, title: "Connecting to the robot", sub: "" };
    const se = st.search || {}, pose = st.pose;
    const k = ((se.info && se.info.weights) || []).length || 8;
    if (se.error) return { step: -1, title: "Stopped on an error", sub: String(se.error) };
    if (!se.running) {
      if (se.phase === "done" || String(se.note || "").startsWith("Search ended"))
        return { step: 3, title: "Search finished", sub: String(se.note || "").replace("Search ended: ", "") };
      return { step: -1, title: "Waiting", sub: "Once the search starts, the robot stops to listen, predicts the map of places out of sight, then moves" };
    }
    const stage = se.stage || (se.phase === "listen" ? "listen" : se.phase === "move" ? "move" : "generate");
    if (stage === "listen") {
      const l = se.listen;                                  // [elapsed s, total s, sound frames]
      return { step: 0, title: "Stopped to listen", progress: l && l[1] ? Math.min(1, l[0] / l[1]) : null,
               sub: st.audio && st.audio.active ? "Sound detected" : "No sound heard yet" };
    }
    if (stage === "weight")
      return { step: 1, title: "Picking the maps that fit the sound", sub: `Computing, for each of the ${k} predicted maps, how likely the sound is from that direction` };
    if (stage !== "move")
      return { step: 1, title: "Predicting the map of places out of sight", progress: se.ddim ? se.ddim[0] / se.ddim[1] : null,
               sub: `Drawing ${k} maps that could continue the map seen so far` };
    const heard = se.heard != null, rel = heard && pose ? se.heard * Math.PI / 180 - pose[2] : null;
    const dist = pose && se.waypoint ? Math.hypot(se.waypoint[0] - pose[0], se.waypoint[1] - pose[1]) : null;
    return { step: 2, title: heard ? "Moving toward the sound" : "Moving to places not seen yet",
             sub: (!heard ? "No sound heard, so heading to the nearest unexplored area" : rel != null ? `Sound came from the ${side(rel)}` : "Heading where the sound came from") +
                  (dist != null ? ` · ${dist.toFixed(1)} m to the next stop` : "") };
  }

  return { METHOD, authority, side, story };
})();
