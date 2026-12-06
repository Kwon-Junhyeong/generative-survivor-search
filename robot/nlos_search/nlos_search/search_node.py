"""Sound-source search node: the simulated method driven by SLAM, the microphone array and Nav2; it repeats LISTEN ->
PLAN -> MOVE (see Search). Started by nlos_bringup/launch/search.launch.py.
In:  /map (OccupancyGrid), /audio/raw (Int16MultiArray, 16 kHz), TF map -> base_link, /search/method (String), the HTTP
     acoustic service `acoustic_url`/infer; methods post, pfw, pf, doa: /acoustic/spectrum, /acoustic/spectrum_early,
     /audio/active.
Out: Nav2 action /navigate_to_pose, /search/state (String, JSON). Services /search/start, /search/stop (Trigger).
Files: parameters `model` (map_diff.pt) and `obs_model` (obs_model.npz, required by cpost).
"""
import base64
import json
import math
import os
import threading
import urllib.request
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy import ndimage
from std_msgs.msg import Bool, Float32MultiArray, Int16MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from .core import CELL, MOVE, N, map_change, peak_dir
from .planner import Planner

N_SIG = 48384       # samples the acoustic model takes (3.02 s at 16 kHz, sim/am_joint.py)
MAX_DEAF = 3        # listens in a row that bring nothing back before the search stops


def yaw_of(q):
    """Yaw (rad) of a quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Search(Node):
    """The search loop, run in its own thread (loop):

    LISTEN (robot stopped; cpost / gs: `listen_gs_s` seconds, then the last `clip_s` of the raw microphones go to the
           acoustic service (hear_gs); other methods: `listen_s` seconds of direction spectra while sound is detected)
    -> PLAN (model grid from /map, map hypotheses weighted by what was heard, frontier of least expected travel,
           approach target or arrival; waypoint `move_m` along the known path)
    -> MOVE (Nav2 NavigateToPose to the waypoint) -> LISTEN ...
    Robot additions (not in the simulation):
      - deciding again while moving when the map seen since the decision makes it stale (core.map_change), from the
        current pose with the sounds heard so far; the Nav2 goal is replaced if the waypoint moved by more than 0.5 m.
        At most `replan_max_per_move` per move, `replan_min_interval_s` apart.
      - failed goals: when Nav2 aborts, rejects or times out (`nav_timeout_s`), cells within `fail_radius_m` of the
        waypoint (and of the point just ahead of the robot, if it stopped more than 1 m short) are removed from every
        later path. When nothing else is left they are tried once more; a second failure ends the search.
      - approach after the declared arrival (home_next), only when final_standoff_m >= 0.
      replan_while_moving:=false fail_radius_m:=0.0 give the simulated behavior.
    Method (planner.Planner.METHODS): parameter `method`, replaced at each start by the latest /search/method
    (std_msgs/String, transient local) that the console publishes before calling start.
    /search/state is published after every decision and phase change.
    """

    def __init__(self):
        super().__init__("nlos_search")
        p = lambda n, v: self.declare_parameter(n, v).value
        self.model_path = os.path.expanduser(p("model", "~/nlos_ws/models/map_diff.pt"))
        # methods other than gs and cpost: listening time and direction spectrum topics
        self.listen_s = float(p("listen_s", 2.0))
        self.min_active = int(p("min_active_frames", 2))
        self.spec_topic = p("spectrum_topic", "/acoustic/spectrum")
        self.early_topic = p("early_topic", "/acoustic/spectrum_early")
        # methods gs and cpost: the last clip_s of the four raw microphones go to the acoustic model service
        # (sim/am_server.py) at the end of every listen
        self.acoustic_url = p("acoustic_url", "http://localhost:8765")
        self.raw_channels = list(p("raw_channels", [2, 5, 3, 4]))    # device channels in the order of the model's microphones
        self.listen_gs_s = float(p("listen_gs_s", 3.3))          # time the robot stands; the last clip_s go to the model
        # signal length sent to the acoustic model, 1 s .. N_SIG (its training length); listen_gs_s must be as long
        self.clip_n = min(N_SIG, max(16000, int(round(float(p("clip_s", N_SIG / 16000)) * 16000))))
        self.human_min = float(p("human_min", 0.5))        # least human-sound score of the target slot
        self.move = max(2, int(round(float(p("move_m", 3.0)) / CELL)))     # distance between two listens
        # after the declared arrival, drive towards the heard direction and stop this far in front of the object
        # there (home_next); negative: stop where the arrival was declared
        self.final_standoff = float(p("final_standoff_m", -1.0))
        self.home_step = float(p("home_step_m", 0.6))      # one move of that approach (home_next)
        self.home_max = int(p("home_max", 8))
        self.fill_gap = int(round(float(p("fill_gap_m", 0.0)) / CELL))    # see grid_now; 0 = the grid as observed
        # method cpost: measured behavior of the acoustic model (sim/am_joint.py errmodel -> obs_model.npz)
        self.obs_model = os.path.expanduser(p("obs_model", "~/nlos_ws/models/obs_model.npz"))
        self.outliers = float(p("outliers", 0.05))
        self.sight = bool(p("recognize_on_sight", False))  # cpost: True = the simulation's assumption (see planner.py)
        # gs / cpost: the 25.6 m window follows the robot once it is closer than this to the border, so that a source
        # further than 12.8 m from the start stays among the candidates (0: only when the robot leaves the window)
        self.recenter_margin = int(round(float(p("recenter_margin_m", 6.0)) / CELL))
        self.raw = []                      # recent blocks of the raw microphones [n, 4] int16
        self.method = p("method", "cpost")
        self.max_steps = int(p("max_steps", 80))
        self.base_frame = p("base_frame", "base_link")

        self.replan = bool(p("replan_while_moving", True))
        self.replan_new_cells = int(round(float(p("replan_new_area_m2", 8.0)) / (CELL * CELL)))
        self.replan_min_s = float(p("replan_min_interval_s", 2.0))
        self.replan_max = int(p("replan_max_per_move", 3))
        self.nav_timeout = float(p("nav_timeout_s", 120.0))

        # 8 maps x 10 DDIM steps: no loss against 8 x 20 in simulation
        self.planner = Planner(self.model_path, samples=int(p("samples", 8)), steps=int(p("steps", 10)),
                               method=self.method, obs_model=self.obs_model if os.path.exists(self.obs_model) else None,
                               outliers=self.outliers)
        self.planner.fail_radius = float(p("fail_radius_m", 0.5))
        self.planner.sight = self.sight
        # arrival without recognition (posterior.choose_frontier_cpost): "mass" = the posterior probability that the
        # source is within arrive_radius_m of the robot is arrive_prob or more; "draws" = the rule from the goal draws
        self.planner.arr = p("arrive_rule", "mass")
        self.planner.arr_r = int(round(float(p("arrive_radius_m", 1.0)) / CELL))
        self.planner.arr_p = float(p("arrive_prob", 0.8))
        self.get_logger().info("map prediction model on %s" % self.planner.device)
        self.lock = threading.Lock()
        self.map_msg = None
        self.spectra = []                  # (time, spectrum) while sound is detected
        self.active = False
        self.phase, self.step, self.last = "idle", 0, {}
        self.home = None                   # dict while approaching the source after the declared arrival (home_next)
        self.running = False
        # Stop (service thread) and goal sending (search thread) take this lock, so that no goal leaves after a stop.
        self.ctl = threading.RLock()
        self.run_id = 0                    # changes at every start; a decision from an earlier run is dropped
        self.n_deaf = 0                    # listens in a row that brought nothing back (MAX_DEAF)
        self.nav_done = threading.Event()
        self.nav_status = None             # result of the current Nav2 goal: succeeded, aborted, canceled, rejected
        self.goal_seq = 0                  # id of the current goal; callbacks of replaced goals are ignored
        self.plan_ref = None               # observed cells, target, waypoint and path of the last decision
        self.listen_xy = None              # map-frame point of the last listening
        self.n_replans = 0

        map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, map_qos)
        self.create_subscription(Float32MultiArray, self.spec_topic, self.on_spec, 10)
        self.create_subscription(Float32MultiArray, self.early_topic, self.on_early, 10)
        self.early = []                    # first-arrival spectra (one per sound onset) while listening
        self.create_subscription(Bool, "/audio/active", self.on_active, 10)
        self.create_subscription(Int16MultiArray, "/audio/raw", self.on_raw, 100)
        self.pub_state = self.create_publisher(String, "/search/state", QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.method_req = None
        self.create_subscription(String, "/search/method", self.on_method, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_service(Trigger, "/search/start", self.srv_start)
        self.create_service(Trigger, "/search/stop", self.srv_stop)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        from nav2_msgs.action import NavigateToPose
        from rclpy.action import ActionClient
        self.NavigateToPose = NavigateToPose
        self.nav = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.goal_handle = None
        threading.Thread(target=self.loop, daemon=True).start()
        self.publish_state()

    def on_map(self, msg):
        """Keep the latest SLAM map."""
        # An erased map (console: Reset map) drops below half of its observed cells at once, which a growing map never
        # does; the marks of the last search belong to the old map and are cleared unless a search is running.
        known = int(np.count_nonzero(np.asarray(msg.data, np.int8) >= 0))
        erased = known < 0.5 * getattr(self, "map_known", 0)
        self.map_known = known
        with self.lock:
            self.map_msg = msg
        if erased and not self.running:
            self.step, self.last, self.plan_ref = 0, {}, None
            self.publish_state()

    def on_method(self, msg):
        """Method chosen on the console; used at the next /search/start."""
        self.method_req = msg.data.strip()

    def on_early(self, msg):
        """Methods post, pfw, pf, doa: first-arrival spectrum (robot frame, 360 values) during a listen."""
        if self.phase == "listen":
            with self.lock:
                self.early.append(np.asarray(msg.data, float))

    def on_active(self, msg):
        """Sound level above the noise floor (nlos_audio); gates on_spec."""
        self.active = bool(msg.data)

    def on_raw(self, msg):
        """Raw microphone block [samples, device channels] -> the four raw_channels, buffered for hear_gs."""
        x = np.asarray(msg.data, np.int16).reshape(msg.layout.dim[0].size, msg.layout.dim[1].size)[:, self.raw_channels]
        with self.lock:
            self.raw.append(x)
            while sum(len(b) for b in self.raw[1:]) >= 4 * 16000:       # keep the last 4 s
                self.raw.pop(0)

    def hear_gs(self, p, cell, rid):
        """Methods gs and cpost: ask the acoustic model what it hears in the last clip_s (POST of int16 little-endian
        samples to acoustic_url/infer) and hand the answer to the planner (add_heard). p: robot pose (x, y, yaw). The
        target is the active slot that the sound classifier of the service scores highest as a human sound (without
        scores: the most active slot); the other active slots are other sounds. Returns False when nothing came back
        (too little signal, no answer), so that the robot listens again, and None when the search was stopped or
        started again during the request (rid: run_id of the listen)."""
        with self.lock:
            x = np.concatenate(self.raw) if self.raw else np.zeros((0, 4), np.int16)
        self.last["heard"] = self.last["heard_full"] = None
        if not self.planner.inside(cell):
            self.last["note"] = "Outside the grid: nothing added at this stop"
            return True
        if len(x) < self.clip_n:
            self.last["note"] = "Not enough mic signal: listening again"
            return False
        try:
            req = urllib.request.Request(self.acoustic_url + "/infer", data=x[-self.clip_n:].astype("<i2").tobytes())
            r = json.loads(urllib.request.urlopen(req, timeout=8).read())
            act = sorted([q for q in r["slots"] if q["active"] >= 0.1], key=lambda q: -q["active"])
        except Exception as e:
            with self.ctl:
                if not self.current(rid):
                    return None
                self.last["note"] = "No response from the acoustic model: %r" % (e,)
            return False
        if any(q.get("human") is not None for q in act):
            # The service scores the separated signals (BEATs): the target is the active slot of the highest
            # human-sound score, if that is at least human_min; without one the target counts as not heard. On the
            # robot a steady background sound holds one slot at full activity, so the most active slot is not the voice.
            act.sort(key=lambda q: -(q.get("human") or 0.0))
            tgt = act[:1] if (act[0].get("human") or 0.0) >= self.human_min else []
        else:
            tgt = act[:1]                                                             # no scores: the most active slot
        to_map = lambda q: p[2] + math.radians(q["dom_deg"])                          # map frame
        with self.ctl:                                    # what was heard belongs to run rid only
            if not self.current(rid):
                return None
            self.last.pop("note", None)
            self.planner.add_heard(cell, to_map(tgt[0]) if tgt else None, [to_map(q) for q in act if q not in tgt])
            if tgt:
                self.last["heard"] = round(math.degrees(to_map(tgt[0])) % 360, 1)
            slots = [[round(q["active"], 2), round(q["dom_deg"]), round(q["fa_deg"]), round(q["dom_len"], 3),
                      None if q.get("human") is None else round(q["human"], 2)] for q in r["slots"]]
            self.last["acoustic"] = {"slots": slots, "level_db": round(r["level_db"], 1), "ms": r["ms"]}
            self.last["n_obs"] = len(self.planner.heard)
        return True

    def on_spec(self, msg):
        """Methods post, pfw, pf, doa: whole-response spectrum (robot frame, 360 values) while sound is active."""
        if self.phase == "listen" and self.active:
            with self.lock:
                self.spectra.append(np.asarray(msg.data, float))

    def pose(self):
        """Robot pose (x m, y m, yaw rad) in the map frame from TF, None if not available."""
        try:
            t = self.tf.lookup_transform("map", self.base_frame, Time()).transform
        except Exception:
            return None
        return t.translation.x, t.translation.y, yaw_of(t.rotation)

    def srv_start(self, req, res):
        """/search/start: check pose, map, Nav2 and the method, center the grid on the robot and begin listening."""
        p = self.pose()
        if p is None or self.map_msg is None:
            res.success, res.message = False, "No SLAM map or robot pose"
            return res
        if not self.nav.server_is_ready():
            res.success, res.message = False, "Nav2 is not running"
            return res
        m = self.method_req or self.method
        if m not in Planner.METHODS:
            res.success, res.message = False, "Unknown method: %s" % m
            return res
        why = self.planner.usable(m)
        if why:
            res.success, res.message = False, why
            return res
        with self.ctl:                                    # a step of an earlier run writes nothing after this
            self.run_id += 1
            self.planner.method = m
            self.planner.anchor(p[0], p[1])
            self.planner.reset_failures()
            self.plan_ref, self.listen_xy, self.n_replans = None, None, 0
            self.home, self.n_deaf = None, 0
            self.step, self.last, self.running = 0, {"failed_xy": []}, True
            self.set_phase("listen")
        res.success, res.message = True, "Search started (%s): grid center (%.2f, %.2f)" % (m, p[0], p[1])
        return res

    def srv_stop(self, req, res):
        """Stop the search. Called while no search runs (the console does so after Reset map), it takes the marks
        of the last search off the console: target, waypoint, failed points, prediction."""
        if not self.running:
            self.step, self.last, self.plan_ref, self.home = 0, {}, None, None
            self.planner.reset_failures()
            self.set_phase("idle")
            res.success, res.message = True, "Cleared the marks of the last search"
            return res
        with self.ctl:
            self.running = False
            self.cancel_nav()
            self.nav_done.set()
            self.set_phase("idle")
        res.success, res.message = True, "Search stopped"
        return res

    def set_phase(self, ph):
        self.phase = ph
        self.publish_state()

    def current(self, rid):
        """Whether the step that began in run rid still belongs to the running search."""
        return self.running and rid == self.run_id

    def advance(self, rid, ph, stage=None):
        """Go to phase ph (and pipeline stage), unless the search was stopped or started again since the step began
        (run rid)."""
        with self.ctl:
            if self.current(rid):
                self.set_phase(ph)
                if stage is not None:
                    self.set_stage(stage)

    def finish(self, rid, ph="done", error=None):
        """End the search of run rid (phase done, or idle with the error for the console)."""
        with self.ctl:
            if self.current(rid):
                if error is not None:
                    self.last["error"] = error
                self.running = False
                self.set_phase(ph)

    def loop(self):
        """Search thread: runs the step of the current phase (listen, plan, move) while a search is running. Each step
        carries the run_id it began in, so that a stop or a new start in the meantime drops its result."""
        while rclpy.ok():
            with self.ctl:
                running, ph, rid = self.running, self.phase, self.run_id
            if not running:
                time.sleep(0.2)
                continue
            try:
                if ph == "listen":
                    self.do_listen(rid)
                elif ph == "plan":
                    self.do_plan(rid)
                elif ph == "move":
                    self.do_move(rid)
            except Exception as e:                        # keep the node alive; report on the console
                self.get_logger().error("search step failed: %r" % (e,))
                self.finish(rid, "idle", error=repr(e))

    def do_listen(self, rid):
        """Stand still and listen, then hand what was heard to the planner and go to plan (or to home_next)."""
        with self.lock:
            self.spectra, self.early = [], []
            self.raw = []                                  # only what is heard while standing at this stop
        t0 = time.monotonic()
        self.set_stage("listen")
        gs = self.planner.method in ("gs", "cpost")        # both listen through the acoustic model
        listen_s = self.listen_gs_s if gs else self.listen_s
        t_pub = 0.0
        while self.running and time.monotonic() - t0 < listen_s:
            time.sleep(0.05)
            if time.monotonic() - t_pub >= 0.25:           # the console gets the progress four times a second
                t_pub = time.monotonic()
                with self.lock:
                    self.last["listen"] = [round(time.monotonic() - t0, 1), listen_s, len(self.spectra)]
                self.publish_state()
        with self.lock:
            spectra, early = list(self.spectra), list(self.early)
        if not self.current(rid):
            return
        p = self.pose()
        if p is None:
            self.last["note"] = "No pose: listening again"
            return
        self.listen_xy = (p[0], p[1])
        cell = self.planner.cell(p[0], p[1])
        if gs:
            ok = self.hear_gs(p, cell, rid)
            if ok is None:                                # stopped or started again during the request
                return
            if not ok:
                self.n_deaf += 1
                if self.n_deaf >= MAX_DEAF:
                    self.finish(rid, "idle", error="%s (%d listens in a row)" % (self.last.get("note"), self.n_deaf))
                return                                    # phase stays listen: the robot listens again
            self.n_deaf = 0
            if self.home is not None:                     # approaching after the declared arrival: no new decision
                self.home_next(rid)
                return
            self.advance(rid, "plan")
            return
        if len(spectra) >= self.min_active and self.planner.inside(cell):
            hf = Planner.histogram(np.mean(spectra, 0), p[2])                   # whole response (sim: 16 frames)
            # first arrival (sim: one onset-gated frame): mean over the onsets heard at this stop; a source
            # without onsets during the listen (continuous sound) leaves only the whole-response channel
            he = Planner.histogram(np.mean(early, 0), p[2]) if early else hf
            self.planner.add_observation(cell, he, hf)
            self.last["heard"] = round(float(np.degrees(peak_dir(he))) % 360, 1)     # map-frame direction
            self.last["heard_full"] = round(float(np.degrees(peak_dir(hf))) % 360, 1)
            self.last["n_onsets"] = len(early)
        else:
            self.last["heard"] = self.last["heard_full"] = None                         # no sound while stopped
            self.last["n_onsets"] = len(early)
        self.last["n_obs"] = len(self.planner.obs_dirs)
        self.advance(rid, "plan")

    def grid_now(self, m):
        """Observed free / occupied cells of the model grid (N x N bool, row 0 = lowest y) from the map message m."""
        i = m.info
        of, oo = self.planner.grid_from_map(m.data, i.width, i.height, i.resolution, i.origin.position.x,
                                            i.origin.position.y)
        if self.fill_gap > 1:
            # Strips of unobserved cells narrower than fill_gap_m between observed free cells count as free: the posts
            # across the LiDAR scan plane leave unobserved wedges at the robot whose edges would be nearest frontiers.
            closed = ndimage.binary_closing(of, structure=np.ones((self.fill_gap, self.fill_gap), bool))
            of = of | (closed & ~oo)
        return of, oo

    def decide_now(self, rid, move=None):
        """One decision from the current SLAM map and pose (console bookkeeping included); None without them, or when
        the search was stopped or started again during the decision (rid: run_id of the step)."""
        move = self.move if move is None else move
        p = self.pose()
        with self.lock:
            m = self.map_msg
        if p is None or m is None or not self.current(rid):
            return None
        # the console shows the progress of the current run only
        stage = lambda s: self.current(rid) and self.set_stage(s)
        progress = lambda i, n: self.current(rid) and self.on_ddim(i, n)
        stage("grid")
        tg = time.perf_counter()
        of, oo = self.grid_now(m)
        cell = self.planner.cell(p[0], p[1])
        follow = self.recenter_margin if self.planner.method in ("gs", "cpost") else 0
        if not self.planner.inside(cell) or self.planner.near_edge(cell, follow):
            self.planner.recenter(p[0], p[1])              # the 25.6 m window moves onto the robot
            of, oo = self.grid_now(m)
            cell = self.planner.cell(p[0], p[1])
        grid_ms = round((time.perf_counter() - tg) * 1000)
        t0 = time.monotonic()
        out = self.planner.decide(of, oo, cell, progress=progress, stage=stage, move=move)
        plan_s = round(time.monotonic() - t0, 2)
        smp = out.get("samples")
        if smp is not None:                               # mean predicted free space of unknown cells, for the console
            unknown = ~of & ~oo
            pf = np.where(unknown, (smp[:, 0] < 0).mean(0), 0.0)
            # every hypothesis for the presentation screen, as bits (row 0 = bottom, most significant bit first):
            # the observed cells once, the generated free cells of the unknown region per hypothesis
            b64 = lambda a: base64.b64encode(np.packbits(a.reshape(-1)).tobytes()).decode()
            pred = base64.b64encode((pf * 255).astype(np.uint8).tobytes()).decode()
            hyp = {"k": int(len(smp)), "of": b64(of), "oo": b64(oo), "free": b64((smp[:, 0] < 0) & unknown[None])}
        with self.ctl:                                    # the decision belongs to run rid only
            if not self.current(rid):
                return None
            self.last["timing"] = dict(grid_ms=grid_ms, **out.get("timing", {}))
            self.last["ddim"] = None
            self.last["grid_cells"] = [int(of.sum()), int(oo.sum())]
            self.last.update(plan_s=plan_s, info=out["info"], target=out.get("target_xy"),
                             waypoint=out.get("waypoint_xy"))
            self.last["goals_xy"] = [None if g is None else self.planner.xy(g) for g in out["info"].get("goals", [])]
            if smp is not None:
                self.last["pred"], self.last["hyp"] = pred, hyp
                self.last["pred_id"] = time.time()      # changes only when a new prediction exists
            self.last["grid"] = {"origin": self.planner.origin, "n": N, "cell": CELL}
            self.plan_ref = None
            if "waypoint" in out:
                self.plan_ref = dict(known=of | oo, target=out["target"], wp=out["waypoint"], path=out["path"],
                                     origin=self.planner.origin)
        return out

    def do_plan(self, rid):
        """One decision at a listening point; ends the search when there is no waypoint or max_steps is reached."""
        out = self.decide_now(rid)
        if not self.current(rid):                         # stopped (or stopped and started again) meanwhile
            return
        if out is None:
            time.sleep(0.5)
            return
        self.step += 1
        self.last["step"] = self.step
        if "waypoint_xy" not in out or self.step >= self.max_steps:
            self.last["note"] = "Search ended: " + out["info"].get("reason", "step limit")
            if out["info"].get("arrived") and self.final_standoff >= 0:
                self.home = dict(n=0, miss=0, prev=None)   # drive up to the source before ending
                self.home_next(rid)
                return
            self.finish(rid)
            return
        self.advance(rid, "move", stage="move")

    def home_next(self, rid):
        """Approach after the declared arrival (final_standoff_m >= 0); the posterior peak can be off by up to
        arrive_radius_m, so the robot follows what it hears: it moves home_step_m towards the direction heard at this
        stop and listens again, until an occupied cell lies final_standoff_m ahead in that direction, the direction
        turns by more than 90 deg (it drove past), the target is not heard twice, or home_max moves were made."""
        h, p = self.home, self.pose()
        with self.lock:
            m = self.map_msg
        heard = self.last.get("heard")
        why = None
        if p is None or m is None:
            why = "no pose or map"
        elif heard is None:
            h["miss"] += 1
            if h["miss"] >= 2 or h["prev"] is None:
                why = "target sound not heard"
            heard = h["prev"]
        else:
            h["miss"] = 0
            if h["prev"] is not None and abs((heard - h["prev"] + 180) % 360 - 180) > 90:
                why = "drove past the source (direction flipped)"
        if why is None and h["n"] >= self.home_max:
            why = "approach limit"
        if why is None:
            of, oo = self.grid_now(m)
            ahead = self.home_step + self.final_standoff + 0.4
            free = ahead
            for da in (-15, 0, 15):                        # the nearest occupied cell within 15 deg of the direction
                a = math.radians(heard + da)
                for k in range(1, int(ahead / (CELL / 2)) + 1):
                    r = k * CELL / 2
                    c = self.planner.cell(p[0] + r * math.cos(a), p[1] + r * math.sin(a))
                    if not self.planner.inside(c) or oo[c]:
                        free = min(free, r)
                        break
            go = min(self.home_step, free - self.final_standoff)
            if go < 0.15:
                why = "stopped in front of the source" if free < ahead else "cannot get closer"
        if why is not None:
            self.home = None
            self.last["note"] = "Search ended: arrived at the source; " + why
            self.finish(rid)
            return
        a = math.radians(heard)
        h["n"], h["prev"] = h["n"] + 1, heard
        reach = free if free < ahead else go
        self.last["note"] = "Arrival declared; approach %d toward the source" % h["n"]
        self.last["target"] = (p[0] + reach * math.cos(a), p[1] + reach * math.sin(a))
        self.last["waypoint"] = (p[0] + go * math.cos(a), p[1] + go * math.sin(a))
        self.plan_ref = None
        self.advance(rid, "move", stage="move")

    def do_move(self, rid):
        """Drive to the waypoint with Nav2, deciding again on the way (replan_check); record failures."""
        wp = self.last.get("waypoint")
        if not self.current(rid):
            return
        if wp is None:                                    # no move without a waypoint: end instead of looping here
            self.finish(rid, "idle", error="move without a waypoint")
            return
        self.send_nav(*wp, rid=rid)
        t_goal = t_rep = time.monotonic()
        n_rep, status = 0, None
        while self.current(rid):
            if self.nav_done.wait(timeout=0.5):
                status = self.nav_status
                break
            now = time.monotonic()
            if now - t_goal > self.nav_timeout:
                self.cancel_nav()
                status = "timeout"
                break
            if self.replan and self.home is None and n_rep < self.replan_max and now - t_rep >= self.replan_min_s:
                r = self.replan_check(rid)
                if r is not None:
                    t_rep, n_rep = time.monotonic(), n_rep + 1
                    self.n_replans += 1
                    self.last["n_replans"] = self.n_replans
                    if r == "done":
                        status = "done"
                        break
                    if r == "goal":
                        t_goal = t_rep
        if not self.current(rid):
            return
        if self.home is not None:                         # the approach after the declared arrival
            if status != "succeeded":
                self.home = None
                self.last["nav"] = "Could not reach the source (%s)" % status
                self.last["note"] = "Search ended: arrived at the source; cannot get closer"
                self.finish(rid)
                return
            self.last["nav"] = "Arrived"
            self.advance(rid, "listen")                   # listen again where it stopped, then home_next
            return
        if status == "done":                              # nothing left to explore after deciding again
            self.finish(rid)
            return
        if status == "succeeded":
            self.last["nav"] = "Arrived"
        elif status == "canceled":
            self.last["nav"] = "Canceled"
        else:                                             # aborted, rejected or timed out: remember where
            retried = bool(self.last.get("info", {}).get("blocks_ignored"))
            self.record_failure(status)
            if retried:                                   # this was already the second try of the only way left
                self.last["note"] = "Search ended: all remaining paths blocked"
                self.finish(rid)
                return
        self.advance(rid, "listen")

    def replan_check(self, rid):
        """While moving: when the map seen since the decision makes it stale (core.map_change), decide again from
        the current pose with the sounds heard so far, and replace the Nav2 goal if the waypoint moved by more than
        0.5 m. Returns None (no new decision), "same", "goal" (new goal sent) or "done" (nothing left)."""
        ref = self.plan_ref
        p = self.pose()
        with self.lock:
            m = self.map_msg
        if ref is None or p is None or m is None or self.listen_xy is None or ref["origin"] != self.planner.origin:
            return None
        left = int(round(self.move - math.hypot(p[0] - self.listen_xy[0], p[1] - self.listen_xy[1]) / CELL))
        if left < 4:                                      # within 0.8 m of the next listening point anyway
            return None
        of, oo = self.grid_now(m)
        reason = map_change(ref["known"], of, oo, ref["target"], ref["wp"], self.replan_new_cells)
        if reason is None:
            return None
        old_wp = self.last["waypoint"]
        self.last["replan"] = reason
        self.get_logger().info("deciding again while moving: %s" % reason)
        out = self.decide_now(rid, move=left)
        if out is None or not self.current(rid):
            return None
        self.set_stage("move")
        if "waypoint_xy" not in out:
            self.cancel_nav()
            self.last["note"] = "Search ended: " + out["info"].get("reason", "")
            return "done"
        nw = out["waypoint_xy"]
        if self.nav_done.is_set() or math.hypot(nw[0] - old_wp[0], nw[1] - old_wp[1]) <= 0.5:
            # the goal finished during the decision, or the waypoint barely moved: keep the current goal
            self.last["waypoint"] = old_wp
            if self.plan_ref is not None:
                self.plan_ref["wp"] = self.planner.cell(*old_wp)
            self.last["nav"] = "Replanned: %s (goal kept)" % reason
            self.publish_state()
            return "same"
        self.cancel_nav()
        self.send_nav(*nw, rid=rid)
        self.last["nav"] = "Replanned: %s (new goal)" % reason
        self.publish_state()
        return "goal"

    def record_failure(self, status):
        """Remember the waypoint, and the point 0.6 m ahead of the robot on the planned path if the robot stopped
        more than 1 m short of the waypoint (where it could not pass); later decisions avoid both."""
        wx, wy = self.last["waypoint"]
        self.planner.add_failure(wx, wy)
        p, ref = self.pose(), self.plan_ref
        if p is not None and ref is not None and ref["origin"] == self.planner.origin and \
                math.hypot(p[0] - wx, p[1] - wy) > 1.0:
            path = ref["path"]
            k = self.planner.cell(p[0], p[1])
            j = int(np.argmin([(c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 for c in path]))
            ahead = path[min(j + 3, len(path) - 1)]
            self.planner.add_failure(*self.planner.xy(ahead))
        self.last["failed_xy"] = [list(q) for q in self.planner.failed]
        self.last["nav"] = "Failed (%s): replanning around that point" % {"aborted": "Nav2 aborted", "rejected": "goal rejected",
                                                             "timeout": "timed out"}.get(status, status)

    def send_nav(self, wx, wy, rid):
        """Send a Nav2 goal at map-frame (wx, wy) m, heading along the line from the robot to the goal (nothing is
        sent once the search of run rid has been stopped or started again)."""
        p = self.pose() or (wx, wy, 0.0)
        goal = self.NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(wx), float(wy)
        yaw = math.atan2(wy - p[1], wx - p[0])
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        with self.ctl:
            if not self.current(rid):
                return
            self.goal_seq += 1
            seq = self.goal_seq
            self.nav_status = None
            self.nav_done.clear()
            fut = self.nav.send_goal_async(goal)
        fut.add_done_callback(lambda f, s=seq: self.on_accept(f, s))

    def cancel_nav(self):
        """Cancel the current goal; its late callbacks are ignored (goal_seq moves on)."""
        with self.ctl:
            self.goal_seq += 1
            h, self.goal_handle = self.goal_handle, None
        if h is not None:
            h.cancel_goal_async()

    def on_accept(self, fut, seq):
        """Nav2 accepted or rejected goal seq; a goal replaced in the meantime is canceled. The check of seq and the
        update hold ctl, so that send_nav / cancel_nav cannot replace the goal in between."""
        h = fut.result()
        with self.ctl:
            if seq != self.goal_seq:                      # replaced or canceled before it was accepted
                if h.accepted:
                    h.cancel_goal_async()
                return
            if not h.accepted:
                self.nav_status = "rejected"
                self.nav_done.set()
                return
            self.goal_handle = h
        h.get_result_async().add_done_callback(lambda f, s=seq: self.on_result(f, s))

    def on_result(self, fut, seq):
        """Result of goal seq -> nav_status (succeeded, canceled, or aborted for any other status)."""
        from action_msgs.msg import GoalStatus
        st = fut.result().status
        with self.ctl:
            if seq != self.goal_seq:
                return
            self.nav_status = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_CANCELED: "canceled"}.get(
                st, "aborted")
            self.goal_handle = None
            self.nav_done.set()

    def set_stage(self, name):
        """Current pipeline stage (listen, grid, generate, weight, move) with its start time, for the console."""
        with self.lock:
            self.last["stage"] = name
            self.last["stage_t"] = time.time()
        self.publish_state()

    def on_ddim(self, i, n):
        """Progress of the map sampling (DDIM step i of n), for the console."""
        self.last["ddim"] = [i, n]
        self.publish_state()

    def publish_state(self):
        """Publish the console state (self.last plus phase, step, method) on /search/state as JSON."""
        s = dict(self.last, phase=self.phase, running=self.running, step=self.step, t=time.time(),
                 method=self.planner.method)
        self.pub_state.publish(String(data=json.dumps(s, default=float)))


def main():
    rclpy.init()
    node = Search()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
