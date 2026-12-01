"""One search decision on the robot, as in the simulation (eval_search_gs.py). Used by search_node.

Decision with the method in use (cpost, the default of search_node; see Planner for all methods):
  SLAM map (OccupancyGrid) -> model grid (grid_from_map: N x N cells of 0.2 m, centered on the robot at the search
  start by anchor, moved with it by recenter) -> map completion U-Net (unet.sample_maps) -> `samples` map hypotheses
  -> weighted by the reports of the acoustic model (add_heard) -> source posterior -> frontier of least expected
  travel, a target in known space, or arrival (posterior.choose_frontier_cpost) -> waypoint `move` cells (3 m) along
  the known path (core.waypoint).
Robot additions (not in the simulation): cells near failed goals are removed from every path (add_failure,
fail_radius; 0 = as simulated) unless nothing else is left (info["blocks_ignored"]), and the waypoint can be nearer
than 3 m when search_node decides again on the way.
"""
import math

import numpy as np

from . import core, posterior
from .core import CELL, K_BINS, N


class Planner:
    """Grid window, observations and decision of one search. Methods (as named in the simulation):

      cpost     IN USE (default of search_node and of search.launch.py). The reports of the acoustic model as
                evidence, nothing about the source is learned: for every map hypothesis the posterior of the source
                over all cells is computed from the reported directions and from where nothing was heard
                (posterior.choose_frontier_cpost, eval_search_gs.py `cpost`). Hypotheses: samples of the map
                completion model without sound (train_map.py, checkpoint kind "map", e.g. models/map_diff.pt; U-Net
                input = noisy map + observed free + observed occupied); without a model one hypothesis in which every
                cell not seen as occupied is free (`upost`). Needs obs_model. Observations come in through add_heard.
    Older variants, kept for comparison (observations through add_observation unless noted):
      post      generative:post, map hypotheses weighted by their evidence under the heard directions, the source
                integrated out over all cells (posterior.choose_frontier_post). Works with the map completion model
                and with the earlier "fan" model (its source channel is ignored)
      pfw       generative:pfw, map hypotheses of the "fan" model weighted by the heard directions at one source
                point each (core.choose_frontier)
      pf        generative:pf, the same hypotheses with equal weights
      doa       bearing-following rule: frontier best aligned with the latest early-arrival histogram
      frontier  nearest frontier (no sound)
      gs        generator conditioned on what was heard (sim/model_gs.py, checkpoint with 7 input channels): the
                reported directions are laid on the SLAM map as evidence, the generator draws map and source
                together, the frontier of least expected travel to the drawn sources is chosen (eval_search_gs.py).
                Observations come in through add_heard
    The constructor's own default method (pfw) is what the offline scripts get when they pass none.
    """
    METHODS = ("post", "pfw", "pf", "doa", "frontier", "gs", "cpost")

    def __init__(self, model_path=None, device=None, samples=8, steps=20, method="pfw", obs_model=None, outliers=0.05):
        assert method in self.METHODS, method
        self.om = posterior.ObsModel(obs_model, outliers) if obs_model else None      # cpost: behavior of the acoustic model
        self.sight = False                 # cpost: the source is recognized once its cell is seen (as simulated); the
        #                                    robot has no such recognition, so it approaches and declares arrival itself
        # the rule of that declaration: chosen on validation maps (1 m, 0.8)
        self.arr, self.arr_r, self.arr_p = "mass", posterior.REACH, 0.8
        self.samples, self.steps, self.method = samples, steps, method
        self.net, self.device = None, "cpu"
        self.cur_he = None                 # latest early-arrival histogram (doa rule)
        # "map": map completion without sound (in use); "fan": earlier model (5 condition channels, core.condition);
        # "gs": generator conditioned on what was heard
        self.kind = None
        self.rng = np.random.default_rng(0)        # goal draws of the post and cpost decisions
        if model_path:
            import torch
            from .unet import UNet
            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            ck = torch.load(model_path, map_location=self.device, weights_only=False)
            assert ck.get("mode") == "diff", "the search uses the generative (diffusion) model"
            self.kind = "map" if ck.get("kind") == "map" else "fan"
            cin = next(v.shape[1] for v in ck["ema"].values() if v.ndim == 4)       # channels of the first convolution
            # gs: 2 outputs + 5 condition channels. The "fan" model (UNet() default, TGT_CH + COND_CH = 7 inputs) has
            # 7 input channels too, so this test also labels a fan checkpoint "gs".
            if cin == 7:
                self.kind = "gs"
            net = (UNet(cin=7, cout=2) if self.kind == "gs" else UNet(cin=3, cout=1) if self.kind == "map" else UNet()).to(
                self.device).to(memory_format=torch.channels_last)
            net.load_state_dict(ck["ema"])
            self.net = net.eval()
        self.origin = None                 # map-frame coordinates of the grid corner (x, y) of cell (0, 0)
        self.fans, self.obs_dirs = [], []
        # gs: raw observations (y, x, direction) and listening points; cpost reads only whether heard_other is non-empty
        self.heard, self.heard_other, self.stops = [], [], []
        self.reports = []                  # cpost: one entry per listen ((y, x), +1 / -1, direction or None), in order
        self.failed = []                   # map-frame points where the robot could not pass (robot addition)
        self.fail_radius = 0.5             # meters blocked around each of them (0: as simulated)

    # ---- grid <-> map frame ---------------------------------------------------------------------------------
    def anchor(self, x, y):
        """Center the grid on the robot (called at the search start)."""
        self.origin = (x - N * CELL / 2, y - N * CELL / 2)
        self.fans, self.obs_dirs = [], []
        self.heard, self.heard_other, self.stops = [], [], []
        self.reports = []
        self.cur_he = None
        self.rng = np.random.default_rng(0)

    def recenter(self, x, y):
        """Move the grid window onto the robot during a search (by whole cells). The listening points and the reports
        of the acoustic model move with it (those outside the new window are dropped); the direction histograms of the
        earlier methods restart, as they did."""
        dx = int(round((x - N * CELL / 2 - self.origin[0]) / CELL))
        dy = int(round((y - N * CELL / 2 - self.origin[1]) / CELL))
        self.origin = (self.origin[0] + dx * CELL, self.origin[1] + dy * CELL)
        ok = lambda r, c: 0 <= r < N and 0 <= c < N
        self.stops = [((c[0] - dy, c[1] - dx), h) for c, h in self.stops if ok(c[0] - dy, c[1] - dx)]
        self.heard = [(o[0] - dy, o[1] - dx, o[2]) for o in self.heard if ok(o[0] - dy, o[1] - dx)]
        self.heard_other = [(o[0] - dy, o[1] - dx, o[2]) for o in self.heard_other if ok(o[0] - dy, o[1] - dx)]
        self.reports = [((c[0] - dy, c[1] - dx), h, th) for c, h, th in self.reports if ok(c[0] - dy, c[1] - dx)]
        self.fans, self.obs_dirs, self.cur_he = [], [], None

    def near_edge(self, c, margin):
        """The cell is closer than margin cells to the border of the window (or outside)."""
        return min(c[0], c[1], N - 1 - c[0], N - 1 - c[1]) < margin

    def cell(self, x, y):
        """Map-frame point (m) -> grid cell (row, col); row grows with y, col with x."""
        return int(math.floor((y - self.origin[1]) / CELL)), int(math.floor((x - self.origin[0]) / CELL))

    def xy(self, c):
        """Grid cell (row, col) -> map-frame point (m) of its center."""
        return self.origin[0] + (c[1] + 0.5) * CELL, self.origin[1] + (c[0] + 0.5) * CELL

    def inside(self, c):
        return 0 <= c[0] < N and 0 <= c[1] < N

    def usable(self, method):
        """None if the loaded model can run the method, otherwise the reason (for the console)."""
        if method in ("post", "pfw", "pf") and self.net is None:
            return "Prediction model not loaded (model parameter)"
        if method == "gs":
            return None if self.kind == "gs" else "The gs method needs a sound-conditioned generative model (gs_*.pt)"
        if method == "cpost":
            return None if self.om is not None else "The cpost method needs the acoustic model error table (obs_model parameter)"
        if method in ("post", "pfw", "pf") and self.kind == "gs":
            return "This model runs the gs method only"
        if method in ("pfw", "pf") and self.kind == "map":
            return "This model is a map completion model without sound input: post method only"
        return None

    # ---- failed goals (robot addition) ---------------------------------------------------------------------------
    def add_failure(self, x, y):
        """Remember a map-frame point the robot could not reach or pass; kept for the whole search (also when the
        grid is re-centered), cleared by reset_failures at the next start."""
        if all(math.hypot(x - fx, y - fy) > CELL for fx, fy in self.failed):       # one entry per place
            self.failed.append((float(x), float(y)))

    def reset_failures(self):
        """Forget the failed points (at the start of a search, or when the console clears the last one)."""
        self.failed = []

    def blocked(self):
        """N x N mask of the cells within fail_radius of a failed point, or None when there is none."""
        if not self.failed or self.fail_radius <= 0:
            return None
        cells = [c for c in (self.cell(x, y) for x, y in self.failed) if self.inside(c)]
        return core.disk_mask(cells, self.fail_radius / CELL) if cells else None

    def grid_from_map(self, data, width, height, res, mox, moy):
        """Observed free / occupied cells of the model grid from an OccupancyGrid (row 0 = map bottom, as the grid).
        A 0.2 m cell is occupied if any of its map cells is occupied, free if at least half are free."""
        k = max(1, int(round(CELL / res)))
        m = np.asarray(data, np.int16).reshape(height, width)
        sub = (np.arange(k) + 0.5) * CELL / k
        ys = self.origin[1] + np.arange(N)[:, None] * CELL + sub[None, :]          # N x k
        xs = self.origin[0] + np.arange(N)[:, None] * CELL + sub[None, :]
        iy = np.floor((ys - moy) / res).astype(int)
        ix = np.floor((xs - mox) / res).astype(int)
        oky, okx = (iy >= 0) & (iy < height), (ix >= 0) & (ix < width)
        v = m[np.clip(iy, 0, height - 1)[:, :, None, None], np.clip(ix, 0, width - 1)[None, None, :, :]]
        v = v.transpose(0, 2, 1, 3)                                                    # N, N, k, k
        valid = oky[:, None, :, None] & okx[None, :, None, :]
        v = np.where(valid, v, -1)
        occ = (v >= 65).any(axis=(2, 3))
        free = ((v >= 0) & (v <= 25)).sum(axis=(2, 3)) >= (k * k + 1) // 2
        return free & ~occ, occ

    # ---- heard directions --------------------------------------------------------------------------------------
    @staticmethod
    def histogram(spectrum, robot_yaw):
        """360-value robot-frame direction spectrum (index = degrees, 0 = front, counter-clockwise) -> K_BINS-bin
        histogram in the map frame (bin k centered on (k + 0.5) * 15 deg), min-max normalized like the simulation."""
        s = np.asarray(spectrum, float)
        n = len(s)
        centers = (np.arange(K_BINS) + 0.5) * 2 * np.pi / K_BINS - robot_yaw          # map angle -> robot angle
        f = (centers % (2 * np.pi)) / (2 * np.pi) * n
        i0 = np.floor(f).astype(int)
        w = f - i0
        h = s[i0 % n] * (1 - w) + s[(i0 + 1) % n] * w
        return ((h - h.min()) / max(h.max() - h.min(), 1e-12)).astype(np.float32)

    def add_observation(self, cell, hist_early, hist_full):
        """Older methods (post, pfw, pf, doa): the early-arrival and whole-response histograms (map frame, K_BINS bins)
        heard at a listening cell; the last FAN_WINDOW stops are kept as fans and peak directions."""
        y, x = cell
        self.fans = (self.fans + [(core.fan(hist_early, y, x), core.fan(hist_full, y, x))])[-core.FAN_WINDOW:]
        self.obs_dirs = (self.obs_dirs + [(y, x, float(core.peak_dir(hist_early)))])[-core.FAN_WINDOW:]
        self.cur_he = hist_early

    def add_heard(self, cell, target_dir, other_dirs=()):
        """cpost and gs: what the acoustic model reported at a listening point. target_dir: map-frame direction (rad) of
        the target sound or None (listened and not heard); other_dirs: directions of other sounds. The last
        core.MAX_STOPS listens are kept (reports for cpost; stops, heard, heard_other for gs)."""
        y, x = cell
        self.reports = (self.reports + [((y, x), 1 if target_dir is not None else -1,
                                         None if target_dir is None else float(target_dir))])[-core.MAX_STOPS:]
        self.stops = (self.stops + [((y, x), 1 if target_dir is not None else -1)])[-core.MAX_STOPS:]
        keep = set(c for c, _ in self.stops)
        if target_dir is not None:
            self.heard.append((y, x, float(target_dir)))
        self.heard_other += [(y, x, float(d)) for d in other_dirs]
        self.heard = [o for o in self.heard if (o[0], o[1]) in keep]
        self.heard_other = [o for o in self.heard_other if (o[0], o[1]) in keep]

    # ---- decision ------------------------------------------------------------------------------------------------
    def samples_for(self, of, oo, cell, progress=None):
        """Map hypotheses of the loaded model as [S, C, N, N] in [-1, 1] (channel 0 occupancy, < 0 = free; "fan" and
        "gs" also channel 1 = source field), None without a model. progress(i, n) is called after each DDIM step."""
        if self.net is None:
            return None
        torch = self.torch
        if self.kind == "gs":              # the heard directions are part of the condition
            from .unet import sample_gs
            cond = torch.from_numpy(core.condition_gs(of, oo, self.heard, self.heard_other, self.stops)[None]).to(self.device)
            x0 = sample_gs(self.net, cond, n_samples=self.samples, steps=self.steps, progress=progress)[0]
        elif self.kind == "map":           # in use: SLAM map only; the sound weights the samples afterwards
            from .unet import sample_maps
            cond = torch.from_numpy(np.stack([of, oo]).astype(np.float32)[None]).to(self.device)
            x0 = sample_maps(self.net, cond, n_samples=self.samples, steps=self.steps, progress=progress)[0][:, None]
        else:                              # "fan": the direction fans are part of the condition
            from .unet import ddim_sample
            cond = torch.from_numpy(core.condition(of, oo, self.fans, cell)[None]).to(self.device)
            x0 = ddim_sample(self.net, cond, n_samples=self.samples, steps=self.steps, progress=progress)[0]
        if self.device == "cuda":
            torch.cuda.synchronize()
        return x0.float().cpu().numpy()                                                # S, 1 or 2, N, N

    def decide(self, of, oo, cell, progress=None, stage=None, move=core.MOVE):
        """Returns dict: target / waypoint cells and map coordinates, path, info (weights, hypothesis sources, reason
        when no target), samples, mass (cpost: source posterior [N, N]), timing (ms per stage).
        stage(name) is called when a stage starts (console pipeline view).
        move: cells from the robot to the waypoint along the path (3 m; less when deciding again on the way, so
        that the next listening point stays about 3 m after the previous one). Cells near failed goals are
        removed from every path (blocked)."""
        import time
        t0 = time.perf_counter()
        if stage:
            stage("generate")
        gen = self.method in ("post", "pfw", "pf", "gs") or (self.method == "cpost" and self.kind == "map")
        smp = self.samples_for(of, oo, cell, progress) if gen else None
        if gen and smp is None:
            raise RuntimeError("method %s needs the map prediction model" % self.method)
        t1 = time.perf_counter()
        if stage:
            stage("weight")
        def choose(blocked):
            if self.method == "post":
                return posterior.choose_frontier_post(of, oo, cell, self.obs_dirs, smp[:, 0] < 0, self.rng,
                                                      blocked=blocked)
            if self.method == "doa":
                return core.choose_frontier_doa(of, oo, cell, self.cur_he, blocked)
            if self.method == "gs":
                return core.choose_frontier(of, oo, cell, [], smp, False, blocked, source_anywhere=True)
            if self.method == "cpost":                    # in use; smp None (no model): `upost`
                return posterior.choose_frontier_cpost(of, oo, cell, self.reports, bool(self.heard_other),
                                                       None if smp is None else smp[:, 0] < 0, self.rng, self.om,
                                                       blocked=blocked, sight=self.sight, arr=self.arr,
                                                       arr_r=self.arr_r, arr_p=self.arr_p)
            # pfw (weighted), pf (equal weights); frontier: smp None -> nearest frontier
            return core.choose_frontier(of, oo, cell, self.obs_dirs, smp, self.method == "pfw", blocked)

        blocked = self.blocked()
        target, d, info = choose(blocked)
        if target is None and blocked is not None:        # nothing left without the failed places: try them again
            target, d, info = choose(None)
            info["blocks_ignored"] = True
        t2 = time.perf_counter()
        info["n_blocked"] = 0 if blocked is None else int(blocked.sum())
        mass = info.pop("mass", None)                      # cpost: posterior of the source [N, N] (not for JSON)
        out = dict(info=info, samples=smp, mass=mass, timing={"generate_ms": round((t1 - t0) * 1000), "weight_ms": round((t2 - t1) * 1000)})
        if target is None:
            return out
        wp, path = core.waypoint(d, target, move)
        out.update(target=target, waypoint=wp, path=path, target_xy=self.xy(target), waypoint_xy=self.xy(wp))
        return out
