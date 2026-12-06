#!/usr/bin/env python3
"""Black level and lens shading of the OV5647 from raw frames, printed in the form of ov5647.yaml.

black: lens fully covered. shading: a uniform, evenly lit white field filling the view, not saturated; per channel,
the gain that brings every grid cell up to the brightest one. The camera node must be stopped first.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

# sensor_mode: width, height, bytes per line (0 = width * 2); see ov5647_camera_node.cpp
MODES = {0: (2592, 1944, 0), 1: (1920, 1080, 0), 2: (1296, 972, 2624), 3: (640, 480, 0),
         4: (1280, 720, 0)}
PATTERN = "bggr"


def capture(device, mode, frames, exposure, gain):
    """Capture `frames` RAW10 frames with v4l2-ctl (6 skipped first) into a temporary file; returns its path."""
    w, h, bpl = MODES[mode]
    fmt = "width=%d,height=%d,pixelformat=BG10" % (w, h) + (",bytesperline=%d" % bpl if bpl else "")
    path = os.path.join(tempfile.mkdtemp(prefix="ov5647_"), "frames.raw")
    subprocess.run(["v4l2-ctl", "-d", device, "--set-ctrl=sensor_mode=%d" % mode,
                    "--set-fmt-video=" + fmt], check=True)
    subprocess.run(["v4l2-ctl", "-d", device, "--set-ctrl=exposure=%d,gain=%d" % (exposure, gain),
                    "--stream-mmap=4", "--stream-skip=6", "--stream-count=%d" % frames,
                    "--stream-to=" + path], check=True)
    return path


def load(path, mode, frames):
    """Frames as an (n, h, w) uint16 array; the stride follows from the file size."""
    w, h, _ = MODES[mode]
    data = np.fromfile(path, dtype="<u2")
    n = frames or 1
    if data.size % (n * h):
        sys.exit("%s: %d samples do not split into %d frames of %d rows" % (path, data.size, n, h))
    stride = data.size // (n * h)
    if stride < w:
        sys.exit("%s: rows of %d samples are shorter than the width %d" % (path, stride, w))
    return data.reshape(n, h, stride)[:, :, :w]


def planes(frames):
    """Mean frame split into its four Bayer sites, keyed by the color letter (g twice)."""
    mean = frames.astype(np.float64).mean(axis=0)
    out = {}
    for i, c in enumerate(PATTERN):
        out.setdefault(c, []).append(mean[i // 2::2, i % 2::2])
    return {c: np.mean(p, axis=0) for c, p in out.items()}


def cmd_black(frames):
    """Print each channel's mean and spread, and the black level: the mean of the r, g and b means."""
    p = planes(frames)
    for c in "rgb":
        print("# %s: mean %.1f, std %.1f" % (c, p[c].mean(), p[c].std()))
    level = np.mean([p[c].mean() for c in "rgb"])
    print("black_level: %d" % round(level))


def cmd_shading(frames, black, grid_w, grid_h):
    """Print the lens_shading block: per channel, max cell mean / cell mean on a grid_w x grid_h grid, row-major.
    Exits when the center green is outside 20..85 % of the range above black."""
    p = planes(frames)
    full = 65535.0 - black
    center = p["g"][p["g"].shape[0] // 3: 2 * p["g"].shape[0] // 3,
                    p["g"].shape[1] // 3: 2 * p["g"].shape[1] // 3].mean() - black
    print("# center green at %.0f %% of the range above black" % (100 * center / full))
    if not 0.2 * full < center < 0.85 * full:
        sys.exit("the white field should sit between 20 and 85 % of the range: change --exposure")
    tables = {}
    for c in "rgb":
        a = np.clip(p[c] - black, 1.0, None)
        h, w = a.shape
        cells = np.empty((grid_h, grid_w))
        for j in range(grid_h):
            for i in range(grid_w):
                cells[j, i] = a[j * h // grid_h:(j + 1) * h // grid_h,
                                i * w // grid_w:(i + 1) * w // grid_w].mean()
        gains = cells.max() / cells
        if gains.max() > 4.0:
            print("# warning: %s needs gains up to %.1f; is the field uniform?" % (c, gains.max()))
        tables[c] = gains
    print("    lens_shading:")
    print("      grid_w: %d" % grid_w)
    print("      grid_h: %d" % grid_h)
    for c in "rgb":
        print("      %s: [%s]" % (c, ", ".join("%.3f" % v for v in tables[c].ravel())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["black", "shading"])
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--mode", type=int, default=4, choices=sorted(MODES))
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--exposure", type=int, default=10000, help="microseconds")
    ap.add_argument("--gain", type=int, default=16, help="sixteenths (16 = 1x)")
    ap.add_argument("--black", type=int, default=1024, help="black level for `shading`")
    ap.add_argument("--grid", default="16x12", help="lens shading grid, columns x rows")
    ap.add_argument("--raw", help="read this file instead of capturing (--frames frames in it)")
    a = ap.parse_args()

    path = a.raw or capture(a.device, a.mode, a.frames, a.exposure, a.gain)
    frames = load(path, a.mode, a.frames)
    if a.what == "black":
        cmd_black(frames)
    else:
        gw, gh = (int(v) for v in a.grid.lower().split("x"))
        cmd_shading(frames, a.black, gw, gh)


if __name__ == "__main__":
    main()
