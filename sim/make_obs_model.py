"""Tables of the acoustic model's behavior for the robot (nlos_search posterior.ObsModel, method cpost).

From the measurements of am_joint.py errmodel, with the same binning as eval_search_gs.ObsModel:
  dens [2, 36]     density per rad of the deviation of the reported direction, by path class (0 line of sight, 1 not)
  ph [2, 2, 4]     probability of hearing by (another sound present, class, length bin)
  len_edges [3]    meters;  p_silent  share of listens during which the source is quiet [DESIGN, gen_data_gs.py]

usage: python3 make_obs_model.py [ERRMODEL=../runs/am_s2b_errmodel.npz] [OUTPUT=../runs/obs_model.npz]
       (positional arguments; the script sets OUT=0 itself before importing eval_search_gs)
"""
import os
import sys

os.environ["OUT"] = "0"                      # the share of reports from any direction is mixed in on the robot
import numpy as np                           # noqa: E402

import eval_search_gs as E                   # noqa: E402
from gen_data_gs import LEN_EDGES, P_SILENT  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "../runs/am_s2b_errmodel.npz"
dst = sys.argv[2] if len(sys.argv) > 2 else "../runs/obs_model.npz"
om = E.ObsModel(src)
np.savez(dst, dens=np.array(om.kern), ph=om.ph, len_edges=np.array(LEN_EDGES), p_silent=P_SILENT)
print(dst, "dens", np.array(om.kern).shape, "ph", np.round(om.ph, 2).tolist())
