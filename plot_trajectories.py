# -*- coding: utf-8 -*-
"""Plot two runs on the same test episode: the map with the path colored by the omega command, and omega(t).

Example (after running M0672 = PPO and M0558 = AZ, map hard79 seed 167):
    python plot_trajectories.py \
        --npz results/dense01/eval/PPO_hard79_s167_C.npz results/dense01/eval/AZ-z2p6_hard79_s167_C.npz \
        --label "PPO" "PPO + AZ" --map hard79 --episode 213

Without --episode, the script picks an episode reached by both runs whose number of omega sign changes is closest to
the median of each run (medians over the episodes that succeed in both runs).
Output: <out>/trajectories_<map>_ep<episode>.png
MuJoCo video of the same episode: render_mujoco_gif.py.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src", "backbone"))
import eval_metrics as MC  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

P_MAPS = os.path.join(ROOT_DIR, "src", "base", "lib", "env")
P_EPISODE = os.path.join(ROOT_DIR, "data")

# diverging scale: blue = right turn (omega < 0), gray = straight, red = left turn (omega > 0)
COLOR_RIGHT, COLOR_STRAIGHT, COLOR_LEFT = "#257de0", "#b4b4b4", "#ec4647"
CMAP = LinearSegmentedColormap.from_list("omega", [COLOR_RIGHT, COLOR_STRAIGHT, COLOR_LEFT])
TEXT_COLOR, TEXT_COLOR_2 = "#191919", "#666666"
OBSTACLE_COLOR, OBSTACLE_EDGE_COLOR = "#e6e6e6", "#c8c8c8"


def read_map(map_name):
    g = json.load(open(os.path.join(P_MAPS, map_name + ".json"), encoding="utf-8"))
    d = json.load(open(os.path.join(P_EPISODE, "test_episodes_300_%s.json" % map_name), encoding="utf-8"))
    return np.asarray(g["grid"], bool), d["world"], d["episode"]


def extract_episode(z, i):
    """Poses (n+1, 3) including the initial pose, omega command per step (n,), episode outcome."""
    o = z["offsets"]
    s, e = int(o[i]), int(o[i + 1])
    initial = np.array([z["start"][i][0], z["start"][i][1], z["theta0"][i]])
    pose = np.vstack([initial[None, :], np.asarray(z["pose"][s:e], float)])
    return pose, np.asarray(z["w_cmd"][s:e], float), int(z["outcome"][i])


def pick_episode(eps_a, eps_b):
    success = [k for k in range(len(eps_a)) if eps_a[k]["success"] and eps_b[k]["success"]]
    if not success:
        sys.exit("no episode is reached by both runs; use --episode")
    za = np.array([eps_a[k]["z_sign"] for k in success])
    zb = np.array([eps_b[k]["z_sign"] for k in success])
    ma, mb = np.median(za), np.median(zb)
    dist = np.abs(za - ma) / max(ma, 1.0) + np.abs(zb - mb) / max(mb, 1.0)
    return success[int(np.argmin(dist))], ma, mb, len(success)


def draw_map(ax, grid, world, ep):
    cs, size = world["cell"], world["size"]
    for i, j in zip(*np.nonzero(grid)):
        ax.add_patch(Rectangle((i * cs, j * cs), cs, cs, facecolor=OBSTACLE_COLOR, edgecolor=OBSTACLE_EDGE_COLOR, lw=0.6))
    ax.add_patch(Rectangle((0, 0), size, size, fill=False, edgecolor=TEXT_COLOR_2, lw=1.2))
    ax.add_patch(Circle(ep["goal"], world["goal_radius"], facecolor="none", edgecolor=TEXT_COLOR, lw=1.2, ls="--"))
    ax.plot(*ep["goal"], marker="*", ms=11, color=TEXT_COLOR, zorder=5)
    ax.plot(*ep["start"], marker="o", ms=7, mfc="white", mec=TEXT_COLOR, mew=1.4, zorder=5)
    box = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    ax.annotate("start", ep["start"], xytext=(-8, 5), textcoords="offset points", ha="right", fontsize=8, color=TEXT_COLOR_2, bbox=box)
    ax.annotate("goal", ep["goal"], xytext=(-16, -3), textcoords="offset points", ha="right", fontsize=8, color=TEXT_COLOR_2, bbox=box)
    ax.set_xlim(-0.05, size + 0.05)
    ax.set_ylim(-0.05, size + 0.05)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, size + 0.01, 1.0))
    ax.set_yticks(np.arange(0, size + 0.01, 1.0))
    ax.tick_params(colors=TEXT_COLOR_2, labelsize=8, length=2)
    for s in ax.spines.values():
        s.set_visible(False)


def segments(pose):
    xy = pose[:, :2]
    return np.stack([xy[:-1], xy[1:]], axis=1)


def make_title(label, n_change, timesteps, dt):
    return "%s\n%d sign changes of $\\omega$ in %d steps (%.1f s)" % (label, n_change, timesteps, timesteps * dt)


def make_png(p, grid, world, ep, data, norm):
    dt = world["dt"]
    fig = plt.figure(figsize=(10, 7.4), dpi=150)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.045], height_ratios=[3.0, 1.0], hspace=0.32, wspace=0.12)
    tmax = max(len(w) for _l, _p, w, _n in data) * dt
    for k, (label, pose, w, n_change) in enumerate(data):
        ax = fig.add_subplot(gs[0, k])
        draw_map(ax, grid, world, ep)
        lc = LineCollection(segments(pose), cmap=CMAP, norm=norm, linewidths=3.2, capstyle="round", zorder=4)
        lc.set_array(w)
        ax.add_collection(lc)
        ax.set_title(make_title(label, n_change, len(w), dt), fontsize=10, color=TEXT_COLOR, loc="left")
        ax.set_xlabel("x (m)", fontsize=8, color=TEXT_COLOR_2)
        if k == 0:
            ax.set_ylabel("y (m)", fontsize=8, color=TEXT_COLOR_2)
        bx = fig.add_subplot(gs[1, k])
        t = np.arange(len(w) + 1) * dt
        wt = np.append(w, w[-1])
        bx.fill_between(t, 0, np.clip(wt, 0, None), step="post", color=COLOR_LEFT, lw=0)
        bx.fill_between(t, 0, np.clip(wt, None, 0), step="post", color=COLOR_RIGHT, lw=0)
        bx.axhline(0, color=TEXT_COLOR_2, lw=0.6)
        bx.set_xlim(0, tmax)
        bx.set_ylim(-1.08 * world["omega_max"], 1.08 * world["omega_max"])
        bx.set_xlabel("time (s)", fontsize=8, color=TEXT_COLOR_2)
        if k == 0:
            bx.set_ylabel("$\\omega$ command (rad/s)", fontsize=8, color=TEXT_COLOR_2)
        bx.tick_params(colors=TEXT_COLOR_2, labelsize=8, length=2)
        bx.grid(axis="y", color="#ececec", lw=0.6)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.set_label("$\\omega$ command (rad/s)\nblue: turn right, red: turn left", fontsize=8, color=TEXT_COLOR_2)
    cb.ax.tick_params(labelsize=8, colors=TEXT_COLOR_2)
    cb.outline.set_visible(False)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", nargs=2, required=True, help="two test C trace files (.npz) from the same map")
    ap.add_argument("--label", nargs=2, default=None, help="names of the two runs in the figure (default: file names)")
    ap.add_argument("--map", dest="map_name", required=True, choices=["env60", "hard71", "hard79"])
    ap.add_argument("--episode", type=int, default=None, help="episode index 0-299 (default: chosen automatically)")
    ap.add_argument("--out", dest="out", metavar="OUT", default=os.path.join(ROOT_DIR, "figures"), help="output folder")
    ap.add_argument("--name", dest="name", metavar="NAME", default=None, help="file name without extension (default: trajectories_<map>_ep<episode>)")
    a = ap.parse_args()

    z = [np.load(p, allow_pickle=False) for p in a.npz]
    for p, zz in zip(a.npz, z):
        if str(zz["column_pose"]) != "x_m,y_m,theta_rad (after step)":
            sys.exit("unknown pose format: %s" % p)
    if not np.array_equal(z[0]["seed"], z[1]["seed"]):
        sys.exit("the two files do not use the same test episodes")
    eps = [MC.per_episode(zz) for zz in z]
    if a.episode is None:
        a.episode, ma, mb, n = pick_episode(*eps)
        print("chosen episode: %d (median sign changes over %d episodes where both runs succeed: %.1f and %.1f)" % (a.episode, n, ma, mb))
    if not 0 <= a.episode < len(eps[0]):
        sys.exit("--episode must be 0-%d" % (len(eps[0]) - 1))
    grid, world, ep_list = read_map(a.map_name)
    ep = ep_list[a.episode]
    if not np.allclose(ep["start"], z[0]["start"][a.episode]):
        sys.exit("episode start does not match map %s" % a.map_name)
    label = a.label or [os.path.splitext(os.path.basename(p))[0] for p in a.npz]
    data = []
    for lab, zz, e in zip(label, z, eps):
        pose, w, _outcome = extract_episode(zz, a.episode)
        n_change = int(e[a.episode]["z_sign"] or 0)                      # None: episode shorter than 2 steps, no sign change
        data.append((lab, pose, w, n_change))
        print("%s: outcome %s, %d steps, %d omega sign changes, length %.2f m"
              % (lab, e[a.episode]["outcome"], len(w), n_change, e[a.episode]["length_m"]))
    norm = Normalize(-world["omega_max"], world["omega_max"])
    os.makedirs(a.out, exist_ok=True)
    out_base = os.path.join(a.out, a.name or "trajectories_%s_ep%d" % (a.map_name, a.episode))
    make_png(out_base + ".png", grid, world, ep, data, norm)
    print("PNG:", out_base + ".png")


if __name__ == "__main__":
    main()
