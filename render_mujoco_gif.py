# -*- coding: utf-8 -*-
"""MuJoCo video of two models on one test episode, with the path colored by the omega command.

The robot is re-run in the MuJoCo simulator (as in test C) and every frame is rendered by MuJoCo. Output: a side-by-side
GIF and a PNG of the last frame.

Example (after running M0672 = PPO and M0558 = AZ):
    python render_mujoco_gif.py \
        --model results/dense01/run/PPO_hard79_s167/models/PPO_PPO_dense01_hard79_s167_final.zip \
        results/dense01/run/AZ-z2p6_hard79_s167/models/AZ_AZ-z2p6_dense01_hard79_s167_final.zip \
        --label "PPO" "PPO + AZ" --map hard79 --episode 213 \
        --compare results/dense01/eval/PPO_hard79_s167_C.npz results/dense01/eval/AZ-z2p6_hard79_s167_C.npz

--compare (optional) checks that the robot pose at every control step equals the stored test C trace.
"""
import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src", "backbone"))
import eval_backbone as UB  # noqa: E402  (sets module paths and a single BLAS thread)
import backbone_utils as U  # noqa: E402
import eval_metrics as MC  # noqa: E402

import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

RGB_RIGHT, RGB_STRAIGHT, RGB_LEFT = np.array([37, 125, 224]), np.array([180, 180, 180]), np.array([236, 70, 71])   # omega <0, 0, >0
TEXT_COLOR, TEXT_COLOR_2 = (25, 25, 25), (102, 102, 102)

EXTRA_XML = """  <visual>
    <global offwidth="1600" offheight="1200"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.28 0.28 0.28" diffuse="0.30 0.30 0.30" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="t_floor" type="2d" builtin="checker" rgb1="0.86 0.87 0.89" rgb2="0.78 0.80 0.83" width="256" height="256"/>
    <material name="m_floor" texture="t_floor" texrepeat="2 2" texuniform="true" reflectance="0.05"/>
    <texture name="t_sky" type="skybox" builtin="gradient" rgb1="0.97 0.98 0.99" rgb2="0.80 0.84 0.89" width="256" height="256"/>
  </asset>
"""
LIGHT_XML = '    <light name="sun" pos="2.5 1.5 6" dir="0 0.35 -1" directional="true" castshadow="true" diffuse="0.42 0.42 0.42" specular="0 0 0"/>\n'


def omega_color(w):
    w = float(np.clip(w, -1.0, 1.0))
    c = RGB_STRAIGHT + (RGB_LEFT - RGB_STRAIGHT) * w if w >= 0 else RGB_STRAIGHT + (RGB_RIGHT - RGB_STRAIGHT) * (-w)
    return np.r_[c / 255.0, 1.0]


def run_episode(p_model, scheme, map_name, e):
    """Run episode e with the test C pipeline; return (env, qpos per substep, control step per substep, trace rows)."""
    US, T = UB.load_libs()
    epi, _ref, episode, ro = UB.load_episodes(U.N_EP_EVAL, map_name)
    model = US.load_policy(p_model, "HER")
    env = T._BK.create_env("mj", map_name, U.EVAL_SEED_BASE, scheme, lidar="lf")
    PK, PE = UB.recorder_classes()
    pk = PK(model)
    wr = PE(env, episode[e:e + 1], [ro[e]["lidar_mj"]], scheme)
    bu = env.unwrapped
    qpos, idx = [], []

    def record_substep(b):
        qpos.append(b.d.qpos.copy())
        idx.append(len(wr.rows))

    bu.cb_substep = record_substep
    T.eval_capture(pk, lambda _s=0: wr, U.EVAL_SEED_BASE, 1, float(bu.v_max), float(bu.dt), 0)
    if wr.n_mismatch:
        sys.exit("initial episode pose/lidar differs from the reference")
    return bu, np.array(qpos), np.array(idx), np.array(wr.rows), epi["world"], episode[e]


def model_render(bu):
    xml = bu.xml.replace("  <worldbody>\n", EXTRA_XML + "  <worldbody>\n" + LIGHT_XML, 1)
    xml = xml.replace('rgba="0.8 0.8 0.8 1"/>', 'material="m_floor"/>', 1)
    m = mujoco.MjModel.from_xml_string(xml)
    if m.nq != bu.m.nq or m.ngeom != bu.m.ngeom:
        sys.exit("render model does not match the simulation model")
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("cell_"):
            m.geom_rgba[g] = (0.55, 0.60, 0.68, 1.0)
        elif name == "body":
            m.geom_rgba[g] = (0.20, 0.22, 0.26, 1.0)
        elif name.startswith("wheel_"):
            m.geom_rgba[g] = (0.08, 0.08, 0.08, 1.0)
        elif m.geom_bodyid[g] != 0 and m.geom_rgba[g][3] < 1.0:
            m.geom_rgba[g] = (0.30, 0.30, 0.32, 1.0)
    return m


def add_trail(scn, xy, w, z=0.006, width=0.012):
    for k in range(len(xy) - 1):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), omega_color(w[k]))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.r_[xy[k], z], np.r_[xy[k + 1], z])
        g.emission = 0.3                                   # keeps shadows from darkening the trail color
        scn.ngeom += 1


def add_goal(scn, goal, r):
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r, 0.002, 0.0]), np.r_[goal, 0.002],
                        np.eye(3).reshape(-1), np.array([0.15, 0.65, 0.35, 0.45]))
    scn.ngeom += 1


def font(n):
    try:
        return ImageFont.load_default(size=n)
    except TypeError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", nargs=2, required=True, help="two final models (_final.zip) from the same map")
    ap.add_argument("--label", nargs=2, default=["model 1", "model 2"])
    ap.add_argument("--map", dest="map_name", required=True, choices=["env60", "hard71", "hard79"])
    ap.add_argument("--episode", type=int, required=True, help="test episode index 0-299")
    ap.add_argument("--reward", dest="scheme", metavar="REWARD", default="dense01")
    ap.add_argument("--compare", dest="compare", metavar="COMPARE", nargs=2, default=None, help="test C traces (.npz) of both models, to check the poses")
    ap.add_argument("--out", dest="out", metavar="OUT", default=os.path.join(ROOT_DIR, "figures"), help="output folder")
    ap.add_argument("--name", dest="name", metavar="NAME", default=None, help="file name without extension (default: mujoco_<map>_ep<episode>)")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", dest="height", metavar="HEIGHT", type=int, default=480, help="height of the full-map view (pixels)")
    ap.add_argument("--follow-height", dest="height_follow", metavar="FOLLOW_HEIGHT", type=int, default=220, help="height of the robot-following camera view (pixels)")
    ap.add_argument("--frames-per-step", dest="frame_per_step", metavar="FRAMES_PER_STEP", type=int, default=1, help="frames per 0.2 s control step")
    ap.add_argument("--fps", type=int, default=10, help="10 with 1 frame per step = twice real time")
    a = ap.parse_args()
    if not 0 <= a.episode < U.N_EP_EVAL:
        sys.exit("--episode must be 0-%d" % (U.N_EP_EVAL - 1))
    if a.frame_per_step < 1 or a.fps < 1:
        sys.exit("--frames-per-step and --fps must be >= 1")

    outcome, diff_keys = [], []
    for i, p in enumerate(a.model):
        bu, qpos, idx, rows, world, ep = run_episode(p, a.scheme, a.map_name, a.episode)
        w = rows[:, 4]
        n_change = int(np.sum(np.abs(np.diff(np.sign(w))) > 0))
        if a.compare:
            z = np.load(a.compare[i])
            o = z["offsets"]
            pose = z["pose"][o[a.episode]:o[a.episode + 1]]
            same = pose.shape == rows[:, :3].shape and np.array_equal(pose, rows[:, :3].astype(np.float32))   # npz stores float32
            print("%s: pose at every step equals %s: %s"
                  % (a.label[i], os.path.basename(a.compare[i]), "yes" if same else "NO"))
            if not same:
                diff_keys.append(a.label[i])
        outcome.append(dict(bu=bu, qpos=qpos, idx=idx, rows=rows, w=w, n_change=n_change))
        print("%s: %d steps, %d omega sign changes, final event %s" % (a.label[i], len(rows), n_change,
              {v: k for k, v in MC.EVENT_CODES.items()}.get(int(rows[-1, 12]))))

    bu = outcome[0]["bu"]
    m = model_render(bu)
    d = mujoco.MjData(m)
    ren_top = mujoco.Renderer(m, a.height, a.width, max_geom=20000)
    ren_follow = mujoco.Renderer(m, a.height_follow, a.width, max_geom=20000)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
    size = float(world["size"])
    top_cam = mujoco.MjvCamera()                                # whole map, straight down (orthographic)
    top_cam.lookat[:] = (size / 2, size / 2, 0.0)
    top_cam.distance, top_cam.azimuth, top_cam.elevation = 2.0 * size, 90.0, -90.0
    fovy_persp = float(m.vis.global_.fovy)
    ren_top.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0    # no shadows in the top view
    follow_cam = mujoco.MjvCamera()                                # follows the robot, fixed camera direction
    follow_cam.distance, follow_cam.azimuth, follow_cam.elevation = 1.1, 90.0, -42.0
    n_sub = int(bu.n_sub)
    frame_stride = max(1, n_sub // a.frame_per_step)
    goal = np.asarray(ep["goal"], float)
    r_goal = float(world["goal_radius"])

    def render(ren, cam, h, j, trail_width):
        d.qpos[:] = h["qpos"][j]
        mujoco.mj_forward(m, d)
        m.vis.global_.orthographic = int(cam is top_cam)            # top view is orthographic, fovy = view height (m)
        m.vis.global_.fovy = (size + 0.3) if cam is top_cam else fovy_persp
        ren.update_scene(d, cam, opt)
        add_goal(ren.scene, goal, r_goal)
        k = np.r_[np.arange(0, j + 1, max(1, n_sub // 4)), j]           # trail point every 0.05 s
        add_trail(ren.scene, h["qpos"][k, :2], h["w"][np.minimum(h["idx"][k], len(h["w"]) - 1)], width=trail_width)
        return Image.fromarray(ren.render())

    n_total = max(len(h["qpos"]) for h in outcome)
    f_title, f_small = font(18), font(14)
    header_h = 56
    frames = []
    for j in list(range(0, n_total, frame_stride)) + [n_total - 1]:
        canvas = Image.new("RGB", (2 * a.width + 8, header_h + a.height + 4 + a.height_follow), "white")
        gb = ImageDraw.Draw(canvas)
        for i, h in enumerate(outcome):
            jj = min(j, len(h["qpos"]) - 1)
            x0 = i * (a.width + 8)
            canvas.paste(render(ren_top, top_cam, h, jj, 0.03), (x0, header_h))
            follow_cam.lookat[:] = (h["qpos"][jj, 0], h["qpos"][jj, 1], 0.05)
            canvas.paste(render(ren_follow, follow_cam, h, jj, 0.012), (x0, header_h + a.height + 4))
            k = min(int(h["idx"][jj]) + 1, len(h["w"]))
            n_switches = int(np.sum(np.abs(np.diff(np.sign(h["w"][:k]))) > 0)) if k >= 2 else 0
            gb.text((x0 + 6, 6), a.label[i], font=f_title, fill=TEXT_COLOR)
            gb.text((x0 + 6, 32), "t = %4.1f s    steering sign changes: %d" % ((jj + 1) * float(bu.timestep), n_switches),
                    font=f_small, fill=TEXT_COLOR_2)
        frames.append(canvas)
    ren_top.close()
    ren_follow.close()

    os.makedirs(a.out, exist_ok=True)
    out_base = os.path.join(a.out, a.name or "mujoco_%s_ep%d" % (a.map_name, a.episode))
    durations = [int(1000 / a.fps)] * (len(frames) - 1) + [2000]
    pal = [b.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for b in frames]
    pal[0].save(out_base + ".gif", save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    frames[-1].save(out_base + ".png")
    print("GIF:", out_base + ".gif", "(%d frames)" % len(frames))
    print("PNG:", out_base + ".png")
    if diff_keys:
        sys.exit("pose differs from the stored test trajectory: " + ", ".join(diff_keys))


if __name__ == "__main__":
    main()
