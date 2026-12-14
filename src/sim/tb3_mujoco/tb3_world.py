# -*- coding: utf-8 -*-
"""MJCF builder for the k-scaled world: one obstacle box per grid cell and the TurtleBot3 Burger from its URDF."""
from __future__ import annotations

import math

import numpy as np

import tb3_specs as S

DEFAULT_TIMESTEP = 0.001
INTEGRATOR = "implicitfast"
CONE = "elliptic"
IMPRATIO = 1.0
FLOOR_MU = 1.0
WHEEL_MU = 1.0
DEFAULT_KV = 0.2               # N m s/rad -- calibrated motor damping
DEFAULT_ARMATURE = 5e-3         # kg m^2 -- motor rotor inertia reflected through the 258.5:1 gearbox (order-of-magnitude estimate)
OBSTACLE_HEIGHT_2D = 1.2   # m (2D obstacle height) -> x k
WALL_THICKNESS_2D = 0.1      # m -> x k

BIT_FLOOR, BIT_OBSTACLE = 1 | 2, 1 | 4
BIT_WHEEL_FLOOR, BIT_WHEEL_OBSTACLE = 2, 4
CASTER_CONFIGS = ("sphere_floor", "cylinder")
GEOM_ROBOT = ("body", "wheel_left_g", "wheel_right_g", "wheel_left_gs", "wheel_right_gs", "caster_g", "lds_g")


def _f(x):
    return repr(float(x))


def map_boxes(grid, k, size2d=10.0):
    """(name, cx, cy, hx, hy) for each occupied cell + 4 walls, ALL x k."""
    grid = np.asarray(grid, bool)
    G = grid.shape[0]
    cs = k * size2d / G
    size = k * size2d
    out = []
    for i in range(G):
        for j in range(G):
            if grid[i, j]:
                out.append(("cell_%02d_%02d" % (i, j), (i + 0.5) * cs, (j + 0.5) * cs, cs / 2, cs / 2))
    t = k * WALL_THICKNESS_2D
    out += [("wall_south", size / 2, -t / 2, size / 2 + t, t / 2),
            ("wall_north", size / 2, size + t / 2, size / 2 + t, t / 2),
            ("wall_west", -t / 2, size / 2, t / 2, size / 2 + t),
            ("wall_east", size + t / 2, size / 2, t / 2, size / 2 + t)]
    return out


def _full_inertia(d):
    return "%s %s %s %s %s %s" % tuple(_f(d[a]) for a in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))


def mjcf(grid=None, k=None, timestep=DEFAULT_TIMESTEP, kv=DEFAULT_KV, f_stall=None, wheel_damping=0.0,
         config="sphere_floor", visual=False, pos0=None, size2d=10.0, armature=DEFAULT_ARMATURE):
    """MJCF string. grid=None -> empty world (floor only). f_stall = actuator torque limit (+-, N m);
    wheel_damping = wheel joint damping (N m s/rad) = tau_s/w0 (motor back EMF; implicit)."""
    if config not in CASTER_CONFIGS:
        raise ValueError(config)
    U = S.URDF
    k = S.k_factor() if k is None else float(k)
    if f_stall is None:
        f_stall = S.motor(12.0)["torque_stop"]
    size = k * size2d
    h_obst = k * OBSTACLE_HEIGHT_2D
    if pos0 is None:
        pos0 = (size / 2, size / 2)
    geoms = []
    if grid is not None:
        for name, cx, cy, hx, hy in map_boxes(grid, k, size2d):
            geoms.append('      <geom name="%s" type="box" group="0" pos="%s %s %s" size="%s %s %s" '
                         'contype="%d" conaffinity="%d" rgba="0.52 0.56 0.64 1"/>'
                         % (name, _f(cx), _f(cy), _f(h_obst / 2), _f(hx), _f(hy), _f(h_obst / 2),
                            BIT_OBSTACLE, BIT_OBSTACLE))
    assets = ""
    vis_base = vis_lds = ""
    wheel_vis = {"left": "", "right": ""}
    if visual:
        md = S.MESH_DIR.replace("\\", "/")
        assets = f"""  <asset>
    <mesh name="m_base" file="{md}/{S.MESH['base']}" scale="0.001 0.001 0.001"/>
    <mesh name="m_wheel_left" file="{md}/{S.MESH['wheel_left']}" scale="0.001 0.001 0.001"/>
    <mesh name="m_wheel_right" file="{md}/{S.MESH['wheel_right']}" scale="0.001 0.001 0.001"/>
    <mesh name="m_lds" file="{md}/{S.MESH['lds']}" scale="0.001 0.001 0.001"/>
  </asset>"""
        lb = " ".join(_f(x) for x in U["color_light_black"]); dk = " ".join(_f(x) for x in U["color_dark"])
        bx = U["base_visual_xyz"]
        vis_base = (f'      <geom name="v_base" type="mesh" mesh="m_base" group="1" contype="0" conaffinity="0" '
                    f'pos="{_f(bx[0])} {_f(bx[1])} {_f(bx[2])}" rgba="{lb}"/>')
        vis_lds = (f'        <geom name="v_lds" type="mesh" mesh="m_lds" group="1" contype="0" conaffinity="0" '
                   f'rgba="{dk}"/>')
        for s in ("left", "right"):
            wheel_vis[s] = (f'        <geom name="v_wheel_{s}" type="mesh" mesh="m_wheel_{s}" group="1" contype="0" '
                            f'conaffinity="0" euler="{_f(math.pi / 2)} 0 0" rgba="{dk}"/>')
    ib = U["base_inertia"]; ir = U["wheel_inertia"]
    bk = U["base_col_box"]; bc = U["base_col_xyz"]
    kx = U["caster_xyz"]; lx = U["lds_xyz"]; lc = U["lds_col_xyz"]; lr, ll = U["lds_col_cylinder"]

    def wheel(side, sy):
        if config == "sphere_floor":
            g = (f'        <geom name="wheel_{side}_g" type="sphere" group="3" size="{_f(U["wheel_r"])}" '
                 f'contype="{BIT_WHEEL_FLOOR}" conaffinity="{BIT_WHEEL_FLOOR}" friction="{_f(WHEEL_MU)} 0 0" condim="3" '
                 f'rgba="0.1 0.1 0.1 0.3"/>\n'
                 f'        <geom name="wheel_{side}_gs" type="cylinder" group="3" size="{_f(U["wheel_r"])} {_f(U["wheel_length"] / 2)}" '
                 f'contype="{BIT_WHEEL_OBSTACLE}" conaffinity="{BIT_WHEEL_OBSTACLE}" friction="{_f(WHEEL_MU)} 0 0" condim="3" '
                 f'rgba="0.1 0.1 0.1 0.3"/>')
        else:
            g = (f'        <geom name="wheel_{side}_g" type="cylinder" group="3" size="{_f(U["wheel_r"])} {_f(U["wheel_length"] / 2)}" '
                 f'friction="{_f(WHEEL_MU)} 0 0" condim="3" rgba="0.1 0.1 0.1 0.3"/>')
        return f"""      <body name="wheel_{side}" pos="0 {_f(sy * U['wheel_y'])} {_f(U['wheel_z'])}" euler="{_f(-math.pi / 2)} 0 0">
        <joint name="wheel_{side}_j" type="hinge" axis="0 0 1" damping="{_f(wheel_damping)}" armature="{_f(armature)}"/>
        <inertial pos="0 0 0" mass="{_f(U['wheel_mass'])}" fullinertia="{_full_inertia(ir)}"/>
{g}
{wheel_vis[side]}
      </body>"""

    z_init = U["base_joint_z"] + 0.002
    return f"""<mujoco model="tb3_burger_world_scale">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{_f(timestep)}" integrator="{INTEGRATOR}" cone="{CONE}" impratio="{_f(IMPRATIO)}" gravity="0 0 -9.8"/>
  <size memory="20M"/>
{assets}
  <worldbody>
    <geom name="floor" type="plane" group="2" pos="{_f(size / 2)} {_f(size / 2)} 0" size="0 0 1"
          contype="{BIT_FLOOR}" conaffinity="{BIT_FLOOR}" friction="{_f(FLOOR_MU)} 0 0" condim="3" rgba="0.8 0.8 0.8 1"/>
    <body name="obstacle">
{chr(10).join(geoms)}
    </body>
    <body name="base_link" pos="{_f(pos0[0])} {_f(pos0[1])} {_f(z_init)}">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{_f(U['base_mass'])}" fullinertia="{_full_inertia(ib)}"/>
      <geom name="body" type="box" group="3" pos="{_f(bc[0])} {_f(bc[1])} {_f(bc[2])}"
            size="{_f(bk[0] / 2)} {_f(bk[1] / 2)} {_f(bk[2] / 2)}" friction="1 0 0" condim="3" rgba="0.3 0.3 0.35 0.35"/>
      <site name="center_axis" pos="0 0 {_f(U['wheel_z'])}" size="0.004" group="4"/>
{vis_base}
{wheel("left", +1)}
{wheel("right", -1)}
      <body name="caster" pos="{_f(kx[0])} {_f(kx[1])} {_f(kx[2])}">
        <inertial pos="0 0 0" mass="{_f(U['caster_mass'])}" diaginertia="{_f(U['caster_inertia_diag'])} {_f(U['caster_inertia_diag'])} {_f(U['caster_inertia_diag'])}"/>
        <geom name="caster_g" type="sphere" group="3" size="{_f(S.CASTER_BALL_R_GAZEBO)}" friction="0 0 0" condim="1"
              priority="1" rgba="0.7 0.7 0.7 1"/>
      </body>
      <body name="base_scan" pos="{_f(lx[0])} {_f(lx[1])} {_f(lx[2])}">
        <inertial pos="0 0 0" mass="{_f(U['lds_mass'])}" diaginertia="{_f(U['lds_inertia_diag'])} {_f(U['lds_inertia_diag'])} {_f(U['lds_inertia_diag'])}"/>
        <geom name="lds_g" type="cylinder" group="3" pos="{_f(lc[0])} {_f(lc[1])} {_f(lc[2])}" size="{_f(lr)} {_f(ll / 2)}"
              friction="1 0 0" condim="3" rgba="0.2 0.2 0.2 0.35"/>
{vis_lds}
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="motor_left" joint="wheel_left_j" kv="{_f(kv)}" forcerange="{_f(-f_stall)} {_f(f_stall)}"/>
    <velocity name="motor_right" joint="wheel_right_j" kv="{_f(kv)}" forcerange="{_f(-f_stall)} {_f(f_stall)}"/>
  </actuator>
  <sensor>
    <contact name="contact_obstacle" subtree1="base_link" body2="obstacle" data="found"/>
    <contact name="contact_body_floor" geom1="body" geom2="floor" data="found"/>
    <contact name="contact_wheel_left_floor" geom1="wheel_left_g" geom2="floor" data="found"/>
    <contact name="contact_wheel_right_floor" geom1="wheel_right_g" geom2="floor" data="found"/>
  </sensor>
</mujoco>
"""
