# -*- coding: utf-8 -*-
"""TurtleBot3 Burger specifications (URDF, OpenCR firmware, LDS, Nav2) and derived quantities for the scaled world.
The source of each number is given as a URL. Optional visual meshes are read from TB3_MESH_DIR or the meshes/ folder."""
from __future__ import annotations

import math
import os

import numpy as np

MESH_DIR = os.environ.get("TB3_MESH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "meshes")
MESH = dict(base="burger_base.stl", wheel_left="left_tire.stl", wheel_right="right_tire.stl", lds="lds.stl")

URL = dict(
    U="https://raw.githubusercontent.com/ROBOTIS-GIT/turtlebot3/main/turtlebot3_description/urdf/turtlebot3_burger.urdf",
    E="https://emanual.robotis.com/docs/en/platform/turtlebot3/features/",
    X="https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/",
    L1="https://emanual.robotis.com/docs/en/platform/turtlebot3/appendix_lds_01/",
    L2="https://emanual.robotis.com/docs/en/platform/turtlebot3/appendix_lds_02/",
    F1="https://raw.githubusercontent.com/ROBOTIS-GIT/OpenCR/master/arduino/opencr_arduino/opencr/libraries/"
       "turtlebot3_ros2/src/turtlebot3/turtlebot3.cpp",
    F2="https://raw.githubusercontent.com/ROBOTIS-GIT/OpenCR/master/arduino/opencr_arduino/opencr/libraries/"
       "turtlebot3_ros2/src/turtlebot3/turtlebot3_motor_driver.cpp",
    N="https://raw.githubusercontent.com/ROBOTIS-GIT/turtlebot3/main/turtlebot3_navigation2/param/humble/burger.yaml",
    G="https://raw.githubusercontent.com/ROBOTIS-GIT/turtlebot3_simulations/main/turtlebot3_gazebo/models/"
      "turtlebot3_burger/model.sdf",
)

# ------------------------------------------------------------------------------------------------------------
# [U] URDF turtlebot3_burger (all in m, kg, kg m^2; base_link frame unless stated otherwise)
# ------------------------------------------------------------------------------------------------------------
URDF = dict(
    base_joint_z=0.010,                                     # base_footprint -> base_link xyz (0,0,0.010)
    base_visual_xyz=(-0.032, 0.0, 0.0),                     # burger_base.stl, scale 0.001
    base_col_box=(0.140, 0.140, 0.143), base_col_xyz=(-0.032, 0.0, 0.070),
    base_mass=0.82573504, base_com=(0.0, 0.0, 0.0),
    base_inertia=dict(ixx=2.2124416e-03, ixy=-1.2294101e-05, ixz=3.4938785e-05, iyy=2.1193702e-03,
                      iyz=-5.0120904e-06, izz=2.0064271e-03),
    wheel_y=0.08, wheel_z=0.023, wheel_rpy_x=-1.57,            # wheel_*_joint origin xyz (0, +-0.08, 0.023) rpy (-1.57,0,0), axis z
    wheel_visual_rpy_x=1.57,                                 # *_tire.stl origin rpy (1.57,0,0)
    wheel_r=0.033, wheel_length=0.018,                       # collision cylinder
    wheel_mass=2.8498940e-02,
    wheel_inertia=dict(ixx=1.1175580e-05, ixy=-4.2369783e-11, ixz=-5.9381719e-09, iyy=1.1192413e-05,
                      iyz=-1.4400107e-11, izz=2.0712558e-05),
    caster_xyz=(-0.081, 0.0, -0.004), caster_rpy_x=-1.57,   # caster_back_joint FIXED
    caster_col_box=(0.030, 0.009, 0.020), caster_col_xyz=(0.0, 0.001, 0.0),
    caster_mass=0.005, caster_inertia_diag=0.001,
    lds_xyz=(-0.032, 0.0, 0.172),                            # scan_joint FIXED
    lds_col_cylinder=(0.055, 0.0315), lds_col_xyz=(0.015, 0.0, -0.0065),   # (radius, length)
    lds_mass=0.114, lds_inertia_diag=0.001,
    imu_xyz=(-0.032, 0.0, 0.068),
    color_light_black=(0.4, 0.4, 0.4, 1.0), color_dark=(0.3, 0.3, 0.3, 1.0),
)
# [G] official Gazebo model.sdf: caster = sphere r 0.005 at the caster link pose (-0.081, 0, -0.004);
#     wheel mu = mu2 = 100000 ("This friction pamareter don't contain reliable data!!"); diff-drive separation 0.160,
#     radius 0.033; max_linear_acceleration 1.0; lidar 360 samples, 0.12-3.5 m, 5 Hz, noise 0.01.
CASTER_BALL_R_GAZEBO = 0.005

EMANUAL = dict(v_limit=0.22, w_max=2.84, size_LxWxH=(0.138, 0.178, 0.192), mass=1.0,
               actuator="XL430-W250", lds="360 Laser Distance Sensor LDS-02 (LDS-01 on older units)",
               battery="Lithium polymer 11.1V 1800mAh / 19.98Wh 5C")
FIRMWARE = dict(wheel_radius=0.033, wheel_separation=0.160, turning_radius=0.080, robot_radius=0.105,
                model_motor_rpm=61, LIMIT_X_MAX_VELOCITY=337, VELOCITY_CONSTANT_VALUE=1263.632956882)
NAV2 = dict(robot_radius=0.1, max_vel_x=0.22, max_vel_theta=1.0, acc_lim_x=2.5, acc_lim_theta=3.2)
XL430 = {  # (voltage V): (stall torque N m, current A, no-load speed rev/min)
    9.0: (1.0, 1.0, 47.0), 11.1: (1.4, 1.3, 57.0), 12.0: (1.5, 1.4, 61.0),
    "ratio_gear": 258.5, "unit_speed_rpm": 0.229, "velocity_limit_default": 265, "voltage_recommended": 11.1,
}
LDS = {"LDS-01": dict(range_m=(0.120, 3.5), fov_deg=360, resolution_deg=1.0, rate_hz="300+-10 rpm (~5 Hz)",
                      sampling_hz=1800),
       "LDS-02": dict(range_m=(0.160, 8.0), fov_deg=360, resolution_deg=1.0, rate_hz="5 Hz or more",
                      sampling_hz=2300)}

CITED_SOURCES = [
    ("U", "base_link collision box 0.140 x 0.140 x 0.143, origin xyz (-0.032, 0, 0.070); mass 0.82573504"),
    ("U", "wheel_left_joint origin xyz (0, 0.08, 0.023), rpy (-1.57, 0, 0), axis (0,0,1); collision cylinder length 0.018 radius 0.033; mass 2.8498940e-02"),
    ("U", "caster_back_joint (fixed) origin xyz (-0.081, 0, -0.004); collision box 0.030 x 0.009 x 0.020, origin (0, 0.001, 0); mass 0.005"),
    ("U", "scan_joint (fixed) origin xyz (-0.032, 0, 0.172); base_scan collision cylinder length 0.0315 radius 0.055, origin (0.015, 0, -0.0065); mass 0.114"),
    ("U", "base_joint (fixed) base_footprint -> base_link xyz (0, 0, 0.010)"),
    ("E", "Maximum translational velocity 0.22 m/s; Maximum rotational velocity 2.84 rad/s (162.72 deg/s)"),
    ("E", "Size (L x W x H) 138mm x 178mm x 192mm; Weight 1kg; Actuator XL430-W250; LDS-02; Battery Lithium polymer 11.1V 1800mAh"),
    ("X", "Stall torque 1.4 N m at 11.1 V (1.3 A), 1.5 N m at 12.0 V (1.4 A); No-load speed 57 rev/min at 11.1 V, 61 rev/min at 12.0 V; gear ratio 258.5:1"),
    ("X", "Velocity Limit (44) default 265, unit 0.229 rev/min; Goal Velocity unit 0.229 rev/min"),
    ("F1", "burger: wheel_radius 0.033, wheel_separation 0.160, turning_radius 0.080, robot_radius 0.105; model_motor_rpm = 61"),
    ("F1", "max_linear_velocity = wheel_radius*2*PI*model_motor_rpm/60; max_angular_velocity = max_linear_velocity/turning_radius"),
    ("F1", "constrain(cmd_vel_linear*0.01, min_linear_velocity, max_linear_velocity) (same for angular)"),
    ("F2", "wheel_velocity[LEFT] = lin_vel - (ang_vel * wheel_separation / 2); RIGHT = lin_vel + ...; "
           "constrain(wheel_velocity * VELOCITY_CONSTANT_VALUE, -LIMIT_X_MAX_VELOCITY, LIMIT_X_MAX_VELOCITY); write_velocity((int32_t)...)"),
    ("F2", "LIMIT_X_MAX_VELOCITY = 337; VELOCITY_CONSTANT_VALUE = 1263.632956882; init() writes no profile acceleration"),
    ("N", "robot_radius: 0.1 (local & global costmap); max_vel_x 0.22; max_vel_theta 1.0"),
    ("L1", "LDS-01: 120 ~ 3,500 mm; 300+-10 rpm; 360 deg; 1 deg; 1.8 kHz"),
    ("L2", "LDS-02: 160 ~ 8,000 mm; 5 Hz or more; 360 deg; 1 deg; 2.3 kHz"),
    ("G", "caster collision sphere radius 0.005 (caster link pose); wheel mu 100000 'don't contain reliable data'"),
]

# ------------------------------------------------------------------------------------------------------------
# Kinematics & motor (computed)
# ------------------------------------------------------------------------------------------------------------
WHEEL_R = FIRMWARE["wheel_radius"]                # 0.033 (= URDF collision radius)
SEP = FIRMWARE["wheel_separation"]               # 0.160 (= 2 x URDF 0.08)
RPM_TO_RADS = 2.0 * math.pi / 60.0
UNIT_DXL_RADS = XL430["unit_speed_rpm"] * RPM_TO_RADS          # 0.229 rpm -> rad/s


def limit_firmware():
    v = FIRMWARE["wheel_radius"] * 2 * math.pi * FIRMWARE["model_motor_rpm"] / 60.0
    return dict(v_limit=v, w_max=v / FIRMWARE["turning_radius"],
                wheel_max_rads=FIRMWARE["LIMIT_X_MAX_VELOCITY"] * UNIT_DXL_RADS)


def motor(voltage: float = 12.0) -> dict:
    """Linear torque-speed curve of the XL430 from two datasheet points (stall torque, no-load speed)."""
    ts, stall_current, rpm = XL430[voltage]
    return dict(voltage=voltage, torque_stop=ts, w0=rpm * RPM_TO_RADS, rpm_no_load=rpm, current_stop=stall_current)


# ------------------------------------------------------------------------------------------------------------
# Footprint & circumradius (about the wheel-axle midpoint = diff-drive turning center = base_footprint)
# ------------------------------------------------------------------------------------------------------------
def _rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def urdf_collision_points() -> dict:
    """Corners/edges of the URDF collision shapes projected onto the floor plane (base_footprint frame, z ignored)."""
    U = URDF
    out = {}
    bx, by, _ = U["base_col_box"]; cx, cy, _ = U["base_col_xyz"]
    out["body_box"] = np.array([[cx + sx * bx / 2, cy + sy * by / 2] for sx in (-1, 1) for sy in (-1, 1)])
    t = []
    for sy in (-1, 1):
        for sx in (-1, 1):
            for sw in (-1, 1):
                t.append([sx * U["wheel_r"], sy * U["wheel_y"] + sw * U["wheel_length"] / 2])
    out["wheel_cylinder"] = np.array(t)
    R = _rotx(U["caster_rpy_x"])
    h = np.array(U["caster_col_box"]) / 2
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                p = np.array(U["caster_xyz"]) + R @ (np.array(U["caster_col_xyz"]) + h * [sx, sy, sz])
                pts.append(p[:2])
    out["caster_box"] = np.array(pts)
    r, L = U["lds_col_cylinder"]
    c = np.array(U["lds_xyz"][:2]) + np.array(U["lds_col_xyz"][:2])
    ang = np.linspace(0, 2 * np.pi, 721)
    out["lds_cylinder"] = c + r * np.column_stack([np.cos(ang), np.sin(ang)])
    return out


def footprint() -> dict:
    """Footprint circumradius (center = wheel-axle midpoint) for the URDF collision shapes and the mesh."""
    t = urdf_collision_points()
    per = {k: float(np.hypot(p[:, 0], p[:, 1]).max()) for k, p in t.items()}
    all_rows = np.vstack(list(t.values()))
    return dict(r_outside_per_form=per, r_outside_urdf=float(max(per.values())),
                x=[float(all_rows[:, 0].min()), float(all_rows[:, 0].max())],
                y=[float(all_rows[:, 1].min()), float(all_rows[:, 1].max())])


# ------------------------------------------------------------------------------------------------------------
# World scale factor:
#   r_collision() = circumradius of the URDF collision shapes about the wheel-axle center = corner of the body box
#   (-0.102, +-0.070) -> sqrt(0.102^2 + 0.070^2) = 0.12371 m. With this the ENTIRE physical collision shape lies inside
#   the 2D disc -> physical contact never precedes the 2D criterion.
#   For comparison: firmware robot_radius 0.105 (= mesh circumradius 0.1045) and Nav2 0.1 -> used ONLY as a note.
# ------------------------------------------------------------------------------------------------------------
R_2D = 0.3


def r_collision() -> float:
    return footprint()["r_outside_urdf"]


def k_factor(r: float | None = None) -> float:
    return (r_collision() if r is None else float(r)) / R_2D
