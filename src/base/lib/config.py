"""Configuration dataclasses for the env, PPO, HER, and every smoothing method, with their default values."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, asdict
from typing import Any


# =====================================================================================
# ENVIRONMENT  --  FwdLidarNavEnv / GridNavEnv (mapless, 180deg front lidar, forward-only)
# =====================================================================================
@dataclass
class EnvConfig:
    """Physical robot and sensor parameters of the 2D env."""
    size: float = 10.0                 # arena size x size [m] (grid maps override via GridMap.size)
    min_spawn_dist: float = 7.0        # minimum start<->goal distance at reset [m]
    robot_radius: float = 0.3          # robot radius (collision + spawn clearance) [m]
    goal_radius: float = 0.5           # reaching within this radius => +1, terminate [m]
    fov: float = math.pi               # lidar FOV; pi = 180deg FRONT
    n_rays: int = 30                   # number of rays
    n_sectors: int = 10                # rays -> sector min -> obs dimension (obs = n_sectors+6)
    max_range: float = 5.0             # lidar range & normalizer [m]
    dt: float = 0.2                    # timestep [s]
    v_max: float = 0.5                 # v = (a0+1)/2*v_max in [0, v_max] [m/s]
    omega_max: float = 1.0             # omega = a1*omega_max [rad/s]
    max_steps: int = 200               # episode horizon
    step_penalty: float = 0.0          # per-step reward (0 => pure sparse)
    dense_progress: bool = False       # True => +0.1*(d_t-d_{t+1}) progress shaping
    default_env_json: str = "env/hard79.json"   # default map

    @property
    def obs_dim(self) -> int:
        return self.n_sectors + 6      # 16

    def env_kwargs(self) -> dict[str, Any]:
        """FwdLidarNavEnv/GridNavEnv kwargs (size/min_spawn/seed supplied per call)."""
        return dict(
            robot_radius=self.robot_radius, goal_radius=self.goal_radius, fov=self.fov,
            n_rays=self.n_rays, n_sectors=self.n_sectors, max_range=self.max_range,
            dt=self.dt, v_max=self.v_max, omega_max=self.omega_max, max_steps=self.max_steps,
            step_penalty=self.step_penalty, dense_progress=self.dense_progress,
        )


# =====================================================================================
# PPO BACKBONE  --  used by all methods
# =====================================================================================
@dataclass
class PPOConfig:
    """Shared PPO hyperparameters (MlpPolicy 2x128)."""
    net_pi: list[int] = field(default_factory=lambda: [128, 128])
    net_vf: list[int] = field(default_factory=lambda: [128, 128])
    n_steps: int = 512
    batch_size: int = 512
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    learning_rate: float = 3e-4
    n_envs: int = 4
    max_grad_norm: float = 0.5
    vf_coef: float = 0.5

    def policy_kwargs(self) -> dict[str, Any]:
        return dict(net_arch=dict(pi=list(self.net_pi), vf=list(self.net_vf)))


@dataclass
class HERConfig:
    """PPO+HER on-policy (Crowder 2024, arXiv:2410.22524), used by all HER arms."""
    strategy: str = "final"
    target_kl: float = 0.05


# =====================================================================================
# PER-METHOD PARAMETERS
# =====================================================================================
# AZ gate: clearance x bearing to goal x distance to goal
AZ_GATE = dict(caas_clear_thr=0.3, caas_bear_thr=0.5, goaldist_thr=0.3, zig_tanh=True,
               gate_zig=True, gate_goaldist=True)
CAPS_SIGMA = 0.05          # spatial sampling sigma (fixed, CAPS convention)
GRADCAPS_EPS = 1e-2        # Grad-CAPS displacement normalization epsilon (Eq.18)


@dataclass
class CapsL2Config:
    """CAPS as in the paper (Mysore 2021): D = ||.||_2 NOT squared, temporal+spatial."""
    lambda_t: float = 0.05             # temporal weight ||mu(s_t)-mu(s_{t+1})||_2
    lambda_s: float = 0.05             # spatial weight  ||mu(s)-mu(s+eps)||_2


@dataclass
class GradCapsConfig:
    lambda_gc: float = 0.02            # weight of the temporal Grad-CAPS term
    lambda_s: float = 0.05             # companion spatial term


@dataclass
class JacxConfig:
    """EXACT Action-Jacobian penalty (Xie et al. 2026, arXiv:2602.18312): w*||dmu/ds||_F^2
    via autodiff."""
    w: float = 5e-4


@dataclass
class SivaConfig:
    """Faithful port of the reward-side penalty of Sivashangaran 2024 (arXiv:2402.05066 Eq.5):
    r -= K when omega_prev*omega_curr < 0 (training env only; no penalty in evaluation). Not included in this repo."""
    K: float = 0.02


@dataclass
class AZonlyConfig:
    """AZ sign penalty without a backbone."""
    lambda_zig: float = 0.25


@dataclass
class AZSConfig:
    """AZS: spatial (sampling) backbone + gated AZ sign penalty."""
    lambda_s: float = 0.4              # spatial backbone
    lambda_zig: float = 0.5            # sign-penalty


@dataclass
class AZSXConfig:
    """AZSX: exact Jacobian backbone (w*||dmu/ds||_F^2) + AZ sign penalty; w equals JacxConfig.w."""
    w: float = 5e-4
    lambda_zig: float = 0.25


@dataclass
class AZSL2Config:
    lambda_t: float = 0.05
    lambda_s: float = 0.05
    lambda_zig: float = 0.75


@dataclass
class AZSGConfig:
    lambda_gc: float = 0.02
    lambda_s: float = 0.05
    lambda_zig: float = 0.5


# =====================================================================================
# TRAINING / EVALUATION / METRICS
# =====================================================================================
@dataclass
class TrainEvalConfig:
    """Training and evaluation protocol of the 2D env."""
    total_steps: int = 300_000         # env steps per run
    eval_every: int = 10_000           # eval cadence [steps] -> 30 checkpoints
    eval_episodes: int = 100           # deterministic eval episodes per checkpoint
    eval_seed: int = 777               # base; grid uses 777+1000+k per checkpoint (paired)
    reward_type: str = "sparse"        # 'sparse' (+1/-1) | 'dense'
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5])
    # --- METRIC options (affect full_eval) ---
    zig_gap_tau: float = 0.2           # gap-zigzag threshold (SWRR; Markkula 2006)
    lowpass_enabled: bool = False      # ON => action signal is low-pass filtered before metrics
    lowpass_hz: float = 1.0            # cutoff [Hz]; must be < Nyquist (1/(2*dt) = 2.5 Hz)
    export_raw_actions: bool = True    # not used by this repo's training path
    # sensor noise during evaluation (off by default)
    eval_obs_noise_enabled: bool = False
    eval_obs_noise: float = 0.05       # sensor noise std (default = training spatial sigma 0.05)


@dataclass
class ComputeConfig:
    device: str = "cpu"                # 'cpu' | 'cuda' (fallback cpu)
    n_workers: int = 0                 # unused (one run = one process)


@dataclass
class Paths:
    results_dir: str = "results"
    models_dir: str = "models"


# =====================================================================================
# METHOD LIST  --  `params` = parameters of each method (attrs of its dataclass)
# =====================================================================================
@dataclass(frozen=True)
class ParamSpec:
    attr: str                          # field name in the method dataclass
    label: str                         # label
    lo: float
    hi: float
    step: float
    decimals: int = 3


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    color: str
    cfg_attr: str                      # config attribute name in AppConfig ('' = no params)
    params: tuple = ()                 # tuple[ParamSpec, ...]
    uses_her: bool = True
    note: str = ""


METHODS: dict[str, MethodSpec] = {
    "PPO":      MethodSpec("PPO", "PPO", "0.45", "", (), uses_her=False,
                           note="PPO without smoothing"),
    "HER":      MethodSpec("HER", "PPO+HER", "tab:red", "", (),
                           note="PPO+HER on-policy (Crowder 2024)"),
    "CAPSL2":   MethodSpec("CAPSL2", "CAPS-L2", "tab:green", "capsl2", (
                    ParamSpec("lambda_t", "λ_T (temporal)", 0.0, 1.0, 0.01),
                    ParamSpec("lambda_s", "λ_S (spatial)", 0.0, 1.0, 0.01)),
                           note="CAPS, D = ||.||2 (Mysore 2021)"),
    "GRADCAPS": MethodSpec("GRADCAPS", "Grad-CAPS", "olive", "gradcaps", (
                    ParamSpec("lambda_gc", "λ_gc (normalized 2nd order)", 0.0, 0.5, 0.01),
                    ParamSpec("lambda_s", "λ_S (spatial)", 0.0, 1.0, 0.01)),
                           note="Grad-CAPS (Lee 2024, Eq. 18)"),
    "JACX":     MethodSpec("JACX", "JACX (exact Jacobian)", "tab:brown", "jacx", (
                    ParamSpec("w", "w (weight of ||J||²_F)", 0.0, 0.01, 0.0001, 5),),
                           note="exact Action-Jacobian (Xie 2026)"),
    "SIVA":     MethodSpec("SIVA", "SIVA (reward-side)", "tab:gray", "siva", (
                    ParamSpec("K", "K (reward penalty)", 0.0, 0.5, 0.01),),
                           note="reward penalty (Sivashangaran 2024, Eq. 5)"),
    "AZONLY":   MethodSpec("AZONLY", "AZ-only (ours)", "gold", "azonly", (
                    ParamSpec("lambda_zig", "λ_zig", 0.0, 2.0, 0.05),),
                           note="AZ sign penalty without backbone"),
    "AZS":      MethodSpec("AZS", "AZS (ours)", "tab:orange", "azs", (
                    ParamSpec("lambda_s", "λ_S (spatial backbone)", 0.0, 1.0, 0.05),
                    ParamSpec("lambda_zig", "λ_zig", 0.0, 2.0, 0.05)),
                           note="spatial backbone + AZ"),
    "AZSX":     MethodSpec("AZSX", "AZSX (ours)", "crimson", "azsx", (
                    ParamSpec("w", "w (exact Jacobian)", 0.0, 0.01, 0.0001, 5),
                    ParamSpec("lambda_zig", "λ_zig", 0.0, 2.0, 0.05)),
                           note="exact Jacobian + AZ"),
    "AZSL2":    MethodSpec("AZSL2", "AZSL2 (ours)", "teal", "azsl2", (
                    ParamSpec("lambda_t", "λ_T", 0.0, 1.0, 0.01),
                    ParamSpec("lambda_s", "λ_S", 0.0, 1.0, 0.01),
                    ParamSpec("lambda_zig", "λ_zig", 0.0, 2.0, 0.05)),
                           note="CAPS-L2 + AZ"),
    "AZSG":     MethodSpec("AZSG", "AZSG = Grad-CAPS + AZ (ours)", "tab:pink", "azsg", (
                    ParamSpec("lambda_gc", "λ_gc (normalized 2nd order)", 0.0, 0.5, 0.01),
                    ParamSpec("lambda_s", "λ_S (spatial)", 0.0, 1.0, 0.01),
                    ParamSpec("lambda_zig", "λ_zig", 0.0, 2.0, 0.05)),
                           note="Grad-CAPS + AZ"),
}
METHOD_ORDER: list[str] = ["PPO", "HER", "CAPSL2", "GRADCAPS", "JACX", "SIVA",
                           "AZONLY", "AZS", "AZSX", "AZSL2", "AZSG"]


# =====================================================================================
# TOP-LEVEL APP CONFIG
# =====================================================================================
@dataclass
class AppConfig:
    """Combined configuration; AppConfig() = default values."""
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    her: HERConfig = field(default_factory=HERConfig)
    capsl2: CapsL2Config = field(default_factory=CapsL2Config)
    gradcaps: GradCapsConfig = field(default_factory=GradCapsConfig)
    jacx: JacxConfig = field(default_factory=JacxConfig)
    siva: SivaConfig = field(default_factory=SivaConfig)
    azonly: AZonlyConfig = field(default_factory=AZonlyConfig)
    azs: AZSConfig = field(default_factory=AZSConfig)
    azsx: AZSXConfig = field(default_factory=AZSXConfig)
    azsl2: AZSL2Config = field(default_factory=AZSL2Config)
    azsg: AZSGConfig = field(default_factory=AZSGConfig)
    train: TrainEvalConfig = field(default_factory=TrainEvalConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    paths: Paths = field(default_factory=Paths)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AppConfig":
        return cls(
            env=EnvConfig(**d.get("env", {})), ppo=PPOConfig(**d.get("ppo", {})),
            her=HERConfig(**d.get("her", {})),
            capsl2=CapsL2Config(**d.get("capsl2", {})),
            gradcaps=GradCapsConfig(**d.get("gradcaps", {})),
            jacx=JacxConfig(**d.get("jacx", {})), siva=SivaConfig(**d.get("siva", {})),
            azonly=AZonlyConfig(**d.get("azonly", {})), azs=AZSConfig(**d.get("azs", {})),
            azsx=AZSXConfig(**d.get("azsx", {})), azsl2=AZSL2Config(**d.get("azsl2", {})),
            azsg=AZSGConfig(**d.get("azsg", {})),
            train=TrainEvalConfig(**d.get("train", {})),
            compute=ComputeConfig(**d.get("compute", {})), paths=Paths(**d.get("paths", {})),
        )

    def method_params(self, key: str) -> dict[str, Any]:
        """Numeric params of method `key` (its dataclass as a dict; {} for PPO/HER)."""
        spec = METHODS[key]
        return asdict(getattr(self, spec.cfg_attr)) if spec.cfg_attr else {}


# ---- method-name helpers + ABLATION VARIANTS ("BASE[attr=val]") ----
_VARIANT_COLORS = ["#e377c2", "#17becf", "#bcbd22", "#9467bd", "#8c564b",
                   "#ff7f0e", "#2ca02c", "#d62728"]


def make_variant_name(base: str, attr: str, val: float) -> str:
    return f"{base}[{attr}={val:g}]"


def split_variant(name: str) -> tuple[str, dict]:
    """'AZS[lambda_zig=0.25]' -> ('AZS', {'lambda_zig': 0.25}); plain name -> (name, {})."""
    if "[" not in name or not name.endswith("]"):
        return name, {}
    base, body = name.split("[", 1)
    out = {}
    for part in body[:-1].split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return base, out


def method_meta(name: str) -> tuple[str, str]:
    """(label, color) for ANY method name, including ablation variants & foreign imported names."""
    if name in METHODS:
        s = METHODS[name]
        return s.label, s.color
    base, _ = split_variant(name)
    if base in METHODS:                       # ablation variant: stable color from the palette
        h = sum(ord(c) for c in name)
        return name, _VARIANT_COLORS[h % len(_VARIANT_COLORS)]
    return name, "#9aa6b1"


def auto_workers() -> int:
    try:
        return max(1, (os.cpu_count() or 4) - 2)
    except Exception:
        return 4
