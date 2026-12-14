"""Observation noise for training and evaluation (structured and uniform models). Inactive in the paper runs."""
from __future__ import annotations

import numpy as np
import gymnasium as gym

TAG_RNG = 5005           # separates the training-noise RNG stream from other uses of the same seed number
EVAL_NOISE_SEED = 90000  # = EVAL_BASE in train.py

NOISE_MODELS = ("structured", "uniform")
NOISE_DEFINITIONS = {
    "structured": ("idx 0-9 lidar + N(0,s_lidar) then clip [0,1]; idx 10-11 action left UNTOUCHED; "
                    "idx 12-13 goal vector/size + N(0,s_pos); idx 14 heading/pi + N(0,s_head) wrapped to [-1,1]; "
                    "idx 15 bearing RECOMPUTED = wrap(atan2(idx13, idx12) - idx14*pi)/pi"),
    "uniform": "noisy_obs = float32(obs) + float32(N(0, sigma^2)) on all 16 components, no clip",
}


def train_noise_rng(seed: int, idx: int) -> np.random.Generator:
    return np.random.default_rng([TAG_RNG, int(seed), int(idx)])


def make_noise_spec(model: str, sigma: float = 0.0, s_lidar: float = 0.0, s_pos: float = 0.0, s_head: float = 0.0):
    """Noise spec: a dict, or None when all sigmas are 0 (-> NO wrapper / clean eval = original behavior).
        {"model": "structured", "s_lidar", "s_pos", "s_head"}   |   {"model": "uniform", "sigma"}"""
    if model == "structured":
        s = dict(model="structured", s_lidar=float(s_lidar), s_pos=float(s_pos), s_head=float(s_head))
        return s if (s["s_lidar"] > 0 or s["s_pos"] > 0 or s["s_head"] > 0) else None
    if model == "uniform":
        return dict(model="uniform", sigma=float(sigma)) if float(sigma) > 0 else None
    raise ValueError("unknown noise model: " + repr(model) + " (choices " + str(NOISE_MODELS) + ")")


# ================================================================================================
# STRUCTURED FORMULA
# ================================================================================================
def wrap_angle(x):
    """wrap radians to [-pi, pi]."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def perturb_structured(obs, rng, s_lidar, s_pos, s_head):
    """Structured noise on one observation; rng and s_* are passed in as arguments."""
    o = np.asarray(obs, np.float32).copy()
    if s_lidar > 0:                                       # free channel: lidar
        o[0:10] = np.clip(o[0:10] + rng.normal(0.0, s_lidar, 10), 0.0, 1.0)
    if s_pos > 0:                                         # free channel: goal vector
        o[12:14] = o[12:14] + rng.normal(0.0, s_pos, 2)
    if s_head > 0:                                        # free channel: heading
        o[14] = ((o[14] + rng.normal(0.0, s_head) + 1.0) % 2.0) - 1.0
    # DEPENDENT channel: bearing is always re-derived from idx 12, 13, 14
    o[15] = wrap_angle(np.arctan2(float(o[13]), float(o[12]))
                       - float(o[14]) * np.pi) / np.pi
    return o.astype(np.float32)


def bearing_from(o):
    """bearing (units of pi, float32) computed from idx 12-14 of an obs with the perturb_structured formula."""
    return np.float32(wrap_angle(np.arctan2(float(o[13]), float(o[12])) - float(o[14]) * np.pi) / np.pi)


def wrapped_diff(a, b):
    """a - b for quantities in units of pi that wrap to [-1, 1] (heading, bearing)."""
    return ((np.asarray(a, np.float64) - np.asarray(b, np.float64) + 1.0) % 2.0) - 1.0


class StructuredNoisyPolicy:
    """Noisy policy for EVALUATION: injects structured noise
    BEFORE predict. Created ANEW for each evaluation -> RNG default_rng(seed) restarts for every 100 episodes."""

    def __init__(self, pol, s_lidar, s_pos, s_head, seed=EVAL_NOISE_SEED):
        self.pol = pol
        self.s_lidar, self.s_pos, self.s_head = float(s_lidar), float(s_pos), float(s_head)
        self.rng = np.random.default_rng(seed)
        self.active = (self.s_lidar > 0) or (self.s_pos > 0) or (self.s_head > 0)
        self.n_call = 0

    def perturb(self, obs):
        return perturb_structured(obs, self.rng, self.s_lidar, self.s_pos, self.s_head)

    def predict(self, obs, deterministic=True, **kw):
        self.n_call += 1
        return self.pol.predict(self.perturb(obs), deterministic=deterministic, **kw)


# ================================================================================================
# TRAINING WRAPPER -- UNIFORM MODEL
# ================================================================================================
class TrainObsNoise(gym.ObservationWrapper):
    """noisy_obs = float32(obs) + float32(N(0, sigma^2)) per component, on every reset and every step."""

    def __init__(self, env, sigma: float, seed: int, idx: int):
        super().__init__(env)
        self.sigma = float(sigma)
        self.seed_run = int(seed)
        self.idx = int(idx)
        self.rng = train_noise_rng(seed, idx)
        # cheap diagnostics: last obs before/after noise + difference statistics
        self.last_clean_obs = None
        self.obs_noise_last = None
        self.n_obs = 0
        self._s1 = None
        self._s2 = None
        self._max_abs = None

    def observation(self, observation):
        o = np.asarray(observation, np.float32)
        out = o + self.rng.normal(0.0, self.sigma, size=np.shape(o)).astype(np.float32)
        self.last_clean_obs = o.copy()
        self.obs_noise_last = out.copy()
        d = out.astype(np.float64) - o.astype(np.float64)
        if self._s1 is None:
            self._s1 = np.zeros(d.shape, np.float64)
            self._s2 = np.zeros(d.shape, np.float64)
            self._max_abs = np.zeros(d.shape, np.float64)
        self.n_obs += 1
        self._s1 += d
        self._s2 += d * d
        np.maximum(self._max_abs, np.abs(d), out=self._max_abs)
        return out

    def stats(self) -> dict:
        """mean/std/max |noisy_obs - clean_obs| per component since the env was created."""
        if not self.n_obs:
            return dict(sigma=self.sigma, seed_run=self.seed_run, idx=self.idx, n_obs=0)
        m = self._s1 / self.n_obs
        sd = np.sqrt(np.maximum(self._s2 / self.n_obs - m * m, 0.0))
        return dict(sigma=self.sigma, seed_run=self.seed_run, idx=self.idx, n_obs=int(self.n_obs),
                    mean=[float(x) for x in m], std_dev=[float(x) for x in sd],
                    max_abs=[float(x) for x in self._max_abs])


# ================================================================================================
# TRAINING WRAPPER -- STRUCTURED MODEL
# ================================================================================================
class StructuredObsNoise(gym.ObservationWrapper):
    """perturb_structured on every reset and step obs (terminal obs included); RNG default_rng([TAG_RNG, seed, idx]).

    Diagnostics for the noise note noise\\<run>.json: mean/std/max |noisy_obs - clean_obs| per component
    (idx 14 and 15 use the WRAPPED difference), counts of lidar values clipped at 0 / at 1, min/max noisy lidar,
    max |noisy - clean idx 10-11| (must be 0), max |idx 15 - bearing from noisy idx 12-14| (must be 0),
    count of wrapped headings."""

    def __init__(self, env, s_lidar: float, s_pos: float, s_head: float, seed: int, idx: int):
        super().__init__(env)
        self.s_lidar, self.s_pos, self.s_head = float(s_lidar), float(s_pos), float(s_head)
        self.seed_run = int(seed)
        self.idx = int(idx)
        self.rng = train_noise_rng(seed, idx)
        self.last_clean_obs = None
        self.obs_noise_last = None
        self.n_obs = 0
        self._s1 = np.zeros(16, np.float64)
        self._s2 = np.zeros(16, np.float64)
        self._max_abs = np.zeros(16, np.float64)
        self.n_lidar_0 = 0
        self.n_lidar_1 = 0
        self.lidar_min = float("inf")
        self.lidar_max = float("-inf")
        self.max_diff_action = 0.0
        self.max_bearing_formula_diff = 0.0
        self.n_heading_wrapped = 0

    def observation(self, observation):
        o = np.asarray(observation, np.float32)
        out = perturb_structured(o, self.rng, self.s_lidar, self.s_pos, self.s_head)
        self.last_clean_obs = o.copy()
        self.obs_noise_last = out.copy()
        d = out.astype(np.float64) - o.astype(np.float64)
        d[14] = wrapped_diff(out[14], o[14])
        d[15] = wrapped_diff(out[15], o[15])
        self.n_obs += 1
        self._s1 += d
        self._s2 += d * d
        np.maximum(self._max_abs, np.abs(d), out=self._max_abs)
        L = out[0:10]
        self.n_lidar_0 += int(np.sum(L == 0.0))
        self.n_lidar_1 += int(np.sum(L == 1.0))
        self.lidar_min = min(self.lidar_min, float(L.min()))
        self.lidar_max = max(self.lidar_max, float(L.max()))
        self.max_diff_action = max(self.max_diff_action, float(np.abs(d[10:12]).max()))
        self.max_bearing_formula_diff = max(self.max_bearing_formula_diff,
                                            float(abs(wrapped_diff(out[15], bearing_from(out)))))
        if abs(float(out[14]) - float(o[14])) > 1.0:          # jump across +-1 -> wrapping occurred
            self.n_heading_wrapped += 1
        return out

    def stats(self) -> dict:
        d = dict(model="structured", s_lidar=self.s_lidar, s_pos=self.s_pos, s_head=self.s_head,
                 seed_run=self.seed_run, idx=self.idx, n_obs=int(self.n_obs))
        if not self.n_obs:
            return d
        m = self._s1 / self.n_obs
        sd = np.sqrt(np.maximum(self._s2 / self.n_obs - m * m, 0.0))
        d.update(mean=[float(x) for x in m], std_dev=[float(x) for x in sd],
                 max_abs=[float(x) for x in self._max_abs],
                 note_delta="noisy_obs - clean_obs; idx 14 and 15 use the wrapped difference ((a-b+1) mod 2) - 1",
                 n_lidar_clipped_0=int(self.n_lidar_0), n_lidar_clipped_1=int(self.n_lidar_1),
                 lidar_noisy_min=float(self.lidar_min), lidar_noisy_max=float(self.lidar_max),
                 max_abs_diff_idx10_11=float(self.max_diff_action),
                 max_abs_diff_idx15_vs_formula=float(self.max_bearing_formula_diff),
                 n_heading_wrapped=int(self.n_heading_wrapped))
        return d


def wrap_train(env, noise_spec, seed: int, idx: int):
    """attach the training-noise wrapper for the spec (None -> env returned as is, WITHOUT a wrapper)."""
    if noise_spec is None:
        return env
    if noise_spec["model"] == "structured":
        return StructuredObsNoise(env, noise_spec["s_lidar"], noise_spec["s_pos"], noise_spec["s_head"], seed, idx)
    if noise_spec["model"] == "uniform":
        return TrainObsNoise(env, noise_spec["sigma"], seed, idx)
    raise ValueError("unknown noise model: " + repr(noise_spec))


def find_noise(env):
    """Walk the wrapper chain (Monitor -> *ObsNoise -> GridNavEnv); None if not found."""
    e = env
    for _ in range(10):
        if isinstance(e, (TrainObsNoise, StructuredObsNoise)):
            return e
        e = getattr(e, "env", None)
        if e is None:
            return None
    return None
