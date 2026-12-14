# -*- coding: utf-8 -*-
"""Robustness tests of a frozen model: lidar noise (A), action delay (B), low wheel-floor friction (C), and 10 Hz
control (F10).

Each condition uses the same 300 test episodes as test C (the nominal test; episode seeds 777000-777299) and changes
only one factor. The model is not retrained. The executed action = clip(policy mean), as in test C.

  A    lidar noise sigma = max(1 cm; 3.5 % x range), only on rays that hit an object
  B    action delay 0.1 s (100 physics steps of 1 ms)
  C    wheel-floor friction coefficient 0.6 (nominal 1.0)
  F10  policy called every 0.1 s, episode limit kept at 40 s (400 steps)

Usage (from the repo root):
  python run_robustness.py --model <..._final.zip> --reward dense01 --method AZCAPS --map hard79 --seed 101 \
      --condition A B C F10
Output: <--out>/<model file name without _final>/<condition_id>_r0.json and .npz
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.setdefault('BB_RESULTS_DIR', str(ROOT / 'results'))
for _env_var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_env_var] = '1'
sys.path.insert(0, str(ROOT / 'src' / 'backbone'))
import locations as J  # noqa: E402

CONDITIONS = {
    'A': dict(id='A_lidar_rel3p5', sigma_m=0.0, sigma_rel=0.035, sigma_min_m=0.01, delay_seconds=0.0, friction=1.0, repeats=1),
    'B': dict(id='B_delay_0p1', sigma_m=0.0, delay_seconds=0.1, friction=1.0, repeats=1),
    'C': dict(id='C_friction_0p6', sigma_m=0.0, delay_seconds=0.0, friction=0.6, repeats=1),
    'F10': dict(id='F10_control_10hz', sigma_m=0.0, delay_seconds=0.0, friction=1.0, control_hz=10, repeats=1),
}
NOISE_SEED_BASE = 20261027
SEED_EPISODE = list(range(777000, 777300))
OUT = ROOT / 'results' / 'robustness'


def write(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for attempt in range(50):
        try:
            os.replace(temp, p)
            break
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.25))

def library():
    import torch
    torch.set_num_threads(1)
    US = J.import_eval_utils()
    T = J.prepare_T()
    return (US, T)

class Disturbance:

    def __init__(self, env, condition):
        import numpy as np
        import mujoco
        self.env = env
        self.c = condition
        self.clean = env.lidar_physical
        self.rng = np.random.default_rng(0)
        self.last_clean = None
        self.last_noisy = None
        self.history = []
        self.in_step = False
        self.verify_controls = False
        self.delay_ticks = round(condition['delay_seconds'] / env.timestep)
        if abs(self.delay_ticks * env.timestep - condition['delay_seconds']) > 1e-12:
            raise ValueError('Delay is not a multiple of the physics timestep')
        self.old_callback = env.cb_substep
        self.old_obs = env.simk._get_obs
        if self.old_callback is not None:
            raise RuntimeError('Physics callback is already in use')
        env.cb_substep = self.tick if self.delay_ticks else None
        env.simk._get_obs = self.observation
        self.ids = [int(mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_GEOM, name)) for name in ('floor', 'wheel_left_g', 'wheel_right_g')]
        if min(self.ids) < 0:
            raise RuntimeError('Wheel/floor geoms not found')
        self.original = env.m.geom_friction.copy()
        env.m.geom_friction[self.ids, 0] = condition['friction']
        self.contact_mu = set()
        self.wheel_dof = [int(env.m.jnt_dofadr[mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in ('wheel_left_j', 'wheel_right_j')]
        env.simk._raycast = self.sensor

    def sensor(self):
        import numpy as np
        clean = self.clean().copy()
        sigma = self.c['sigma_m']
        rel = self.c.get('sigma_rel', 0.0)
        if rel:
            hit = clean < self.env._lf_max - 1e-09
            s = np.maximum(self.c.get('sigma_min_m', 0.0), rel * clean)
            z = self.rng.normal(0, 1, len(clean))
            noisy = clean.copy()
            noisy[hit] = np.clip(clean[hit] + s[hit] * z[hit], 0, self.env._lf_max)
        elif sigma:
            noisy = np.clip(clean + self.rng.normal(0, sigma, len(clean)), 0, self.env._lf_max)
        else:
            noisy = clean.copy()
        self.last_clean = clean
        self.last_noisy = noisy
        return noisy

    def reset(self, seed, rep):
        import numpy as np
        self.rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED_BASE, seed, rep]))
        self.history = []
        self.in_step = False
        self.total_ticks = 0
        self.checked_ticks = 0
        obs = self.env.reset(seed=seed)
        self.epoch = float(self.env.d.time)
        return obs

    def action_at(self, ticks):
        import numpy as np
        index = (ticks - self.delay_ticks) // self.env.n_sub
        return self.history[index] if index >= 0 else np.array([-1.0, 0.0], dtype=np.float32)

    def control(self, action):
        import numpy as np
        a = np.asarray(action, dtype=float)
        return np.asarray(self.env.cmd_wheel((a[0] + 1) * 0.5 * self.env.v_max, a[1] * self.env.omega_max)) * self.env.ctrl_factor

    def observation(self):
        if self.in_step:
            self.env.prev_a = self.end_action.copy()
            self.env.simk.prev_a = self.end_action.copy()
        return self.old_obs()

    def apply(self, requested):
        self.history.append(requested.copy())
        self.in_step = True
        self.local_ticks = 0
        start = (len(self.history) - 1) * self.env.n_sub
        self.start_action = self.action_at(start).copy()
        self.end_action = self.action_at(start + self.env.n_sub - 1).copy()
        self.split_ticks = self.delay_ticks % self.env.n_sub
        return self.start_action

    def tick(self, env):
        if not self.in_step:
            return
        if self.verify_controls:
            import numpy as np
            index = int(round((env.d.time - self.epoch) / env.timestep)) - 1
            expected = self.control(self.action_at(index))
            if not np.allclose(env.d.ctrl, expected, rtol=0, atol=1e-12):
                raise RuntimeError('Wrong physics delay at tick ' + str(index))
            self.checked_ticks += 1
        self.local_ticks += 1
        self.total_ticks += 1
        if self.split_ticks and self.local_ticks == self.split_ticks:
            env.d.ctrl[:] = self.control(self.end_action)

    def contacts(self):
        floor, left, right = self.ids
        for contact in self.env.d.contact:
            if {int(contact.geom1), int(contact.geom2)} in ({floor, left}, {floor, right}):
                value = float(contact.friction[0])
                self.contact_mu.add(round(value, 8))
                if abs(value - self.c['friction']) > 1e-09:
                    raise RuntimeError('Effective contact friction does not match')

    def close(self):
        self.env.simk._raycast = self.clean
        self.env.m.geom_friction[:] = self.original
        self.env.cb_substep = self.old_callback
        self.env.simk._get_obs = self.old_obs

def evaluate(model, env, entry, condition, rep, seeds, destination, parity=False):
    import numpy as np
    import torch
    import eval_metrics as MC
    hz = int(condition.get('control_hz', 5))
    set_hz(env, hz)
    MC.DT = env.dt
    started = time.monotonic()
    dist = Disturbance(env, condition)
    dist.verify_controls = bool(entry.get('check_control'))
    poses = []
    executed = []
    requested = []
    raw = []
    body = []
    wheels = []
    rewards = []
    observations = []
    clean_rays = []
    noisy_rays = []
    offsets = [0]
    starts = []
    goals = []
    angles = []
    outcomes = []
    returns = []
    physical = []
    ends = []
    tick_checks = 0
    try:
        for index, seed in enumerate(seeds):
            obs, _ = dist.reset(seed, rep)
            starts.append(env.simk.pos.copy())
            goals.append(env.simk.goal.copy())
            angles.append(float(env.simk.theta))
            total = 0.0
            for step in range(env.max_steps):
                observations.append(obs.copy())
                clean_rays.append(dist.last_clean.copy())
                noisy_rays.append(dist.last_noisy.copy())
                act, _ = model.predict(obs, deterministic=True)
                with torch.no_grad():
                    tensor = torch.as_tensor(obs, device=model.policy.device).reshape(1, -1)
                    mu = model.policy.get_distribution(tensor).distribution.mean.detach().cpu().numpy()[0]
                if not np.array_equal(act, np.clip(mu, -1, 1)):
                    raise RuntimeError('Action is not clip(mean)')
                applied = dist.apply(act)
                next_obs, reward, terminated, truncated, info = env.step(applied)
                dist.in_step = False
                ends.append(dist.end_action.copy())
                dist.contacts()
                event = info.get('event')
                if event == 'collision' and reward != -1:
                    raise RuntimeError('Collision reward changed')
                if event == 'goal' and reward != 1:
                    raise RuntimeError('Success reward changed')
                poses.append([*env.simk.pos, float(env.simk.theta)])
                executed.append(applied)
                requested.append(act)
                raw.append(mu)
                body.append([info['v_achieved'], info['w_achieved']])
                wheels.append(env.d.qvel[dist.wheel_dof].copy())
                rewards.append(float(reward))
                total += reward
                obs = next_obs
                if terminated or truncated:
                    outcomes.append(MC.OUTCOME_CODES[event or 'timeout'])
                    returns.append(float(total))
                    break
            else:
                raise RuntimeError('Episode did not terminate at the step limit')
            offsets.append(len(poses))
            physical_episode = env.episode_physics_summary()
            if dist.split_ticks:
                for k in list(physical_episode):
                    if 'cmd' in k or 'error' in k or k == 'n_step_wheel_exceed_w0':
                        physical_episode.pop(k)
            physical.append(physical_episode)
            tick_checks += dist.checked_ticks
            if index % 25 == 0:
                write(OUT / 'status' / f"{entry['id']}.json", dict(status='EVALUATING', condition=condition['id'], rep=rep, episode=index + 1, total=len(seeds), pid=os.getpid()))
        arrays = dict(offsets=np.asarray(offsets, np.int64), seed=np.asarray(seeds, np.int64), start=np.asarray(starts, np.float64), goal=np.asarray(goals, np.float64), theta0=np.asarray(angles, np.float64), outcome=np.asarray(outcomes, np.int8), ret=np.asarray(returns, np.float64), pose=np.asarray(poses, np.float32), a_executed=np.asarray(executed, np.float32), a_requested=np.asarray(requested, np.float32), a_final_interval=np.asarray(ends, np.float32), split_tick=np.asarray(dist.split_ticks), physics_dt=np.asarray(env.timestep), a_raw=np.asarray(raw, np.float32), v_achieved=np.asarray(body, np.float32)[:, 0], w_achieved=np.asarray(body, np.float32)[:, 1], wheel_velocity=np.asarray(wheels, np.float32), reward=np.asarray(rewards, np.float64), obs=np.asarray(observations, np.float32), lidar_clean_m=np.asarray(clean_rays, np.float32), lidar_noise_m=np.asarray(noisy_rays, np.float32))
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination.with_suffix('.npz'), **arrays)
        episodes, aggregate = MC.from_npz(destination.with_suffix('.npz'))
        requested_trace = dict(arrays, a_executed=arrays['a_requested'])
        requested_aggregate = MC.aggregate(MC.per_episode(requested_trace))
        body_z = 0
        body_jerks = []
        for i in range(len(seeds)):
            lo, hi = offsets[i:i + 2]
            omega = arrays['w_achieved'][lo:hi]
            body_z += MC.gap_reversals(omega)
            if len(omega) > 2:
                body_jerks.append(float(np.mean(np.abs(np.diff(omega, n=2))) / env.dt ** 2))
        for i in range(len(seeds)):
            lo, hi = offsets[i:i + 2]
            q = arrays['a_requested'][lo:hi]
            for j in range(len(q)):
                for tick, key in [(j * env.n_sub, 'a_executed'), ((j + 1) * env.n_sub - 1, 'a_final_interval')]:
                    source = (tick - dist.delay_ticks) // env.n_sub
                    expected = q[source] if source >= 0 else np.array([-1.0, 0.0], np.float32)
                    if not np.array_equal(expected, arrays[key][lo + j]):
                        raise RuntimeError('Delay trace does not match the physics timing')
        if not dist.contact_mu:
            raise RuntimeError('No wheel-floor contact recorded')
        result = dict(status='ok', model=entry, condition=condition, rep=rep, episode_seeds=seeds, n_episodes=len(seeds), episode=episodes, aggregate=aggregate, aggregate_requested_actions=requested_aggregate, physical=physical, verified_physics_ticks=tick_checks, metric_note='aggregate: actions applied at the start of the interval; aggregate_requested_actions: metrics of the actions requested by the policy (before the delay), for comparison with the nominal test. The start/end traces and split_tick record the action switch within the interval.', body_metrics=dict(Z_gap_per100=100 * body_z / len(poses), angular_jerk_mean_rad_s3=float(np.mean(body_jerks)) if body_jerks else None), effective_contact_friction=sorted(dist.contact_mu), raw_noise_rms_m=float(np.sqrt(np.mean((arrays['lidar_noise_m'] - arrays['lidar_clean_m']) ** 2))), duration_seconds=time.monotonic() - started, n_steps=len(poses), training=False, parity_checked=parity, control=dict(hz=hz, dt=env.dt, n_sub=env.n_sub, max_steps=env.max_steps, note='Z_sign_100 per 100 control steps; to compare frequencies: per second = Z_sign_100/(100*dt)'))
        write(destination, result)
        return result
    finally:
        dist.close()
        set_hz(env, 5)
        MC.DT = 0.2

def load_model(entry):
    US, T = library()
    data, _ = US.data_model(str(Path(entry['model'])))
    if int(data['seed']) != entry['seed']:
        raise RuntimeError('model seed differs from --seed')
    policy = US.load_policy(str(Path(entry['model'])), 'HER')
    env = T._BK.create_env('mj', entry['map'], 777000, entry['scheme'], lidar='lf')
    if (env.dt, env.max_steps, env.n_sub) != (0.2, 200, 200):
        raise RuntimeError('Control frequency/episode limit differs')
    return (policy, env)

def set_hz(env, hz):
    dt = {5: 0.2, 10: 0.1}[hz]
    n_sub = int(round(dt / env.timestep))
    if abs(n_sub * env.timestep - dt) > 1e-12:
        raise ValueError('control dt is not a multiple of the physics timestep')
    env.dt = dt
    env.n_sub = n_sub
    env.max_steps = int(round(40.0 / dt))
    env.simk.dt = dt
    env.simk.max_steps = env.max_steps

def main():
    global OUT
    ap = argparse.ArgumentParser(description='robustness test of one frozen model (A/B/C/F10)')
    ap.add_argument('--model', required=True, help='final model file (*_final.zip)')
    ap.add_argument('--reward', dest="scheme", required=True, choices=('dense01', 'dense', 'sparse'))
    ap.add_argument('--method', dest="method_name", metavar="METHOD", required=True, help='model method (recorded only)')
    ap.add_argument('--map', dest="map_name", required=True, choices=('env60', 'hard71', 'hard79'))
    ap.add_argument('--seed', required=True, type=int, help='training seed of the model')
    ap.add_argument('--condition', dest="condition", nargs='+', default=['A', 'B', 'C', 'F10'], choices=sorted(CONDITIONS))
    ap.add_argument('--out', dest="out", metavar="OUT", default=str(OUT), help='results folder')
    ap.add_argument('--check-control', dest="check_control", action='store_true', help='re-check the applied action at every physics step (slower)')
    a = ap.parse_args()
    OUT = Path(a.out).resolve()
    p_model = Path(a.model).resolve()
    name = p_model.stem[:-len('_final')] if p_model.stem.endswith('_final') else p_model.stem
    entry = dict(id=name, model=str(p_model), seed=a.seed, map=a.map_name, scheme=a.scheme, arm=a.method_name, check_control=a.check_control)
    model, env = load_model(entry)
    for k in a.condition:
        c = CONDITIONS[k]
        result_path = OUT / entry['id'] / ('%s_r0.json' % c['id'])
        r = evaluate(model, env, entry, c, 0, SEED_EPISODE, result_path)
        g = r['aggregate']
        print('%-18s success %.3f  collision %.3f  timeout %.3f  -> %s' % (c['id'], g['success'], g['collision'], g['timeout'], result_path))


if __name__ == '__main__':
    main()
