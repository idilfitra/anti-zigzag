# -*- coding: utf-8 -*-
"""Wheel-motor energy of a frozen model on the 300 test episodes (Table III and Section V-E of the paper).

The policy runs as in the nominal test (test C) or in one robustness condition of run_robustness.py (A, B, C, F10);
the disturbance code is imported from run_robustness.py unchanged. A physics callback runs after every 1 ms step and
reads, for each wheel, the net motor torque and the wheel speed:

    tau   = actuator_force + qfrc_damper     (servo torque minus the back-EMF damping b * omega)
    omega = actuator_velocity

It adds the positive mechanical work max(tau * omega, 0) * dt of both wheels. Work with tau * omega < 0 (the motor
holding the wheel back) counts as zero: no energy goes back to the battery. The energy per metre of one model is

    E_m = sum of the work over all episodes / sum of the path lengths over all episodes      (J/m)

so failed episodes count as well. The path length of an episode is the distance from the start pose to the first
control-step pose plus the distances between consecutive control-step poses.

Motor model (src/sim/tb3_mujoco/): XL430-W250 at 12 V with stall torque 1.5 N m and no-load speed 61 rpm (6.39 rad/s),
back-EMF damping b = 1.5 / 6.39 = 0.235 N m s/rad, servo gain kv = 0.2 N m s/rad (DEFAULT_KV in tb3_world.py), and
rotor inertia reflected at the wheel 5e-3 kg m^2 (DEFAULT_ARMATURE, an estimate; --rotor-inertia changes it for one
run). E_m leaves out the copper loss of the windings. The output also gives the estimate k * sum(tau^2) * dt with
k = V * I_stall / tau_stall^2 (12 V, 1.4 A, 1.5 N m), which assumes a current proportional to the torque.

Usage (from the repo root):
  python measure_energy.py --model <..._final.zip> --reward dense01 --method AZCAPS --map hard79 --seed 101 \
      --condition nominal A B C F10
Output: <--out>/<model file name without _final>/<condition>.json (summary and per-episode values) and .npz (per step)
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src' / 'sim' / 'tb3_mujoco'))
import run_robustness as RR  # noqa: E402  (sets one BLAS thread and the results folder)

NOMINAL = dict(id='nominal', sigma_m=0.0, delay_seconds=0.0, friction=1.0, repeats=1)
CONDITIONS = dict(nominal=NOMINAL, **RR.CONDITIONS)
OUT = ROOT / 'results' / 'energy'


def measure(policy, env, condition, seeds, rotor_inertia=None):
    """Run the episodes of `seeds` under `condition` and return per-step and per-episode energy records."""
    import numpy as np
    import eval_metrics as MC
    m, d = env.m, env.d
    if m.nu != 2:
        raise RuntimeError('Expected two wheel actuators')
    dof = [int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in range(2)]
    b = float(env.mt['b'])
    if any(abs(float(m.dof_damping[k]) - b) > 1e-12 for k in dof):
        raise RuntimeError('Wheel joint damping differs from the back-EMF damping of the motor model')
    if rotor_inertia is not None:
        for k in dof:
            m.dof_armature[k] = rotor_inertia
    inertia = [float(m.dof_armature[k]) for k in dof]
    RR.set_hz(env, int(condition.get('control_hz', 5)))
    dist = RR.Disturbance(env, condition)
    dt = float(env.timestep)
    force, speed, damper = d.actuator_force, d.actuator_velocity, d.qfrc_damper
    rows = []                                     # per control step: step index, physics steps, sum tau^2 dt, work (J)
    acc = dict(k=-1, n=0, t2=0.0, work=0.0)
    current = dict(k=-1)

    def close():
        if acc['k'] >= 0:
            rows.append((acc['k'], acc['n'], acc['t2'] * dt, acc['work'] * dt))

    def record(_env):
        k = current['k']
        if k != acc['k']:
            close()
            acc.update(k=k, n=0, t2=0.0, work=0.0)
        tl, tr = force[0] + damper[dof[0]], force[1] + damper[dof[1]]
        acc['n'] += 1
        acc['t2'] += tl * tl + tr * tr
        pl, pr = tl * speed[0], tr * speed[1]
        acc['work'] += (pl if pl > 0 else 0.0) + (pr if pr > 0 else 0.0)

    previous = env.cb_substep                     # the action-delay callback of condition B, otherwise None

    def callback(e):
        record(e)
        if previous is not None:
            previous(e)

    env.cb_substep = callback
    poses, offsets, outcomes, starts = [], [0], [], []
    try:
        for seed in seeds:
            obs, _ = dist.reset(seed, 0)
            starts.append(np.asarray(env.simk.pos, np.float64).copy())
            for _step in range(env.max_steps):
                act, _ = policy.predict(obs, deterministic=True)
                applied = dist.apply(act)
                current['k'] = len(poses)
                obs, _reward, terminated, truncated, info = env.step(applied)
                dist.in_step = False
                dist.contacts()
                poses.append([*env.simk.pos, float(env.simk.theta)])
                if terminated or truncated:
                    outcomes.append(MC.OUTCOME_CODES[info.get('event') or 'timeout'])
                    break
            else:
                raise RuntimeError('Episode did not terminate at the step limit')
            offsets.append(len(poses))
        n_sub = int(env.n_sub)
        contact_mu = sorted(dist.contact_mu)
    finally:
        env.cb_substep = previous
        dist.close()
        RR.set_hz(env, 5)
    close()
    per_step = np.asarray(rows, np.float64)
    if len(per_step) != len(poses) or not np.array_equal(per_step[:, 0], np.arange(len(poses))):
        raise RuntimeError('Energy records do not match the control steps')
    if not np.all(per_step[:, 1] == n_sub):
        raise RuntimeError('A control step has a different number of physics steps')
    pose = np.asarray(poses, np.float32)
    start = np.asarray(starts, np.float64)
    offsets = np.asarray(offsets, np.int64)
    work, path = [], []
    for e in range(len(seeds)):
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        work.append(float(per_step[lo:hi, 3].sum()))
        xy = pose[lo:hi, :2].astype(np.float64)
        path.append(float(np.linalg.norm(xy[0] - start[e]) + np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))
    return dict(per_step=per_step, pose=pose, start=start, offsets=offsets, outcome=np.asarray(outcomes, np.int8),
                work=np.asarray(work), path=np.asarray(path), n_sub=n_sub, dt=dt, b=b, inertia=inertia,
                contact_mu=contact_mu)


def main():
    import numpy as np
    import mujoco
    import tb3_specs as S
    ap = argparse.ArgumentParser(description='wheel-motor energy of one frozen model on the test episodes')
    ap.add_argument('--model', required=True, help='final model file (*_final.zip)')
    ap.add_argument('--reward', dest='scheme', required=True, choices=('dense01', 'dense', 'sparse'))
    ap.add_argument('--method', required=True, help='model method, e.g. AZCAPS or CAPSL2 (used to pair the runs)')
    ap.add_argument('--map', dest='map_name', required=True, choices=('env60', 'hard71', 'hard79'))
    ap.add_argument('--seed', required=True, type=int, help='training seed of the model')
    ap.add_argument('--condition', nargs='+', default=['nominal'], choices=sorted(CONDITIONS))
    ap.add_argument('--rotor-inertia', type=float, default=None, metavar='KG_M2',
                    help='replace the wheel rotor inertia (default: keep the model value 5e-3)')
    ap.add_argument('--n-episodes', type=int, default=0, help='only the first n episodes (0 = all 300)')
    ap.add_argument('--compare', default=None, help='trace .npz of the same test (test C or robustness); '
                    'checks that the poses are identical')
    ap.add_argument('--out', default=str(OUT), help='results folder')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    p_model = Path(a.model).resolve()
    name = p_model.stem[:-len('_final')] if p_model.stem.endswith('_final') else p_model.stem
    entry = dict(id=name, model=str(p_model), seed=a.seed, map=a.map_name, scheme=a.scheme, arm=a.method)
    seeds = RR.SEED_EPISODE[:a.n_episodes] if a.n_episodes else list(RR.SEED_EPISODE)
    spec = S.motor(12.0)
    k_cu = spec['voltage'] * spec['current_stop'] / spec['torque_stop'] ** 2
    for key in a.condition:
        condition = CONDITIONS[key]
        started = time.monotonic()
        policy, env = RR.load_model(entry)
        r = measure(policy, env, condition, seeds, a.rotor_inertia)
        label = condition['id'] if a.rotor_inertia is None else ('%s_rotor%g' % (condition['id'], a.rotor_inertia)).replace('.', 'p')
        copper = k_cu * np.add.reduceat(r['per_step'][:, 2], r['offsets'][:-1])
        checks = dict(physics_steps_per_control_step=r['n_sub'], contact_friction=r['contact_mu'])
        if a.compare:
            z = np.load(a.compare, allow_pickle=False)
            n_old = int(z['offsets'][len(seeds)])
            checks['compare'] = str(Path(a.compare).resolve())
            checks['pose_identical'] = bool(np.array_equal(z['offsets'][:len(seeds) + 1] - z['offsets'][0], r['offsets'])
                                            and np.array_equal(z['pose'][:n_old].astype(np.float32), r['pose']))
        summary = dict(
            model=entry['model'], method=a.method, map=a.map_name, seed=a.seed, reward=a.scheme, condition=condition,
            label=label, n_episodes=len(seeds), n_steps=int(len(r['pose'])),
            success=float(np.mean(r['outcome'] == 0)),
            energy_J=float(r['work'].sum()), path_m=float(r['path'].sum()),
            E_m_J_per_m=float(r['work'].sum() / r['path'].sum()),
            copper_estimate_J=float(copper.sum()), E_m_with_copper_J_per_m=float((r['work'].sum() + copper.sum()) / r['path'].sum()),
            motor=dict(model='XL430-W250', voltage_V=spec['voltage'], stall_torque_Nm=spec['torque_stop'],
                       no_load_speed_rad_s=float(env.mt['w0']), stall_current_A=spec['current_stop'],
                       back_emf_damping_Nms=r['b'], servo_kv_Nms=float(env.kv), rotor_inertia_kg_m2=r['inertia'],
                       copper_k=k_cu),
            physics_dt=r['dt'], checks=checks, mujoco=mujoco.__version__,
            episode=dict(seed=list(seeds), outcome=r['outcome'].tolist(), steps=np.diff(r['offsets']).tolist(),
                         energy_J=r['work'].tolist(), path_m=r['path'].tolist(), copper_estimate_J=copper.tolist()),
            note='energy_J: positive mechanical work of both wheel motors; outcome 0 goal, 1 collision, 2 timeout',
            duration_seconds=round(time.monotonic() - started, 1))
        p = out / name / (label + '.json')
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p.with_suffix('.npz'), offsets=r['offsets'], seed=np.asarray(seeds, np.int64),
                            start=r['start'], pose=r['pose'], outcome=r['outcome'],
                            step_energy_J=r['per_step'][:, 3], step_tau2_dt=r['per_step'][:, 2])
        RR.write(p, summary)
        line = '%-28s E_m %.5f J/m  success %.3f  %d episodes -> %s' % (label, summary['E_m_J_per_m'], summary['success'], len(seeds), p)
        if a.compare:
            line += '  poses identical: %s' % checks['pose_identical']
        print(line)
        if a.compare and not checks['pose_identical']:
            sys.exit(2)


if __name__ == '__main__':
    main()
