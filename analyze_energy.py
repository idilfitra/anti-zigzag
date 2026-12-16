# -*- coding: utf-8 -*-
"""Energy of AZ + backbone against its backbone (column dE_m of Table III and Section V-E of the paper).

Reads the JSON files written by measure_energy.py, pairs AZ + backbone with its backbone by map, condition and
training seed, and reports for each pair

    dE_m = 100 * (E_m[AZ + backbone] - E_m[backbone]) / E_m[backbone]      per seed, in %

as the mean over the seeds with a 95 % confidence interval (t distribution, n - 1 degrees of freedom) and the number of
seeds whose energy went down. The paper marks a decrease with a dagger when the interval excludes zero.

Usage (from the repo root):
  python analyze_energy.py                       reads results/energy
  python analyze_energy.py --in <folder> --copper   also compares the energy with the copper-loss estimate
"""
from pathlib import Path
import argparse
import json
import math

ROOT = Path(__file__).resolve().parent
PAIRS = [('AZCAPS', 'CAPSL2', 'AZ + CAPS-L2'), ('AZGCP', 'GCP', 'AZ + Grad-CAPS'), ('AZJACX', 'JACX', 'AZ + Action-Jacobian')]
MAPS = [('env60', 'easy'), ('hard71', 'medium'), ('hard79', 'hard')]


def mean_ci(values):
    from scipy import stats
    n = len(values)
    m = sum(values) / n
    if n < 2:
        return m, float('nan'), float('nan')
    sd = math.sqrt(sum((x - m) ** 2 for x in values) / (n - 1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return m, m - h, m + h


def load(folder):
    runs = {}
    for p in sorted(Path(folder).glob('*/*.json')):
        d = json.loads(p.read_text(encoding='utf-8'))
        if 'E_m_J_per_m' not in d:
            continue
        key = (d['label'], d['map'], d['method'], int(d['seed']))
        if key in runs:
            raise SystemExit('two results for %s: %s and %s' % (key, runs[key]['_path'], p))
        d['_path'] = str(p)
        runs[key] = d
    return runs


def compare(runs, field):
    rows = []
    for label in sorted({k[0] for k in runs}):
        for az, base, pair in PAIRS:
            for map_name, map_label in MAPS:
                seeds = sorted({k[3] for k in runs if k[:3] == (label, map_name, az)}
                               & {k[3] for k in runs if k[:3] == (label, map_name, base)})
                if not seeds:
                    continue
                for s in seeds:
                    if runs[(label, map_name, az, s)]['n_episodes'] != runs[(label, map_name, base, s)]['n_episodes']:
                        raise SystemExit('different episode counts for %s %s seed %d' % (pair, map_name, s))
                rel = [100.0 * (runs[(label, map_name, az, s)][field] - runs[(label, map_name, base, s)][field])
                       / runs[(label, map_name, base, s)][field] for s in seeds]
                m, lo, hi = mean_ci(rel)
                rows.append(dict(condition=label, pair=pair, map=map_label, seeds=seeds, dE_m=m, ci_low=lo, ci_high=hi,
                                 seeds_down=sum(x < 0 for x in rel), per_seed=rel,
                                 excludes_zero=bool(hi < 0 or lo > 0)))
    return rows


def show(rows, title):
    print(title)
    last = None
    for r in rows:
        if r['condition'] != last:
            print('\ncondition: %s' % r['condition'])
            print('  %-22s %-7s %8s  %-18s %-11s %s' % ('pair', 'map', 'dE_m %', '95 % CI', 'seeds down', 'CI excludes 0'))
            last = r['condition']
        print('  %-22s %-7s %8.1f  [%6.1f, %6.1f]    %d/%d         %s' % (
            r['pair'], r['map'], r['dE_m'], r['ci_low'], r['ci_high'], r['seeds_down'], len(r['seeds']),
            'yes' if r['excludes_zero'] else 'no'))


def main():
    ap = argparse.ArgumentParser(description='energy of AZ + backbone against its backbone')
    ap.add_argument('--in', dest='folder', default=str(ROOT / 'results' / 'energy'), help='output folder of measure_energy.py')
    ap.add_argument('--copper', action='store_true', help='also compare E_m with the copper-loss estimate added')
    ap.add_argument('--json', default=None, help='also write the table to this JSON file')
    a = ap.parse_args()
    runs = load(a.folder)
    if not runs:
        raise SystemExit('no measure_energy.py results in ' + a.folder)
    rows = compare(runs, 'E_m_J_per_m')
    show(rows, 'Mechanical energy per metre, E_m (positive work of the wheel motors)')
    out = dict(E_m=rows)
    if a.copper:
        rows_cu = compare(runs, 'E_m_with_copper_J_per_m')
        print()
        show(rows_cu, 'E_m plus the copper-loss estimate')
        out['E_m_with_copper'] = rows_cu
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
