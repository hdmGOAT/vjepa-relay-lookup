"""Split the belief-probe head effect into the ball run and the never-ball control (saved outputs only, no GPU).

Reads out/belief_v1/belief_heads_diag_vjepa2.json (belief_heads_diag.py) and belief_vjepa2_vit_large.json
(belief_probe.py). For each head set: change in e(main) and e(ctrl) vs no ablation, late decisions (>= 0.53 s),
95% bootstrap CI over scenes; P(present) under steering the never world along g; alpha on the absent->present axis.
    .venv/bin/python scripts/probe/belief_split.py
"""
import json
import numpy as np

H = json.load(open('out/belief_v1/belief_heads_diag_vjepa2.json'))
B = json.load(open('out/belief_v1/belief_vjepa2_vit_large.json'))
L = slice(2, None)
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


for mot in ('moving', 'stationary'):
    R = [r for r in H if r['motion'] == mot]
    print(f'\n=== {mot} (n={len(R)}), late decisions; e > 0 = nearer the present world')
    em0 = np.array([np.mean(r['heads']['none']['e_main'][L]) for r in R])
    ec0 = np.array([np.mean(r['heads']['none']['e_ctrl'][L]) for r in R])
    print(f'  none: e_main {em0.mean():+.4f}  e_ctrl {ec0.mean():+.4f}')
    for c in ('top4', 'top12', 'rand12_0', 'rand12_1', 'rand12_2'):
        dm = np.array([np.mean(r['heads'][c]['e_main'][L]) for r in R]) - em0
        dc = np.array([np.mean(r['heads'][c]['e_ctrl'][L]) for r in R]) - ec0
        a, b = ci(dm)
        a2, b2 = ci(dc)
        print(f'  {c:9s} d e_main {dm.mean():+.4f} [{a:+.4f},{b:+.4f}]  d e_ctrl {dc.mean():+.4f} [{a2:+.4f},{b2:+.4f}]')
    for k in ('x0', 'x1', 'x3'):
        e = np.array([r['steer'][k] for r in R])
        print(f'  steer never+g {k}: P(present) ' + ' '.join(f'{v:.2f}' for v in (e > 0).mean(0)[:8]))
    e = np.array([r['heads']['none']['e_main'] for r in R])
    print('  intact ball run:   P(present) ' + ' '.join(f'{v:.2f}' for v in (e > 0).mean(0)[:8]))
    for c in ('none', 'top4', 'top12', 'rand12_0'):
        rows = [r for r in B if r['motion'] == mot]
        am = np.mean([np.mean(r['res'][f'xie/{c}']['main']['alpha'][L]) for r in rows])
        ac = np.mean([np.mean(r['res'][f'xie/{c}']['ctrl']['alpha'][L]) for r in rows])
        print(f'  alpha {c:9s} main {am:+.3f} ctrl {ac:+.3f}')
