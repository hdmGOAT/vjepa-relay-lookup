# Two Ways to Remember a Hidden Object

Code for **"Two Ways to Remember a Hidden Object: Relay and Lookup in the Encoders of V-JEPA 2 and V-JEPA 2.1"**
(Hans Matthew E. Del Mundo, working paper, 2026) —
[PDF](https://delmundo.dev/papers/two-ways-to-remember-a-hidden-object.pdf).

We render matched clips in which a ball rolls behind an occluder and clips without the ball, which are
pixel-identical once the ball is hidden. Reading each encoder on past frames only, any difference between the two
clips is a memory of the ball. V-JEPA 2 relays that memory through other tokens; V-JEPA 2.1 looks it up directly
from the frames in which the ball was visible.

> **Status:** research code, released as used for the paper. A cleanup with one command per figure is in progress.
> Not every script here feeds the paper; the table below lists the ones that do.

## Setup

```bash
git clone --recursive https://github.com/hdmGOAT/vjepa-relay-lookup.git
cd vjepa-relay-lookup
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD/vjepa2      # the official V-JEPA 2 / 2.1 code (submodule, unmodified, commit 204698b)
```

Model weights are downloaded by the V-JEPA code (`vjepa2/src/hub`). Analyses ran on one 8 GB GPU (RTX 3050).

## Scenes

Scenes are rendered with [Kubric](https://github.com/google-research/kubric) in its public Docker image
(`kubricdockerhub/kubruntu`), on the CPU. The base set (240 scenes, three variants each):

```bash
python scripts/kubric/dataset.py start --root out/occlusion_v1     # resumable; `status` / `stop` subcommands
# each scene is checked with scripts/kubric/check_leaks.py (pixel identity while the ball is hidden) before it is kept
```

Other sets: `ladder_build.py`, `two_wall_scene.py`, `reveal_scene.py` + `make_appear.py`, `plainsight_build.py`,
`multi_build.py`, and the factor options of `occlusion_scene.py` (see each file's docstring).
Rendered data, features and outputs go to `out/`, which is not tracked.

## Where each result comes from

| Paper | Script(s) |
|---|---|
| Past-only readout, future leak (Method; appendix: past-only readout) | `probe/extract.py`, `probe/teacher_leak.py` |
| Memory, null control (Section 4; appendix: null control) | `probe/circuit_sym.py`, `probe/null_control.py` |
| Maps, ladder, two walls (Fig. 1; appendix: where the memory sits) | `figures/memory_maps_w.py`, `figures/fig1_memory.py`, `probe/ladder_probe.py`, `probe/two_wall.py` |
| Knockouts, attribution, head ablation (Section 5; appendix: mechanism details) | `probe/circuit_sym.py`, `probe/head_stability.py`, `figures/memory_figs.py` |
| Generalisation, IntPhys 2 memory (appendix: generalisation) | `probe/circuit_sym.py`, `probe/intphys2_heads.py`, `probe/intphys2_occluder.py` |
| Predictor tests on reveal scenes (Section 6; appendix: reveal scenes, region deletion) | `probe/reveal_quad.py`, `probe/reveal_quad_intervene.py`, `probe/reveal_region_delete.py`, `figures/predictor_figs.py` |
| Expectation while hidden (Fig. 4; appendix: expectation) | `probe/extrapolate_ablate.py`, `probe/extrapolate_ablate_summary.py`, `figures/expectation_figs.py` |
| Belief probe (appendix) | `probe/belief_probe.py`, `probe/belief_occ.py` |
| IntPhys 2 / IntPhys surprise (appendix) | `probe/intphys2_surprise.py`, `probe/intphys_eval.py`, `probe/intphys_occl.py` |
| Decoding probe (appendix) | `probe/nonlinear_probe.py` |
| Toy models (appendix) | `toy/` (uses the V-JEPA 2.1 training code) |

Each script documents its inputs, outputs and options in its docstring.

## Licence and credits

Our code is released under the MIT licence. The `vjepa2` submodule is Meta's
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) repository under its own licence. Kubric is Apache 2.0;
IntPhys 2 is CC BY-NC 4.0 and is not redistributed here.

## Citation

```bibtex
@misc{delmundo2026relaylookup,
  title        = {Two Ways to Remember a Hidden Object: Relay and Lookup in the Encoders of {V-JEPA} 2 and {V-JEPA} 2.1},
  author       = {{Del Mundo}, Hans Matthew E.},
  year         = {2026},
  month        = dec,
  howpublished = {Working paper, \url{https://delmundo.dev/papers/two-ways-to-remember-a-hidden-object.pdf}},
  note         = {Code: \url{https://github.com/hdmGOAT/vjepa-relay-lookup}}
}
```
