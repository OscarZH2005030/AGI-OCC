# AGI-LAB-RES

Research for AGI. Current project: **opponent-action sensitivity of world models in a tactical grid game** (OCC).

## Layout
- `occ/env.py` — Layer 1: blank 8x8 2v2 grid (first-strike combat, 4 fixed opponent policies).
- `occ/models.py` — Layer 1 world models (dec / cen / occ / occ_multi) and the OAS hinge loss.
- `occ/evalcf.py` — Layer 1 evaluation: counterfactual regret, output-level opponent sensitivity, multi-step drift.
- `occ/env2.py` — Layer 2: terrain (grass/mountain/cover/resource), capture scoring, charge combat, 5 hidden opponent types.
- `occ/models2.py`, `occ/evalL2.py` — Layer 2 world models, output-level opponent/terrain sensitivity, CEM planner with opponent belief.
- `experiments/run_layer1.py`, `run_layer2.py` — main experiments. `run_sim_control.py` — planner with the true simulator (upper bound).
- `experiments/diag_types.py`, `balance_search.py` — task-validity checks (is the best response type-dependent?).
- `experiments/diag_output_sensitivity.py` — first output-level diagnostic.
- `results/` — json results and logs. `docs/` — progress document and related-work notes.

## Run
```
pip install numpy torch
python experiments/run_layer1.py --seeds 5
python experiments/run_layer2.py --seeds 3
python experiments/run_sim_control.py --games 10
```
