# MegaSnake: a 1000×1000 Snake benchmark for RL

Snake on a 1,000 × 1,000 grid with 512 obstacles and apples that spawn around the centre.
Fast headless environment (Numba + O(1) collision checks), compact observations, a classical
A* + flood-fill baseline, and a MaskablePPO pipeline for a single Colab T4.

## Formulation
- Free cells `F = N² − K = 1,000,000 − 512 = 999,488`; initial length `L0 = 3`.
- **Score** = apples eaten = `length − L0`. **Ceiling** `S* = F − L0 = 999,485`.
- `S*` is attained iff the snake fills the board, which requires a Hamiltonian cycle on the
  free graph. Obstacles are placed as 256 dominoes, which satisfies the necessary conditions
  checked in code (connectivity, no dead ends). Existence of a cycle is not proven for every
  seed. Report results as **% of S\***.
- **Actions** (3, relative): straight / left / right. `action_masks()` masks immediately fatal moves.
- **Observation** (1331 floats): 3×21×21 egocentric window (wall+obstacle, body, apple), apple
  and map-centre vectors in the snake frame, length ratio, and budget-capped reachable-space
  ratio per action.
- **Reward**: `+10·(1+len/1000)` per apple; `+0.1·(d_old−d_new)` potential shaping toward the apple;
  `−5·Δreach` when reachable space collapses below `1.5·len`; `−10` on death.
- **Truncation**: no apple for `5000 + 2·len` steps.

## Quickstart
```bash
pip install -r requirements.txt
python baseline.py --bench-env --episodes 3
python train.py --size 100 --obstacles 8 --sigma 15 --timesteps 5000000
python train.py --size 300 --obstacles 48 --sigma 40 --load checkpoints/final.zip
python train.py --size 1000 --obstacles 512 --load checkpoints/final.zip
tensorboard --logdir runs
python visualize.py --agent ppo --model checkpoints/best/best_model.zip
```

## Benchmark protocol
Fixed `map_seed=0`; evaluate 10 episodes on seeds 0–9; report mean score, % of S\*, and
steps/sec (hardware stated). Lower `--budget` (e.g. 500) trades safety-feature accuracy for speed.
