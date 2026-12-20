# fedDBN experiments

All experiments compare **fedDBN** (this repository, `feddbn/`) with
**ExDBN** ([pavelrt/ExDBN](https://github.com/pavelrt/ExDBN)), using ExDBN's own data
generator, MIP solver and evaluation code through `exdbn_bridge.py`.

## Setup

```bash
git clone https://github.com/pavelrt/ExDBN.git /path/to/ExDBN
pip install -r requirements.txt gurobipy omegaconf ipython scikit-learn pandas igraph
export EXDBN_PATH=/path/to/ExDBN      # needed by every script that touches ExDBN
```

A Gurobi licence that is not size-limited is required for ExDBN (the pip licence is
restricted to 2000 variables).

## Pipeline

| step | command | output |
|---|---|---|
| ExDBN benchmark instances (ExDBN generator, grid ER3-p1 / SF3-p1 / ER2-p2, d = 5..25, n = 250, 1000, seeds 0-4) | `python experiments/gen_data.py --jobs 8` | `experiments/data/*.npz` |
| ExDBN (MIQP, Gurobi, 120 s, 2 threads) | `python experiments/run_exdbn.py --jobs 4 --threads 2` | `experiments/results/exdbn/*.npz` |
| ExDBN metrics | `python experiments/eval_exdbn.py` | `results/exdbn_main.csv` |
| fedDBN, K = 1, 2, 4, 8, plus the decomposition (oracle order, exact refit on the found order) | `python experiments/run_feddbn.py --part main` | `results/feddbn_main.csv` |
| communication budget and bounded staleness | `python experiments/run_feddbn.py --part delay` | `results/feddbn_delay.csv` |
| scaling instances (d up to 1000) | `python experiments/run_scaling.py --part data` | `experiments/data_scaling/` |
| scaling: fedDBN | `python experiments/run_scaling.py --part feddbn --jobs 3` | `results/scaling_feddbn.csv` |
| scaling: ExDBN, original and Gram form | `python experiments/run_scaling.py --part exdbn --jobs 2 --threads 4` | `results/scaling_exdbn.csv` |
| tables and figures for the paper | `python experiments/make_report.py` | `paper/tables/*.tex`, `paper/figures/*.pdf` |

## Notes

* fedDBN hyperparameters were chosen on tuning instances with seeds 100-104, which are
  disjoint from the evaluation seeds 0-4, and then frozen (`FedDBNConfig` defaults).
* `exdbn_bridge.solve_exdbn_gram` is ExDBN's MIQP written via the pooled Gram matrix
  (sufficient statistics). It uses the same variables, constraints and lazy cycle cuts. On a
  small instance it reaches the same optimum as `solve_milp.solve` within the 1e-4 MIP gap.
* `feddbn/metrics.py` re-implements ExDBN's SHD/F1 conventions in NumPy and matches ExDBN's
  code exactly on SHD. It is used where ExDBN's pure-Python metric is too slow (d > 25).
* ExDBN's generator gives up on 40 of the 150 grid points (series magnitude > 1e3 after 1000
  attempts, or ER3 with d = 5). These are skipped, as in ExDBN's own `run_experiments.py`.

## Scaling on one laptop (up to d = 16 000)

`feddbn/scalable.py` runs the same iterations as `core.fit_feddbn` (checked to 1e-14 in float64)
on a torch device, with six m x d buffers and, per site, the cheaper of the Gram form
(2 m^2 d flops per local step) and the raw-data form (4 n_k m d). Its generator never forms a
dense d x d matrix, and `evaluate_sparse` scores the estimate from histograms. Its threshold
grid adds an upper-tail rank grid to the quantile grid of `metrics.evaluate`; without it, the
oracle threshold cannot select about as many edges as there are true edges once m d >> #edges.

| step | command | output |
|---|---|---|
| ensemble pilot (36 + 12 ensembles, d = 1000, seeds 0-1) | `python experiments/run_scaling_large.py --part pilot --ds 1000 --seeds 0,1` (and `--suffix _refine --levels ...`) | `results/scaling_large_pilot*.csv` |
| iteration budget (d = 1000, 3000) | `python experiments/run_scaling_large.py --part config --ds 1000 --modes fed,pooled` | `results/scaling_large_config.csv` |
| size sweep, d = 10..3000 | `python experiments/run_scaling_large.py --part sweep --ds 10,20,50,100,200,500,1000,3000 --cfg c130` (and `--modes pooled --cfg c40`) | `results/scaling_large_sweep.csv` |
| paper defaults at d <= 200 (CPU, float64) | `... --part sweep --cfg default --device cpu --dtype float64 --suffix _default` | `results/scaling_large_sweep_default.csv` |
| largest sizes | `... --part max --ds 10000,16000 --cfg c130` | `results/scaling_large_max.csv` |
| memory ceiling (two rounds of one step) | `... --part max --ds 16000,18000 --modes fed --cfg probe --suffix _probe` | `results/scaling_large_max_probe.csv` |
| competitors on the same instances | `... --part save --ds 10,20,50,100,200`, then `python -I experiments/run_competitors_large.py --methods fdbnl --fdbnl /path/FDBNL.py` and `EXDBN_PATH=... python -I experiments/run_competitors_large.py --methods exdbn --pypath <dir with an IPython stub>` | `results/scaling_large_competitors_*.csv` |
| summary and figure | `python experiments/analyse_scaling_large.py` | `results/scaling_large_summary.csv`, `results/fig_scaling_large.pdf` |

Notes on the design (it is deliberately favourable to fedDBN; report it as such):

* Ensemble `flattering`: a sparse contemporaneous DAG (ER, d/4 edges, weights +-[0.05, 1]), three
  lagged parents per variable (weights +-[0.2, 0.4]), z-scored data, n = max(1000, (p+1)d) (as many rows as regressors per equation),
  sites hold whole series of 64 independent ones. It was the best of 48 ensembles at d = 1000
  among those with z-scored data. Raw (unstandardised) data scored higher but only through the
  variance ordering (83-97% of edges point to the variable with the larger variance), so it was
  not used. Most edges are lagged and need no ordering. The F1 over all edges is therefore
  dominated by them; report the contemporaneous F1 (`f1W_best`) next to it. The ensemble `base`
  (ER2, psiDAG weights, d lag edges) is the non-flattering reference.
* Iteration budget `c130` (13 rounds of 10 local steps) was chosen at d = 1000 and 3000 on the
  evaluation seeds (0-2); fedDBN's F1 is flat between 130 and 540 local steps. With n = m,
  fedDBN on pooled data overfits as the number of steps grows (F1 0.82 at 130 steps, 0.02 at 2600,
  d = 1000), so pooled is reported at the better of 40 and 130 steps.
* Device: the torch build in use is x86_64 under Rosetta, so the CPU reaches only 0.13 TFLOP/s
  in float64; runs use the Apple GPU (MPS) in float32 (about 3.5 TFLOP/s). Matrix products are
  split into blocks of at most 4e11 flops because macOS aborts long GPU command buffers on a GPU
  that drives a display. On MPS, float32 gave the same order and SHD as float64 on test instances.
* Times: `wall` is the run on one laptop with all sites simulated one after another;
  `time_parallel` is the time if each site ran on its own laptop (slowest site per round plus the
  server). Run long chains under `caffeinate -ims`.

### Faster implementation (`fit_feddbn_fast`, 2026-12-20)

`feddbn.scalable.fit_feddbn_fast` computes the same iterations as `fit_feddbn_lean` (max
|dTheta| <= 2.2e-15 in float64 at d = 200 and 1000, one and five epochs, one and eight sites;
in float32 on the GPU the same orders and F1 to six decimals). It is the default of
`run_scaling_large.py` (`--impl fast`; `--impl lean` reproduces the earlier runs). Two ideas:

* **Sample space.** A site with n_k < m rows keeps its local iterate as
  base + mask o (P o Z^T C) with C of size n_k x d; every masked, preconditioned Nesterov step
  preserves this form, with C_new = C_V - eta (R_0 + Kop(C_V)). Before the projection,
  Kop(C) = K C - X diag(P_X) diag(X^T C) with one n_k x n_k kernel K = Z diag(P) Z^T. After it,
  the mask is strictly upper triangular in the order, and with the order cut into blocks of b
  positions Kop(C)_J = Kc_J C_J + X_J triu(P_J o X_J^T C_J), with cumulative block kernels Kc_J.
  A local step costs 2 n_k^2 d + 4 n_k b d flops instead of 4 n_k m d (at d = 10^4:
  1.6e11 instead of 2e12).
* **The order's layout.** Between projections the server keeps W in the order's positions, where
  it is strictly upper triangular, so the two products per site and round (Z base and Z^T C) skip
  the zero half of W (one product per column group; one group at d = 1000, one per block at
  d = 10^4). No mask is applied in these rounds; the site still returns its full model, so the
  messages are unchanged.

Memory: the sites' scaled data Z diag(P) are formed in column chunks when needed rather than
stored; the block kernels of an order (B n_k^2 numbers per site, 0.8 GB at d = 10^4) are kept
across rounds only if all sites' fit in `cache_gb` (default 2 GB: kept at d = 1000, where this
saves 6%, rebuilt every round at d = 10^4, where it costs nothing measurable); and on MPS the
allocator's free blocks are released after each constrained round, without which the memory
pool grows to about twice the live memory (9.5 instead of 5.5 GB at d = 10^4). Peak GPU memory at
d = 10^4 is then 7.9 GB, against 8.2 GB for `fit_feddbn_lean`.

Environment: the timings below use a native arm64 Python 3.11 with torch 2.6.0 (Accelerate BLAS,
MPS), not the x86_64 Rosetta build used before. On the GPU this changes little (the same Metal
kernels: 3.0-4.8 TFLOP/s in both), but it halves the per-operation overhead (25 vs 45 us) and
makes the CPU about ten times faster (2.2-2.7 TFLOP/s in float32 through Accelerate).
Pitfalls found on the way: on MPS, `index_select(..., out=<strided view>)` writes wrong values
(use slice assignment); on the CPU, `baddbmm`/`baddbmm_` loop over the batch matrix by matrix
(use `bmm` and `add_`); block lengths that are odd multiples of 32 run up to 1.5x slower on the
M2 GPU than multiples of 64. Sites may also be split between GPU and CPU (`LeanClient(...,
"cpu")` for some sites; the devices then run concurrently), but at d = 10^4 a CPU site is about
five times slower than a GPU site, so this gains at most about 10% and is not used.
At d = 10^4 a run now does about 3.4e14 flops in 86-90 s, i.e. about 3.9 TFLOP/s, against a
measured peak of 3.0-4.8 TFLOP/s for float32 matrix products on this GPU: what remains is the
matrix products the iterations need (each site must compute Z base and Z^T C, 2 n_k m d flops
each, in every round, since sites do not share data). Half precision is no faster on the M2 GPU
(4.6 vs 4.3 TFLOP/s for float16, 2.3 for bfloat16).

| d | sites | lean, Rosetta torch 2.2 (s) | fast, native torch 2.6 (s) | speed-up | F1 (both) |
|---|---|---|---|---|---|
| 1000 | 8 | 1.23-1.33 | 0.30-0.39 | 4.1x | 0.933 / 0.928 / 0.928 |
| 1000 | 1 | 0.20-0.21 | 0.08 (0.22 on the first run) | 2.5x | 0.579 / 0.589 / 0.587 |
| 10 000 | 8 | 578-689 (per site 76-91) | 89.6-90.0 (per site 12.0) | 7.0x (per site 6.9x) | 0.933 / 0.936 / 0.934 |
| 10 000 | 1 | 73-80 | 11.5-11.6 | 6.6x | 0.849 / 0.863 / 0.854 |

Rows: the three instances (seeds 0-2) of the flattering ensemble, c130, float32 on the GPU;
`results/scaling_large_max.csv` (lean) and `results/scaling_large_max_fast.csv` (fast,
`--part max --ds 10000 --seeds 0,1,2 --modes fed,local --cfg c130 --suffix _fast`). The SHD
agrees to within 6 of about 2600 (float32 rounding; seed 0 identical), the contemporaneous F1
to three decimals. To separate the two changes, `fit_feddbn_lean` on the native torch takes
539 s on seed 0 (`results/scaling_large_max_lean_native.csv`) against 689 s under Rosetta and
90 s for `fit_feddbn_fast`: about 1.3x from the environment and 6x from the algorithm. Peak GPU
memory: 7.9 GB (8 sites) and 6.1 GB (one site), against 8.2 and 7.1 GB.

## Reducing communication (`run_comm.py`, 2026-12-20)

At d = 10^4 a dense message is 0.8 GB, and 13 rounds cost each site about 21 GB of traffic
(28 min on a 100 Mbit/s WAN) for 12 s of computation. `feddbn.scalable.Comm` encodes the messages
of `fit_feddbn_fast` as model changes (sites keep the last global model) and offers:

* lossless: no diagonal, and after the projection only the order's free entries (`tri`); the
  order itself is broadcast (d integers) and every site applies the mask;
* `bits=16` or `8` (per-column scale) values;
* `up="topk"`: each site sends the `k_up * d` changes of largest magnitude, with 4-byte indices
  (or a bitmap, if smaller); `down="sparse"` broadcasts the aggregate of these, `down="topk"`
  re-sparsifies it;
* `ef=True`: error feedback, i.e. what a message leaves out is added to the sender's next message
  (Seide et al. 2014; Stich et al. 2018; Richtarik et al. 2021, EF21);
* `support=s`: at the projection the server fixes a common support of the `s * d` largest entries
  of the masked model and broadcasts it once; later rounds send only the values on it, without
  indices. A common support is what secure aggregation needs (per-site top-k supports reveal
  which entries are large and cannot be summed blindly);
* `refit_on_support(...)`: instead of the constrained rounds, one round of exact least squares on
  `s` candidate parents per variable that the order allows: each site sends the Gram block
  Z_S^T Z_S and Z_S^T x_j for every variable (s(s+1)/2 + s numbers each), the server solves the d
  small ridge systems (ridge 1e-6 of the mean diagonal) and broadcasts the s d weights.

With `comm=Comm()` (dense, 32 bits, no error feedback) and with `up="topk"` and an unbounded k,
the iterates equal those without `comm` to 3e-16 (float64, d = 200 and 1000).
Communication is modelled as in the report: per round, 2 latencies plus the slowest upload and
the broadcast over the bandwidth; LAN = (1 ms, 1 Gbit/s), WAN = (50 ms, 100 Mbit/s). Compute is
measured (slowest site per round plus the server, on the M2 GPU, float32), including the
compression. MB per site counts both directions.

Development at d = 1000 (flattering ensemble, 8 sites, seeds 0-2, means; `results/comm_compression.csv`):

| variant | rounds | F1 | F1 lag 0 | MB per site | compute (s) | total LAN (s) | total WAN (s) |
|---|---|---|---|---|---|---|---|
| `dense` | 13 | 0.930 | 0.446 | 208.0 | 0.09 | 1.78 | 18.03 |
| `delta32` | 13 | 0.930 | 0.446 | 167.9 | 0.11 | 1.49 | 14.90 |
| `delta16` | 13 | 0.930 | 0.448 | 84.0 | 0.09 | 0.79 | 8.16 |
| `delta8ef` | 13 | 0.930 | 0.450 | 42.1 | 0.60 | 0.96 | 5.32 |
| `top16` | 13 | 0.930 | 0.718 | 9.7 | 0.34 | 0.44 | 2.46 |
| `top16ef` | 13 | 0.934 | 0.580 | 10.4 | 0.28 | 0.39 | 2.46 |
| `top4ef` | 13 | 0.882 | 0.506 | 3.4 | 0.23 | 0.28 | 1.85 |
| `top64ef` | 13 | 0.950 | 0.623 | 31.1 | 0.33 | 0.61 | 4.17 |
| `top16ef_b8` | 13 | 0.933 | 0.576 | 10.0 | 0.36 | 0.47 | 2.51 |
| `top16ef_d16` | 13 | 0.922 | 0.582 | 3.4 | 0.41 | 0.46 | 2.03 |
| `top16ef_s32` | 13 | 0.956 | 0.604 | 5.2 | 0.13 | 0.20 | 1.94 |
| `top16ef_s32_b8` | 13 | 0.956 | 0.603 | 2.5 | 0.17 | 0.22 | 1.77 |
| `dense_r2+4x22` | 6 | 0.917 | 0.429 | 96.0 | 0.05 | 0.83 | 8.33 |
| `top16ef_s32_r2+4x22` | 6 | 0.942 | 0.585 | 2.8 | 0.11 | 0.15 | 1.03 |
| `dense_refit16` | 4 | 0.939 | 0.480 | 48.7 | 0.09 | 0.49 | 4.44 |
| `top16ef_refit16` | 4 | 0.959 | 0.612 | 3.2 | 0.12 | 0.16 | 0.88 |
| `top16ef_refit32` | 4 | 0.959 | 0.612 | 5.0 | 0.13 | 0.18 | 1.03 |
| `top16ef_r2x20_refit32` | 3 | 0.961 | 0.635 | 4.1 | 0.11 | 0.15 | 0.84 |
Observations at d = 1000:

* Quantising dense messages halves (16 bits) or quarters (8 bits, with error feedback) the
  traffic at no cost in accuracy; sparsification saves far more (20x at k = 16 d).
* Without error feedback the overall F1 holds but the structural Hamming distance grows (389 vs
  304); error feedback restores it.
* For sparse messages the indices dominate (4 bytes against 1-2 for the value), so fewer bits help
  only once the support is common and indices are no longer sent (`top16ef_s32_b8`).
* Restricting the rounds after the projection to a common support improves the accuracy
  (F1 0.956 vs 0.930, SHD 177 vs 304): with fewer rows than regressors per site, the support acts
  as a sparsity constraint. This is the flattering, sparse ensemble; on dense graphs a support of
  32 d entries would cut true edges.
* Once communication is cheap, the WAN time is latency: 13 rounds cost 1.3 s of round trips.
  Replacing the 10 constrained rounds by one exact refit leaves 4 rounds (or 3 with 20 local
  steps in the first two): F1 0.959-0.961, 3-4 MB per site, 0.84-0.88 s in all on the WAN, against
  208 MB and 18 s for the dense baseline. The refit alone, without compressed messages, reaches
  F1 0.939 with 49 MB.

Validation at d = 10^4 (the three instances of the laptop study, 8 sites, means;
`python experiments/run_comm.py --ds 10000 --seeds 0,1,2 --variants dense,top16ef_s32,top16ef_s32_b8,top16ef_refit16,top16ef_r2x20_refit32 --suffix _1e4`,
`results/comm_compression_1e4.csv`):

| variant | rounds | F1 | F1 lag 0 | SHD | MB per site | compute (s) | total LAN (s) | total WAN (s) | total intercont. (s) | GPU memory (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | 13 | 0.935 | 0.431 | 2611 | 20,800 | 12.9 | 179.4 | 1678.2 | 8337 | 6.9 |
| `top16ef_s32` | 13 | 0.973 | 0.739 | 1098 | 53 | 21.7 | 22.2 | 27.4 | 47 | 22.1 |
| `top16ef_s32_b8` | 13 | 0.973 | 0.739 | 1113 | 36 | 27.5 | 27.9 | 31.8 | 46 | 22.1 |
| `top16ef_refit16` | 4 | 0.975 | 0.757 | 1006 | 34 | 11.1 | 11.4 | 14.3 | 26 | 20.8 |
| `top16ef_r2x20_refit32` | 3 | 0.962 | 0.662 | 1510 | 41 | 6.8 | 7.1 | 10.5 | 24 | 20.7 |

* `top16ef_refit16` (3 rounds with top-16d updates and error feedback, the projection, one exact
  refit round on 16 candidate parents per variable): 34 MB per site instead of 20.8 GB (620x
  less), 14.3 s in all on the WAN instead of 28 min (117x), 11.4 s instead of 179 s on the LAN
  (16x); F1 0.975 instead of 0.935 and SHD 1006 instead of 2611 (all three seeds within 0.002).
* With 3 rounds (two with 20 local steps), 10.5 s on the WAN and 7.1 s on the LAN, at F1 0.962.
* Compression is not free: thresholding and error feedback cost about 0.7 s per site and round at
  this size (compute 21.7 s instead of 12.9 s with 13 rounds), so 8-bit values, which halve the
  bytes, lose more in compute than they save on any of these networks.
* Error feedback keeps one residual per site, as large as the model: in a deployment each site
  holds its own (0.8 GB), but simulating all eight on one laptop triples the GPU memory (21-22 GB),
  so d = 16 000 with error feedback does not fit this laptop.
* The accuracy gains come from sparsity (a sparse ensemble, sites with fewer rows than
  regressors); the refit is a different estimator (least squares on a support), not a compressed
  version of the 10 constrained rounds.
