# Toggle-switch goodness-of-fit tests

Rebuild the table from the recorded RTX 4090 trials with NumPy. Run these commands from the repository root.

```bash
python -m toggle_switch.report
python -m unittest toggle_switch.test_report
```

| Method | Type I error | Power | Median time per trial | Total time |
|---|---:|---:|---:|---:|
| PGD — 20 starts + warm | 6.43% | 100% | 10.65 s | 1 h 03 min |
| GD — 20 starts + warm | 12.86% | 81.43% | 7.16 s | 34 min |
| GD — 200 starts + warm | 8.57% | 100% | 66.12 s | 4 h 45 min |

Each row uses the same 140 seeds for each condition. We fit a model with horizon 15 to data generated at horizon 15 for Type I error and horizon 50 for power. The null rejection counts were 9, 18 and 12. The alternative rejection counts were 140, 114 and 140. This comparison is exploratory because the same seeds were used to investigate several start counts. The nominal level is 5%.

**Timing.** A trial covers one observed fit and its 199 bootstrap refits, including validation and warm-start evaluation. The median and sum use all 280 logged durations per row, including initial compilation within the timed region. Input generation and file writes are excluded. PGD shared the GPU for part of the run. In 84 of the 280 GD 200-start trials, the original runner reused 60 bootstrap trajectories per refit after checking that the fitted generator and bootstrap samples matched exactly. These are historical run times. A fresh run computes all starts and timings will differ.

## What the experiment does

1. Generate 300 observations. Fit seven parameters from 20 or 200 random starts in blocks of ten. Screening orders the starts within each block and all starts receive 1,000 updates.
2. Compare fitted candidates by mean MMD² across 20 fresh simulations with common random numbers. Exclude nonfinite fits. Evaluate the winner with a separate random key.
3. Generate 199 bootstrap datasets from the fitted model. For each refit, add one candidate initialized at the observed estimate to the random starts. Optimize it for the same number of steps. Select by the same validation rule, keeping the random-start winner on ties. The observed fit gets no extra start.
4. Count bootstrap scores greater than or equal to the observed statistic. Reject when (1 + count) / 200 ≤ 0.05. This allows at most nine ties or exceedances. A failed test raises an error.

**GD** uses stochastic gradients with each component clipped to [−1, 1], learning rate 0.2 and Gaussian bandwidth 120. It uses no Adam updates.

**PGD** uses learning rate 0.8, ridge 0.001 and bandwidth max(120, 2000 × 0.96ᵗ). Each trajectory's Jacobian is divided by its norm plus 10⁻⁸ in both the gradient and the Gram matrix. This differs from the raw-Jacobian PGD formula. Both methods use bandwidth 120 for selection and testing. The PGD code retains a paired diagnostic trajectory for consistency with the original batch shape. Only the warm trajectory competes with the random starts.

## Run the experiment

Use the [repository requirements](../requirements.txt) with JAX 0.6.2. For CUDA 12, install `jax[cuda12]==0.6.2` in the same environment. The runner uses float32 and partitionable Threefry. The master seed is 1628041391. Numerical differences across devices can change fitted parameters and decisions.

```bash
export JAX_ENABLE_X64=false JAX_THREEFRY_PARTITIONABLE=true
# Quick CPU or GPU check of all methods and horizons. No files are written.
python -m toggle_switch.run --smoke
# Full replay. Repeat to resume from the saved trials in this directory.
python -m toggle_switch.run --output runs/toggle_switch
python -m toggle_switch.report runs/toggle_switch
```

For a smaller run, add `--methods pgd20 gd20 --seeds 1` to the replay command. The report requires all three methods and all 140 seeds. Use a fresh output directory after changing the experiment code. The smoke check uses two updates and two bootstrap samples and produces no statistical estimates.

## Data and attribution

[results.npz](results.npz) contains 840 trial records extracted from the original runs. Each record includes the method, seed index, trial key, data horizon and observation hash, observed score, 199 random-start winner scores, 199 warm-candidate scores, validation winner mask, recorded seconds and reuse flag. [report.py](report.py) uses the mask to reconstruct the selected scores before computing p-values. It checks the matched inputs and complete seed grid. The large candidate archives remain separate.

[run.py](run.py) consolidates the three launch scripts. It uses the GD update, parameter transforms and simulator interfaces in [ts.py](../ts.py). The original [composite_tests](../composite_tests/) source comes from [Key et al., Composite Goodness-of-Fit Tests with Kernels](https://github.com/oscarkey/composite-tests/tree/e2f3bc07a0ffefcb352dc12f8daa5d1f2df89339) under the [MIT license](../composite_tests/LICENSE.txt). The warm-start comparison, validation selector and rank decision are implemented separately from the original library.
