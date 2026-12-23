# ICML_PGD

For the **[toggle-switch table and replay instructions](toggle_switch/README.md)**, run `python -m toggle_switch.report` from this directory. The sections below also describe the wider MDF_AL project. Some notebooks, results and experiment modules referenced there are absent from this checkout.

MMD gradient flow, parameter estimation and goodness-of-fit experiments. Run commands from the repository root. The ten [notebooks](notebooks/) contain the plots and their saved outputs. The [figures](figures/) directory holds the exported PDFs.

## Inspect the saved experiments

Use Python 3.10 with the dependencies in [requirements.txt](requirements.txt). The saved-data checks only need NumPy.

```bash
python -m pip install -r requirements.txt
python -m experiments.verify_results
```

The verifier checks the six matched inputs, the g-and-k comparisons and sweeps, the Lotka–Volterra (LV) audit and the paired trajectories. It checks source hashes against the original scripts packed in [sources.zip](results/archive/sources.zip) or the current code for new runs. It leaves the saved data and reports untouched. Use `--reports /tmp/mdf-reports` to retain fresh summaries, or `--constants` to recompute the additional JAX diagnostics.

## Reproduce figures

Open the notebooks from the repository root or from `notebooks/`. For example, the following command regenerates the timing PDF and writes a separate executed notebook to a temporary directory.

```bash
jupyter nbconvert --to notebook --execute notebooks/combined_time_plotting.ipynb --output-dir /tmp
```

| Notebook in [notebooks/](notebooks/) | Inputs under [results/](results/) | Figure |
|---|---|---|
| [mmd_flow_plotting](notebooks/mmd_flow_plotting.ipynb) | `nonparametric/` | MMD flow |
| [g_and_k_plotting](notebooks/g_and_k_plotting.ipynb) | [gnk/main](results/gnk/main/) | G-and-k comparison |
| [lv_plotting](notebooks/lv_plotting.ipynb) | [lv/main](results/lv/main/) | Four LV methods |
| [combined_time_plotting](notebooks/combined_time_plotting.ipynb) | Both main directories | Error versus elapsed time |
| [g_and_k_ablations](notebooks/g_and_k_ablations.ipynb) | `gnk/main/ablations/` | G-and-k sweeps |
| [lv_ablations](notebooks/lv_ablations.ipynb) | `ablations/lv_*/` | LV sweeps |
| [cross_method](notebooks/cross_method.ipynb) | [paired_ablation](results/paired_ablation/) | Paired GD and PGD comparisons |
| [mmd_nonconvex_example](notebooks/mmd_nonconvex_example.ipynb) | Computed in notebook | Nonconvex example and lengthscales |
| [mmd_nonconvex_example_mean_cov_gaussian](notebooks/mmd_nonconvex_example_mean_cov_gaussian.ipynb) | Computed in notebook | Gaussian example and lengthscales |
| [sphere](notebooks/sphere.ipynb) | Computed in notebook | Spherical loss landscape |

The optional adaptive-step cells in the flow and LV notebooks skip missing legacy inputs. The saved flow adaptive-step PDF is retained. Historical cell outputs, audit keys, metadata and logs may display the original file locations.

## Replay experiments

The root files contain the model implementations. [jnp_main.py](jnp_main.py) runs nonparametric flow, [g_and_k.py](g_and_k.py) and [lotkka_volterra.py](lotkka_volterra.py) implement the two parametric models, and [ts.py](ts.py) runs toggle-switch tests using [composite_tests](composite_tests/). The models share [mmd_metric.py](mmd_metric.py) and [results_io.py](results_io.py). Use `python ts.py --help` for the toggle-switch options.

The following commands rerun experiments and replace the corresponding result files. Use a separate copy to retain the published inputs and timing records. The original runs used JAX 0.6.2 on an RTX 4090. Timed comparisons check the device against the matched archives. The runners enable 64-bit arithmetic and disable Threefry partitioning.

```bash
python -m pip install 'jax[cuda12]==0.6.2'
export JAX_PLATFORMS=cuda
python -m experiments.run_comparisons --model gk
python -m experiments.run_comparisons --model lv
python -m experiments.run_ablations --model gk
python -m experiments.run_ablations --model lv
python -m experiments.run_paired
```

The comparisons read `results/archive/ngd_matched/`. Add `--rebuild-matched` to a comparison command to regenerate that model's inputs from the original files in `results/gnk/` or `results/lv/`. Regenerating timings changes hashes. The LV audit identifies the saved run. Its historical NGD replay is stored as `lv/replay_ngd.py` inside the ZIP.

The g-and-k sweeps read `results/ablations/gk_*/` and `results/archive/cross_method/gnk/`. The paired experiment uses both main comparisons to check common starts and target hashes. See the [g-and-k](results/gnk/main/README.md), [LV](results/lv/main/README.md) and [paired](results/paired_ablation/README.md) notes for selection, timing and seed details.

## Toggle-switch experiments

The [warm-start comparison](toggle_switch/README.md) includes PGD with 20 random starts and GD with 20 or 200 random starts. It reports Type I error, power and runtime over 140 matched seeds per condition. Rebuild the table from saved scores with NumPy alone.

```bash
python -m toggle_switch.report
```

See the [experiment instructions](toggle_switch/README.md#run-the-experiment) for a smoke check and full replay. This comparison uses normalized Jacobians for PGD and clipped stochastic gradients for GD.

### Earlier toggle-switch runner

The original `ts.py` uses last-loss selection, a quantile cutoff and a default learning rate of zero. It does not reproduce the warm-start table. To run the earlier procedure with a nonzero learning rate, use the example below.

Run PGD and SGD at horizon 10 with 160 seeds and 100 bootstrap replicates per test.

```bash
python ts.py --Ts 10 --methods pgd sgd --seeds 160 --bootstrap 100 --learning-rate 0.2 --output results/toggle_switch.csv
```

Use `--Ts` for one or more horizons, `--methods` for the optimizers, and `--seeds` for the number of seeds. Set the sample size with `--n`, the number of bootstrap replicates with `--bootstrap`, and the optimization iterations per fit with `--iterations`.

## Legacy plotting and inspection

Use the [notebooks](notebooks/) for the current figures. The [legacy plotting script](tools/utils.py) writes to `figures/legacy/` and skips plots with missing inputs. Run all groups or select one.

```bash
python -m tools.utils all
python -m tools.utils gnk
python -m tools.utils lv
python -m tools.utils mmd_flow
```

Run `python -m tools.convert` to check that the NumPy archives can be opened.

## Outputs

Most experiments save arrays and summary statistics in `.npz` archives. [results_io.py](results_io.py) writes `*_meta.json` files alongside supported archives. The toggle-switch example writes one row per horizon, seed and method to `results/toggle_switch.csv`.
