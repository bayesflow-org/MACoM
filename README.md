# MACoM

**Meta-amortized cognitive modeling**

Jerry M. Huang, Lukas Schumacher, Niek Stevenson, Mischa von Krause, and Stefan T. Radev

Repository for the Nature Communications paper on meta-amortized cognitive models.

## Reproducing the study

Use the repository revision provided for review and run the commands below from
its root. The checkout includes the empirical inputs for
[DDM](data/data_application_ddm.csv), [RDM](data/data_application_rdm.csv),
[CDM](data/data_application_cdm.csv), and [LBA](data/data_application_lba.csv).

### Set up the environment

Use Linux with Python 3.13 and [uv](https://docs.astral.sh/uv/). For a full rerun,
use an NVIDIA GPU with a driver compatible with CUDA 13. The pipeline uses
PyTorch and Triton for CogFormer and simulation, and JAX for the case-specific
BayesFlow baselines. Use `curl` and `unzip` to fetch the pinned Inter typeface.

```bash
uv sync --locked --python 3.13
bash fetch_fonts.sh
```

[`uv.lock`](uv.lock) pins the package versions, including PyTorch and the
BayesFlow 2.0.14 commit. Before starting training, check that both PyTorch and
JAX can see your GPU.

```bash
.venv/bin/python -c 'import torch, jax; print(torch.cuda.get_device_name()); print(jax.devices("gpu"))'
```

### Rerun the experiments from scratch

Start from a fresh checkout. The launcher uses
[`experiments/paper_study.env`](experiments/paper_study.env) when there is no
`outputs/study.env`. This selects the Gaussian-softmax design generator, optional
parameter-specific interactions, and the structure-conditioned encoder. The
architecture, training budgets, and sampling settings are in
[`experiments/shared_config.sh`](experiments/shared_config.sh). Allow several
days of GPU time and several gigabytes for results. The main CogFormer training
alone uses 192 million simulated datasets.

```bash
USE_WANDB=0 bash run_experiments.sh --list
DRY_RUN=1 USE_WANDB=0 bash run_experiments.sh all
USE_WANDB=0 bash run_experiments.sh all
```

The dry run prints the commands. The full run generates the shared benchmark,
trains the models, runs inference and comparisons, and assembles the figures and
numerical results in `outputs/finals/`. Stage logs go in `outputs/logs/finals/`.
Rerun the same command after an interruption to resume from completion markers.
Preserve the benchmark files in `outputs/data/benchmark/seed0/` so all comparison
arms use the same simulated datasets.

You can pass a group or a stage from `--list` in place of `all` once its inputs
exist. Experiment 1 produces the base checkpoint, and Experiment 4 also uses the
LBA fine-tuned checkpoint from Experiment 3.

| Group | Analysis | Results directory |
| --- | --- | --- |
| `exp1` | Generalization across designs and DDM information gain | `outputs/finals/experiment-1/` |
| `exp1a` | BayesFlow baselines and amortization gap | `outputs/finals/experiment-1a/` |
| `exp2` | Empirical applications and posterior predictive checks | `outputs/finals/experiment-2/` |
| `exp3` | Zero-shot and fine-tuned LBA, including forgetting comparisons | `outputs/finals/experiment-3/` |
| `exp4` | aDDM probe and cross-family encoder representation | `outputs/finals/experiment-4/` |

The full run also includes the LBA amortization-gap analysis in Experiment 3.
Run the [1,000-configuration evaluation](#1000-configuration-evaluation-with-bayesflow-metrics)
separately after training the base checkpoint.

To keep a new rerun separate from existing results, use a new study directory.

```bash
mkdir -p outputs/reproduction
cp experiments/paper_study.env outputs/reproduction/study.env
export STUDY_ROOT=outputs/reproduction
USE_WANDB=0 bash run_experiments.sh all
```

With `STUDY_ROOT` set, the launcher and Python modules use that directory for
checkpoints, generated data, logs, and finals. The empirical CSVs are still read
from the repository's `data/` directory.

### Replay the reported run or redraw figures

The generated `outputs/` tree is excluded from Git. If you have the saved study
artifacts, restore them under `outputs/` with their original layout. Keep
`study.env`, the checkpoints and their `.done` markers, and the shared benchmark
files for rescoring. Keep the posterior draws, predictive caches, and encoder
summaries with their accompanying CSVs for redrawing figures. Some simulation
steps use independent random streams, so fresh runs can produce different draws
under the same settings. Use the saved inputs when matching the reported run.

To regenerate the Experiment 1 validation predictions and benchmark figures
with the restored checkpoint, rerun its scoring and assembly stages.

```bash
STUDY_ROOT=outputs FORCE=1 USE_WANDB=0 bash run_experiments.sh e1_validate e1_benchmark e1_finalize
```

To redraw the Experiment 1 per-case figures and the Experiment 4 representation
figures from saved arrays on CPU, run the replotting and assembly commands.

```bash
(
    set -e
    export STUDY_ROOT=outputs MPLBACKEND=Agg JAX_PLATFORMS=cpu
    .venv/bin/python -m experiments.experiment_1.replot_per_case
    .venv/bin/python -m experiments.experiment_4.replot_crossfamily
    .venv/bin/python -m experiments.experiment_4.replot_representation
    USE_WANDB=0 bash run_experiments.sh finalize
)
```

### Generate LaTeX captions and tables

After assembly, use the same `STUDY_ROOT` to regenerate the manuscript snippets
in each experiment's finals directory.

```bash
(
    set -e
    for experiment in 1 1a 2 3 4; do
        .venv/bin/python -m "experiments.experiment_${experiment}.appendix_captions"
    done
    .venv/bin/python -m experiments.experiment_1a.gap_tables
)
```

### Compare with the original DDM predictions

This optional comparison uses `data/pred_data_exp_2.csv`. If the file is absent,
recover it from the Git history in a full clone.

```bash
git restore --source=03aa5126733671ff777dfac1cb57c6bc006c3505 --worktree -- data/pred_data_exp_2.csv
.venv/bin/python -m experiments.experiment_2.ppc_compare_original
```

# Parameter-specific interaction structure

The decoder identifies each active coefficient by its parameter, regressor pair,
category slots and mask. Random training designs can now sample optional interactions
separately for each parameter:

```python
samples = model_class.batch_sample(
    batch_size=8,
    num_obs=200,
    max_num_regressors=4,
    max_num_categories=4,
    add_interaction=True,
    interaction_policy="optional",
)
```

Both parents must affect a parameter for their interaction to be eligible. Each
eligible `(regressor pair, parameter)` is retained independently given an inclusion
probability. By default, that probability is drawn once per design from `Beta(2,2)`;
set `interaction_prob=0.5` for a fixed probability. This allows two regressors to
interact for `v` while having only main effects for `tau`. Explicit design configs
continue to specify the exact parameter assignments.

An experimental encoder mode also conditions observation encoding on the same
joint parameter/term identities and active coefficient masks. Enable both features
for a new training run with:

```bash
python -m experiments.experiment_1.model_class_cf_train \
    --interaction_policy optional \
    --encoder_structure_conditioning
```

The encoder mode uses no coefficient values. Training and posterior sampling share
the conditioning path, including compacted coefficient layouts. Pass
`--encoder_structure_conditioning` when loading that checkpoint in validation,
ensemble, fine-tuning or real-data application tools. Direct construction uses
`CogFormer(..., encoder_structure_conditioning=True)`.

Both features are opt-in: the defaults remain `interaction_policy="all"` (legacy
forced eligible interactions) and an unconditioned encoder, preserving existing
checkpoint behavior. New training checkpoints record the structural settings and
use distinct filenames for the enabled options. Encoder conditioning adds weights
and requires training. Its calibration benefit remains to be established. See the
[parameter-specific structure tests](tests/test_parameter_specific_structure.py).

# Alternative design generator

The default `mixture` generator remains unchanged. Select `gaussian_softmax` for a
joint Gaussian construction with one latent coordinate per continuous predictor and
one score per categorical level. Each dataset draws an LKJ correlation matrix;
categorical score blocks pass through softmax before category assignments are sampled.
Dummy coding, interactions, coefficient priors, and downstream masks use the existing
layout, including compaction of unobserved levels.

```python
samples = model_family.batch_sample(
    batch_size=8,
    num_obs=200,
    max_num_regressors=4,
    max_num_categories=4,
    design_generator="gaussian_softmax",
    design_generator_kwargs={
        "logit_scale": 1.0,
        "intercept_scale": 1.0,
        "continuous_scale": 1.0,
    },
)
```

These scales default to 1. Category intercepts are drawn once per dataset from
`Normal(0, intercept_scale**2)`; trial-level category scores have scale `logit_scale`.
`intercept_scale=0` sets all intercepts to zero. A `category_intercepts` mapping can
override named categorical predictors with vectors of their category counts; fix the
counts with `min_num_categories=max_num_categories` when using these overrides.
Also specify `categorical_regressors` so those predictors are always categorical.
The existing `eta` argument controls the LKJ shape (default `Uniform(0.5, 5)`).
`category_concentration` is a Dirichlet control and is rejected for this generator.

Latent correlations do not equal observed predictor associations, and specified
intercepts do not guarantee marginal category proportions or exact balance. There
is no count floor or assignment resampling. Continuous predictors retain their
Gaussian scale without empirical standardization.

Training scripts that expose `--design_generator` accept `gaussian_softmax`.
Experiment 1's standalone validation and ensemble scripts also accept this option,
so existing checkpoints can be evaluated on alternative designs without retraining.
Saved validation datasets are reused as stored; training-time benchmark validation
continues to use its original generator. Adding this option does not change existing
checkpoints or results.

With the saved study artifacts restored, prepare an additional study with its own
datasets and checkpoints:

```bash
bash experiments/setup_study.sh /path/to/new-study gaussian_softmax
STUDY_ROOT=/path/to/new-study bash run_experiments.sh --list
```

The study regenerates its own shared test set and retrains the BayesFlow baselines
under its generator. `--reuse-main-bench-bf` instead copies the retained study's
benchmark files and BayesFlow baselines into the new study.

# 1,000-configuration evaluation with BayesFlow metrics

`experiments.experiment_1.ensemble_metrics_sweep` calls BayesFlow's public NRMSE,
posterior contraction, and calibration error functions directly. NRMSE explicitly
uses range normalization. Cells are evaluated only on datasets supporting them;
configuration weighting and separate global pi summaries are retained. Run metadata
records the BayesFlow version and commit, and prevents resuming with legacy metric
records.

To run this evaluation with the checkpoint from a fresh study, keep the same
`STUDY_ROOT` used for training. Use `--gpu_ids 0,1` to run workers on two GPUs.

```bash
checkpoint=$(bash -c 'source experiments/shared_config.sh && printf "%s\n" "$MC_CKPT"')
COGFORMER_SIM_BACKEND=gpu .venv/bin/python -m experiments.experiment_1.ensemble_metrics_sweep \
    --checkpoint "$checkpoint" \
    --outdir "${STUDY_ROOT:-outputs}/evaluations/ensemble_1000_reproduction" \
    --interaction_policy optional --encoder_structure_conditioning --gpu_ids 0
```

The script generates the design plan using its default seed and writes the final
report to `reports/metrics_1000.md` under the selected output directory.

The prepared replay uses the original checkpoint, exact 1,000-design plan, and
sampling settings. It generates fresh datasets, since the old run discarded draws
and did not reset the separate Numba RNG. The new run seeds NumPy, PyTorch, and
Numba per configuration and records new and original input hashes.
With the original continuation files restored under `outputs/continuation/`,
launch or resume its frozen source with:

```bash
.venv/bin/python outputs/continuation/ensemble_metrics_1000_bayesflow_20261105/launch.py
```

Results are written to
`outputs/evaluations/ensemble_1000_bayesflow/`, with reports every
200 configurations. The original evaluation discarded its posterior draws, so this
replay repeats inference. See the README in that output directory for details.

# BayesFlow benchmark ensemble plots

Overlay the five saved continuous benchmark cases for DDM, RDM, CDM, and LBA
using the same recovery, ECDF, coverage, and metric grids and case colors as
CogFormer. Global pi is plotted separately. No checkpoints or new inference are
needed:

```bash
.venv/bin/python -m experiments.experiment_1a.model_family_bf_benchmark_ensemble \
    --data_dir outputs/data/model_family \
    --outdir outputs/figures/model_family/bf/ensemble_benchmark
```

Inputs are `<family>_<case>_data.npz` files from `model_family_bf_validate`.
Each family produces eight PDFs, plus a shared `manifest.json` recording input
paths, dataset/draw counts, outputs, and the log-gamma seed. Metric tiles report
the mean, SD, and number of cases in which that coefficient is active; NRMSE
uses range normalization. Use `--families ddm rdm` to select families or
`--no-metrics` to omit metric heatmaps.

# Citation
[TBD]
