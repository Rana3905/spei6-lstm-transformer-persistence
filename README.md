# LSTM and Transformer classifiers against persistence: one-month-ahead SPEI-6 drought-severity classification

Code and results accompanying the manuscript *Controlled Comparison of LSTM and Transformer Classifiers
against Persistence for One-Month-Ahead SPEI-6 Drought-Severity Classification in a Central Asian Grid
Sample* (Deep Learning course project, Al-Farabi Kazakh National University, 2026/2027).

The repository contains what the manuscript's results rest on:

- `semester/`: the source code used for the reported experiments (dataset construction, models,
  training, metrics, baselines and the paired month-block bootstrap), with `frozen_h0/`, three
  previously developed baseline modules that the code imports (code unchanged);
- `data/`: the processed h = 1 dataset the models were trained, validated and tested on;
- `original_runs/`: the recorded outputs of the 12 controlled training runs and the two baselines;
- `checkpoints/`: the 12 trained models;
- `results/`: the analysis outputs and figures reported in the manuscript.

## The study in brief

- **Task:** predict the drought-severity class of the 6-month Standardised Precipitation–Evapotranspiration
  Index (SPEI-6) one month ahead, from the previous six monthly SPEI-6 values.
- **Data:** 500 randomly sampled 0.05° cells of the High Resolution SPEI dataset for Central Asia
  (40.625–49.975°N, 46.525–87.275°E; no country mask), 1981–2018. Per-cell chronological 70/15/15 split:
  155,480 training, 33,496 validation and 33,496 test windows (test targets 2012-12 to 2018-12).
- **Classes:** 0 Near-normal or wetter (SPEI ≥ −1.0) · 1 Moderate drought (−1.5 ≤ SPEI < −1.0) ·
  2 Severe drought (−2.0 ≤ SPEI < −1.5) · 3 Extreme drought (SPEI < −2.0). The code and figures use the
  short labels None, Mild, Moderate and Severe+ for these four classes.
- **Models:** LSTM-last, LSTM-attention, Transformer-1 and Transformer-2 (14,020–29,572 parameters),
  trained with one shared recipe, three seeds each (42, 123, 2026).
- **Baselines:** persistence (the class at month *t* carried forward) and the majority class.
- **Primary metric:** Macro F1.

### Models

All four share the same input, classification head and training recipe, and differ only in the temporal
encoder (`semester/models.py`):

| Model | Encoder | Parameters |
|---|---|---|
| LSTM-last (`lstm_last`) | Linear 1→24, LayerNorm, ReLU, dropout 0.2; one-layer LSTM (64 units); summary = last hidden state | 25,348 |
| LSTM-attention (`lstm_attn`) | the same LSTM; summary = additive attention pooling over the six hidden states | 29,572 |
| Transformer-1 (`tf1`) | Linear 1→32; sinusoidal positional encoding; 1 pre-norm encoder layer (4 heads, feed-forward 128, dropout 0.1); mean pooling | 14,020 |
| Transformer-2 (`tf2`) | as Transformer-1 with 2 encoder layers | 26,724 |

Shared head: dropout 0.4 → Linear(·, 32) → ReLU → Linear(32, 4). The inputs are months *t*−5 … *t* only,
so no causal mask is needed.

### Results (test set)

| Model | Macro F1 (mean of 3 seeds) | Difference from persistence |
|---|---|---|
| Persistence | 0.5546 | — |
| Majority class | 0.2292 | — |
| LSTM-last | 0.5646 | +0.00996 |
| LSTM-attention | 0.5641 | +0.0095 |
| Transformer-1 | 0.5621 | +0.0075 |
| Transformer-2 | 0.5633 | +0.0087 |

All four models were above persistence for every seed, but **none met the decision rule committed
before the full training runs**. That rule required a mean difference of at least 0.01 and 95%
paired month-block bootstrap intervals above zero at block lengths of 6 and 12 months. Persistence
also had higher accuracy (0.8618) than every model (seed means 0.8425–0.8470). The bootstrap intervals
and further analyses are in `results/h1_report.json` and `results/h1_supplementary.json`, and can be
recomputed with the analysis commands below.

### Results of the 12 individual runs (test set)

The manuscript reports each model as the mean and standard deviation over its three seeds. The individual
runs behind those summaries, read from `original_runs/core/<model>/h1/seed<seed>/metrics.json`:

| Model | Seed | Macro F1 | Difference from persistence | Accuracy | Extreme-drought recall | Best epoch | Epochs run |
|---|---|---|---|---|---|---|---|
| LSTM-last | 42 | 0.5624 | +0.0078 | 0.8505 | 0.3720 | 21 | 51 |
| LSTM-last | 123 | 0.5638 | +0.0092 | 0.8457 | 0.4573 | 28 | 58 |
| LSTM-last | 2026 | 0.5675 | +0.0129 | 0.8434 | 0.4106 | 16 | 46 |
| LSTM-attention | 42 | 0.5638 | +0.0092 | 0.8512 | 0.4512 | 21 | 51 |
| LSTM-attention | 123 | 0.5656 | +0.0110 | 0.8455 | 0.4431 | 28 | 58 |
| LSTM-attention | 2026 | 0.5628 | +0.0082 | 0.8442 | 0.3862 | 16 | 46 |
| Transformer-1 | 42 | 0.5606 | +0.0060 | 0.8454 | 0.4654 | 21 | 51 |
| Transformer-1 | 123 | 0.5627 | +0.0082 | 0.8433 | 0.4939 | 21 | 51 |
| Transformer-1 | 2026 | 0.5630 | +0.0084 | 0.8427 | 0.4573 | 11 | 41 |
| Transformer-2 | 42 | 0.5640 | +0.0094 | 0.8454 | 0.4695 | 21 | 51 |
| Transformer-2 | 123 | 0.5595 | +0.0049 | 0.8405 | 0.4797 | 15 | 45 |
| Transformer-2 | 2026 | 0.5664 | +0.0118 | 0.8416 | 0.4573 | 16 | 46 |

Persistence: Macro F1 0.5546. The best epoch is the one with the highest validation Macro F1, whose
weights are kept (`checkpoints/`); training stopped 30 epochs later without improvement.

## Where the manuscript's tables and figures come from

| Manuscript | Source in this repository |
|---|---|
| Table 2, Table 4 (samples, classes, split) | `data/C_h1_meta.json`; construction in `semester/data.py`, `frozen_h0/load_data_task1_kz_raw.py` |
| Table 3 (severity classes) | `spei_to_class_4` in `frozen_h0/load_data_task1_kz_raw.py` |
| Table 5 (architectures) | `semester/models.py` |
| Table 6 (training configuration) | `semester/config.py`, `semester/train.py` |
| Table 8 (test performance), Figure 1 | `results/h1_report.json` (`summaries`); `results/figures/macro_f1_severe_recall_h1.png` |
| Tables 9 and 10 (bootstrap comparisons, decision rule) | `results/h1_report.json` (`comparisons`) |
| Table 11, Figure 2 (training behaviour, learning curves) | `results/h1_report.json`; `original_runs/core/*/h1/seed*/history.csv`; `results/figures/learning_curves_*.png` |
| Table 12 (per-class F1) | `results/h1_report.json` (`per_class`), `results/h1_supplementary.json` (`vs_persistence`) |
| Table 13 (agreement, transitions, onsets), Figure 3 | `results/h1_supplementary.json` (`disagreement`), `results/h1_report.json`; `results/figures/confusion_*.png` |
| Table 14 (per year, leave-one-year-out) | `results/h1_report.json` (`per_year_macro_f1`, `leave_one_year_out_delta`) |
| §5.3, gate G2 (H0 continuity check) | `results/G2_report.json` (the H0 runs themselves are not included) |
| §5.4, gate G1 (three-epoch repeats) | `original_runs/determinism_a/`, `original_runs/determinism_b/` (the four controlled models) |
| §8.5 (reproducibility record) | `CODE_PROVENANCE.md` |

All of these files are the original outputs, copied unchanged; `SHA256SUMS.txt` lists the checksum of
every file in this repository.

## Installation

The code was run with CPython 3.12.1 on Windows 11 and the package versions in `requirements.txt`, which
are the versions of the original runs. A clean installation from `requirements.txt` has not been tested.
Create an environment and install PyTorch first, then the rest:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

- On Linux or macOS, activate with `source .venv/bin/activate`.
- The CPU build of PyTorch is enough for everything except an exact training reproduction. For training
  on an NVIDIA GPU, as in the original runs (CUDA 12.4), install
  `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` instead.
- Rebuilding the dataset from the raw file also needs `pip install -r requirements-rebuild.txt`.

All commands below are run from this folder.

## 1. Data

### Bundled dataset (default)

`data/` contains the exact h = 1 dataset used by all runs, so no download is needed to train or evaluate:

| File | Contents |
|---|---|
| `data/C_h1.npz` | `X_train`, `X_val`, `X_test` (normalised windows, shape n × 6 × 1, float32), `y_train`, `y_val`, `y_test` (classes 0–3), `means`, `stds` (normalisation constants fitted on the training inputs) |
| `data/C_h1_keys.parquet` | one row per window, row-aligned with the arrays: split, cell id, latitude, longitude, origin month *t*, target month *t*+1, raw SPEI-6 at *t* and *t*+1, class at *t* (used by persistence), barren-mask flag |
| `data/C_h1_meta.json` | sample and class counts per split, the split rule, and the SHA-256 of the two files above and of the raw `spei_6.nc` |

The training code checks `C_h1.npz` against its recorded SHA-256 every time it loads it.

**Bundled-data workflow.** Every step except a dataset rebuild works from the files in this repository alone:

| Step | Command | Reads | Raw files needed |
|---|---|---|---|
| Training (section 2) | `semester/run_experiment.py` | `data/C_h1.npz` (training, validation and test arrays), `data/C_h1_keys.parquet` | no |
| Evaluation of a trained model | written by the training run | the test arrays and split table in `data/` | no |
| Analysis (section 3) | `semester/h1_report.py`, `semester/h1_supplementary.py` | `original_runs/` (or your own runs) | no |
| Tests | `python -m pytest` | `frozen_h0/`, `semester/` | no |
| Dataset rebuild | `semester/build_data.py`, `pytest --run-rebuild` | `spei_6.nc`, `CA_green_hr_cover.nc` | yes |

The training, validation and test splits are fixed in the bundled files: each window's split is stored in
the `split` column of `C_h1_keys.parquet`, and the arrays are already split and normalised with the
training-set constants (`means`, `stds`). Nothing is re-split or re-normalised when training from them.

### Rebuilding the dataset from the raw data (optional)

1. Download `spei_6.nc` (1.1 GB) and `CA_green_hr_cover.nc` (1.2 MB) from the dataset's archive folder,
   linked as "Download" on its CEDA catalogue record (DOI 10.5285/feb1e0b5426d4f5c80f791909a3a2d37). The
   record lists the data as open access for registered and non-registered users. Save the files as
   `raw_data/spei_6.nc` and `raw_data/CA_green_hr_cover.nc`, or set the environment variables `SPEI6_NC`
   and `BARREN_MASK_NC` to their locations.
2. `pip install -r requirements-rebuild.txt`
3. `python semester/build_data.py`

The script first checks that `spei_6.nc` has the SHA-256 recorded when the original dataset was built
(`d43f9ad3b7d2e06bb09a640c997800aaf512c92b5625b87f1fb1361c757ffe82`) and stops if it differs. It writes
the rebuilt dataset to `outputs/runs/data_rebuild/` (the bundled `data/` is never overwritten) and reports
whether it is identical to the bundled dataset.

**How the dataset is built** (`semester/data.py`, `frozen_h0/load_data_task1_kz_raw.py`): crop the
bounding box 40.6–55.4°N, 46.5–87.3°E (the data end at 49.975°N); treat |SPEI| > 5 as missing; drop
cells that are missing throughout; sample 500 cells with `numpy.random.default_rng(42)`. For each
cell and month *t*: input = SPEI-6 at *t*−5 … *t*, target = class of SPEI-6 at *t*+1; windows containing
a missing value are dropped. Each cell's windows are split chronologically 70/15/15 into training,
validation and test, with an embargo that drops training (validation) windows whose target is not yet
observable at the first validation (test) origin; for h = 1 the embargo removes nothing. Inputs are
normalised with the mean and standard deviation of all training input values.

## 2. Training

```powershell
# quick check: one epoch of one model (a minute or less on a GPU)
python semester/run_experiment.py --experiment smoke --models lstm_last --horizons 1 --seeds 42 --max-epochs 1

# one full training run
python semester/run_experiment.py --experiment fresh --models lstm_last --horizons 1 --seeds 42

# the full set of 12 runs reported in the project
python semester/run_experiment.py --experiment core --models lstm_last lstm_attn tf1 tf2 --horizons 1 --seeds 42 123 2026
```

Each run writes `outputs/runs/<experiment>/<model>/h1/seed<seed>/`: `config.json` (settings and their
hash), `history.csv` (per epoch: training loss, validation loss, validation Macro F1, learning rate),
`best.pt` (weights of the epoch with the best validation Macro F1), `predictions_test.parquet`,
`predictions_val.parquet`, `metrics.json` and `manifest.json` (environment and data checksums).
An existing run folder is never overwritten; use a new experiment name.

The original runs took 10–32 minutes each on an NVIDIA GeForce RTX 3050 Laptop GPU (about 3 hours for
all 12). The code uses a GPU when one is available and otherwise the CPU; training on a CPU has not been tested or timed.

Optional arguments: `--max-epochs` and `--patience` override the recipe's limits (the learning-rate
schedule still spans 150 epochs), and `--no-deterministic` turns off the deterministic settings.

### Configuration

All settings are in `semester/config.py` (the training recipe of the H0 baseline,
unchanged); the training loop is `semester/train.py`.

| Setting | Value |
|---|---|
| Input window | 6 months, 1 feature (SPEI-6) |
| Batch size | 64 (training), 128 (evaluation) |
| Optimiser | AdamW, learning rate 5e-4, weight decay 5e-3 |
| Learning-rate schedule | linear warm-up over 5 epochs, then cosine decay to epoch 150 |
| Loss | cross-entropy, label smoothing 0.1, class weights = √(balanced weights) capped at 2.0 |
| Gradient clipping | norm 1.0 |
| Epochs, early stopping | at most 150; stop after 30 epochs without improvement in validation Macro F1; keep the best epoch |
| Seeds | 42, 123, 2026 (Python, NumPy, PyTorch and the data-loader shuffle) |
| Determinism | `cudnn.deterministic = True`, `cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| Models (`semester/models.py`) | LSTM-last 25,348 parameters; LSTM-attention 29,572; Transformer-1 14,020; Transformer-2 26,724 |

To try a different setting, change it in `semester/config.py` (or use `--max-epochs` / `--patience`)
and train under a new experiment name. A run with changed settings is a new experiment, not a
reproduction of the reported results.

### Trained models

`checkpoints/` holds the 12 trained models of the manuscript: `{lstm_last, lstm_attn, tf1, tf2}_seed{42, 123, 2026}.pt`.
Each file is the `best.pt` written by the original training run (the weights of the epoch with the best
validation Macro F1), copied unchanged. To load one:

```python
import semester  # sets up the import path
import torch
from semester.models import build_model
model = build_model("tf1")
model.load_state_dict(torch.load("checkpoints/tf1_seed42.pt", map_location="cpu", weights_only=True))
model.eval()   # input: normalised SPEI-6 windows of shape (n, 6, 1), as in data/C_h1.npz
```

Each checkpoint was checked to reproduce the test-set predictions saved by its training run
(`original_runs/core/*/h1/seed*/predictions_test.parquet`): 0 of 33,496 predictions differ.

## 3. Evaluation and analysis

```powershell
python semester/h1_report.py            # summaries, paired bootstrap comparisons, decision rule, figures
python semester/h1_supplementary.py     # bootstrap of accuracy and Severe+ metrics vs persistence; wins/losses
```

Both read the bundled outputs of the original runs (`original_runs/`) and write to
`outputs/runs/analysis/`; they train nothing. Each comparison uses 10,000 bootstrap replicates, so they
can take several minutes. The results should equal `results/h1_report.json` and
`results/h1_supplementary.json` (the comparisons involving the H0 continuity model are skipped,
because its runs are not included).

The bootstrap resamples whole target months in circular blocks of 6 and 12 months, keeps all cells of
each drawn month, recomputes Macro F1 from the pooled confusion matrix for each replicate, and compares
seed-averaged scores on identical samples (`semester/evaluate.py`; random seed 20261124).

To analyse your own runs instead: train all 12 runs with `--experiment core`, copy
`original_runs/baselines/` to `outputs/runs/baselines/` (or rebuild the data, which writes it), then run
`python semester/h1_report.py --runs-dir outputs/runs --out outputs/runs/analysis_fresh`.

## 4. Tests

```powershell
python -m pytest                     # model and evaluation tests (a few seconds)
python -m pytest --run-rebuild       # also rebuilds the dataset from spei_6.nc and checks it equals data/
```

`semester/tests/test_models_eval.py` checks the models (output shapes, parameter counts, no information
flow between samples), the metrics against scikit-learn and the bootstrap. `semester/tests/test_data_leakage.py`
checks the split rule, that inputs contain no future values and that labels and normalisation use no
held-out data; it needs the raw files (section 1) and runs only with `--run-rebuild`.

## 5. Reproducibility

- **Recorded results.** The predictions, metrics, training histories and analysis outputs in
  `original_runs/` and `results/` are the files written by the original runs and analyses, unchanged.
- **Trained models.** Each checkpoint reproduces its saved test-set predictions exactly (section 2).
- **Fresh training.** The original runs used an NVIDIA GeForce RTX 3050 Laptop GPU, PyTorch 2.6.0+cu124
  (CUDA 12.4), Python 3.12.1 and Windows 11, with deterministic settings. Two separate three-epoch repeats of
  each model reproduced the first three epochs of the full runs exactly (`original_runs/determinism_a`,
  `determinism_b`; gate G1). On other hardware or software, dropout random numbers and floating-point
  arithmetic differ, so a fresh run gives a similar but not identical model; these differences have not been
  measured. For reference, the standard deviation of Macro F1 across the three seeds was 0.0013–0.0035 per model.
- **Analysis.** The bootstrap depends only on the saved predictions and NumPy's random generator (seed
  20261124), so `h1_report.py` and `h1_supplementary.py` should reproduce `results/` with the listed versions.
- **Data rebuild.** Reproduces `data/` only from the same `spei_6.nc` file (checked by SHA-256).

## Repository contents

```
README.md, CODE_PROVENANCE.md   this file; source version and every change to the extracted code
SHA256SUMS.txt                  SHA-256 of every file in this repository
requirements.txt                package versions (requirements-rebuild.txt: only for a data rebuild)
pytest.ini, conftest.py         test settings
semester/                       source code of the reported experiments
  config.py                     all settings
  data.py                       dataset construction, split, embargo, normalisation, loading
  models.py                     the four architectures (and the H0 wrapper)
  train.py                      training loop, early stopping, evaluation, run records
  metrics.py, baselines.py, evaluate.py   metrics, persistence and majority, bootstrap and figures
  run_experiment.py, build_data.py, h1_report.py, h1_supplementary.py   command-line entry points
  legacy_h0.py, paths.py, provenance.py, leakage.py   helpers from the development repository's framework
  conftest.py, tests/           tests
frozen_h0/                      three previously developed baseline modules reused in this project (code unchanged)
data/                           the h = 1 dataset (section 1)
original_runs/
  core/<model>/h1/seed<seed>/   config, training history, metrics and test predictions of each of the 12 runs
  baselines/                    persistence and majority metrics and predictions
  determinism_a/, determinism_b/  the three-epoch repeats of gate G1 (config, history)
checkpoints/                    the 12 trained models
results/
  h1_report.json                summaries, paired bootstrap comparisons, decision rule, per-year and LOYO results
  h1_supplementary.json         supplementary bootstrap, transitions, onsets and disagreement analysis
  G2_report.json                H0 continuity check (gate G2)
  figures/                      Figures 1-3 of the manuscript (the Macro F1 figure also shows the H0 model)
outputs/                        created when you train or analyse (not part of the repository)
```

## Provenance

`semester/` contains the source code used for the reported experiments. `frozen_h0/` contains three
previously developed baseline modules reused in this project, with their code unchanged: dataset construction (loading, cell sampling, windows, class
thresholds and normalisation; `load_data_task1_kz_raw.py`), the H0 LSTM-attention model (`model_lstm_attention.py`) and the metric
functions (`metrics_task_spec.py`). Both were copied from the commit of the development repository recorded
by all 12 training runs. `CODE_PROVENANCE.md` lists the source and extracted checksum of every code file and
shows every change as a diff; comments, docstrings and blank lines have since been removed from the
code files, with the code itself unchanged. The checkpoints, dataset, predictions and results were copied unchanged;
`SHA256SUMS.txt` lists the checksum of every file. The development repository itself is not public.

## Data source, citation and licensing

This section gives the citation and licence of the SPEI data used in this study. The data licence applies
to the data only, not to the code; no licence has yet been chosen for the code.

### Third-party dataset: High Resolution SPEI for Central Asia (Open Government Licence v3.0)

All SPEI-6 values in this repository come from `spei_6.nc` of this dataset. The citation required by its
CEDA catalogue record:

> Pyarali, K.; Peng, J.; Disse, M.; Tuo, Y. (2022): High resolution Standardized Precipitation
> Evapotranspiration Index (SPEI) dataset for Central Asia. NERC EDS Centre for Environmental Data
> Analysis, 28 February 2022. doi:10.5285/feb1e0b5426d4f5c80f791909a3a2d37.

The dataset is described in: Pyarali, K., Peng, J., Disse, M. and Tuo, Y. (2022) 'Development and
application of high resolution SPEI drought dataset for Central Asia', *Scientific Data*, 9, 172.
https://doi.org/10.1038/s41597-022-01279-5

**Licence.** The CEDA catalogue record (https://catalogue.ceda.ac.uk/uuid/feb1e0b5426d4f5c80f791909a3a2d37)
and the licence file in the dataset's archive folder, both read on 21 December 2026, state that use of the
data is covered by the Open Government Licence v3.0
(http://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The record lists the data as
open access, classifies the use as "attribution required" and "open use permitted", and requires users to
cite the data with the citation given on the catalogue record.

**Conditions.** The licence allows the information to be copied, published, distributed, transmitted and
adapted, commercially and non-commercially, on condition that the source is acknowledged with the
attribution statement the provider specifies (here, the citation above) and, where possible, a link to the
licence. It gives no right to suggest official status or endorsement, provides the information "as is"
without warranty, and does not cover third-party rights that the provider is not authorised to license.

**Derived files in this repository.** `data/` (SPEI-6 windows, split table and class labels) and the
predictions and results in `original_runs/` and `results/` are derived from this dataset. They are included with the attribution and licence
link given in this section. The dataset authors and CEDA do not endorse this project.

### Upstream sources of the SPEI dataset: CHIRPS and GLEAM

According to the abstract of its CEDA record, the SPEI dataset was produced using the Climate Hazards group
InfraRed Precipitation with Station (CHIRPS) precipitation dataset and the Global Land Evaporation Amsterdam
Model (GLEAM) potential evaporation dataset. This repository contains no CHIRPS or GLEAM data, only values
derived from the SPEI dataset. Please also acknowledge CHIRPS and GLEAM according to
their providers' terms when reusing the data.

### Vegetation mask: MODIS MCD12Q1

`CA_green_hr_cover.nc` is distributed in the same archive folder as the SPEI files, which the folder's
licence file places under the OGL v3.0. Its metadata states that the MODIS land-cover product (MCD12Q1) was
used to prepare it. The mask file is not in this repository; only a flag derived from it is (the `barren_mask`
column of `data/C_h1_keys.parquet`).

### The project's own code

The code in this repository was written by the author, who owns it. No software licence has been chosen
yet, so no permission to reuse the code is granted beyond what the law allows. The Open Government Licence
v3.0 applies only to the SPEI data and the files derived from it, not to the code.
