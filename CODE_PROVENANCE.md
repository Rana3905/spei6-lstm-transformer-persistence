# Code provenance

This package contains the code that trained and evaluated the 12 controlled runs (four models x three
seeds, h = 1), copied from the project's development repository, which is not public. This document
records which source version was copied, the checksum of every source and package file, and every
modification. The extraction was done by a script that applied each change as an exact text replacement
(each had to match exactly once); the diffs at the end are generated from the git objects.

**Note on this repository.** This document was written for a fuller local package (the "defence
package") from which this repository was selected. Everything below applies unchanged to the files
included here, with these differences:

- Not included here: the demonstration and verification tools (`demo_predict.py`, `drought_demo/`,
  `verify_package.py`, `run_demo.ps1`, `run_verify.ps1`, `expected_output/`), their inputs in `assets/`, the
  package's own tests and helper (`semester/tests/test_package.py`, `semester/tests/test_equivalence.py`,
  `semester/equivalence.py`), `original_runs/run_environment.json` and `assets/MANIFEST.json`, and copies of
  per-run files under `results/` that duplicate `original_runs/`. References to them below describe the
  fuller package.
- All comments, docstrings and blank lines were removed from the Python files in this repository, and
  comment lines from the configuration files. The code itself is unchanged: each Python file has the same
  abstract syntax tree as the extracted file once docstrings are ignored. Section 3 gives the checksums of the
  files in this repository; the diffs in the appendix show the changes made during extraction, before this
  clean-up, so docstring and comment lines shown there are no longer in the files.
- The trained checkpoints are in `checkpoints/` (in the fuller package: `assets/checkpoints/`), byte-identical.
- `SHA256SUMS.txt` lists the SHA-256 of every file in this repository; the source paths and source
  checksums of the data and records are those listed in section 5 and in the fuller package's manifest.
- The root `conftest.py` and `pytest.ini` keep only the `--run-rebuild` option, because the tests that used
  the other options are not included.

**Summary.** The model architectures, data construction (sampling, windows, per-cell 70/15/15 split,
embargo rule, normalisation, class thresholds), training recipe (class weights, label smoothing, AdamW,
warm-up + cosine schedule, gradient clipping, early stopping on validation Macro F1, seeds, determinism
settings), metrics and bootstrap analysis are unchanged. The modifications are limited to imports, file
locations, replacing checks that read files of the development repository with equivalent checks on the
bundled files, restricting the scope to h = 1, and test selection. No file was simplified or redesigned.

## 1. Source commit of the 12 controlled runs

Every run wrote a `manifest.json` with the git state of the repository at the start of the run. All 12
record the same commit:

- run commit: `de49b9bf15b514c12c758d42a520391e740b50cc`, 2026-11-24 19:55:19 +0500  Semester h=1: H0 reproduction runs (3 seeds), G2 report, run-failure logging
- next commit (adds the run outputs, reports and the post-hoc `h1_supplementary.py`): `ba89883a4a6a02160e32fa62cd6f57dcd14f1e13`, 2026-11-24 23:13:12 +0500  Semester h=1: 12 controlled runs, consolidated report, supplementary analysis
- HEAD of the development repository when this package was made: `f8b6c2b81751517934686d81ea6fb13ccbb5fba2`

| Model | Seed | Started | Finished | Commit | Uncommitted paths | Config hash |
|---|---|---|---|---|---|---|
| lstm_last | 42 | 2026-11-24T19:57:21 | 2026-11-24T20:08:19 | `de49b9bf15` | 1 | `680ab777bb6b` |
| lstm_last | 123 | 2026-11-24T20:08:20 | 2026-11-24T20:20:29 | `de49b9bf15` | 2 | `04c6a86cf657` |
| lstm_last | 2026 | 2026-11-24T20:20:29 | 2026-11-24T20:52:41 | `de49b9bf15` | 2 | `89ab0fdac718` |
| lstm_attn | 42 | 2026-11-24T20:52:41 | 2026-11-24T21:04:54 | `de49b9bf15` | 3 | `cb22610ffe48` |
| lstm_attn | 123 | 2026-11-24T21:04:54 | 2026-11-24T21:17:54 | `de49b9bf15` | 3 | `8dbb16d14d96` |
| lstm_attn | 2026 | 2026-11-24T21:17:54 | 2026-11-24T21:28:17 | `de49b9bf15` | 3 | `3a92c3db9361` |
| tf1 | 42 | 2026-11-24T21:28:17 | 2026-11-24T21:42:30 | `de49b9bf15` | 4 | `90211490c0b3` |
| tf1 | 123 | 2026-11-24T21:42:31 | 2026-11-24T21:56:46 | `de49b9bf15` | 4 | `1ada3eef8782` |
| tf1 | 2026 | 2026-11-24T21:56:46 | 2026-11-24T22:08:29 | `de49b9bf15` | 4 | `060e473f9254` |
| tf2 | 42 | 2026-11-24T22:08:29 | 2026-11-24T22:29:34 | `de49b9bf15` | 5 | `a4d1df7f4bf9` |
| tf2 | 123 | 2026-11-24T22:29:34 | 2026-11-24T22:48:19 | `de49b9bf15` | 5 | `4845bb1899dd` |
| tf2 | 2026 | 2026-11-24T22:48:20 | 2026-11-24T23:08:01 | `de49b9bf15` | 5 | `b79f937ef336` |

The manifests record the working tree as "dirty" with 1 to 5 uncommitted paths. The number grows by one
as each new model's output folder appears (and the run log changes after the first run), which is
consistent with the uncommitted paths being run outputs. Commit `ba89883` adds only run outputs, reports, figures
and `h1_supplementary.py`; no training, model, data, configuration or metrics source changed between the
run commit and HEAD (table below). The manifests do not list the uncommitted paths, so this is an
inference from those facts, not a recorded list.

Run environment (identical in all 12 manifests): Python 3.12.1, Windows-11-10.0.26300-SP0, PyTorch
2.6.0+cu124 (CUDA 12.4), NVIDIA GeForce RTX 3050 Laptop GPU, numpy 2.4.4, pandas
3.0.2, scikit-learn 1.6.1, scipy 1.17.1, pyarrow 23.0.1, matplotlib
3.10.9; `cudnn.deterministic = True`, `cudnn.benchmark = False`,
`use_deterministic_algorithms(True)`. Note on scikit-learn: the manifests record the imported version as
1.6.1 and the installed distribution metadata as 1.4.2 (two installations overlapped and
version 1.6.1 was the one loaded), so `requirements.txt` pins 1.6.1.

## 2. Source files: checksums at the run commit, at HEAD and in the working tree

SHA-256 of each source file used by the package, as stored at the run commit (`de49b9b`), at HEAD
(`f8b6c2b`) and in the working tree of the development repository on the day of extraction.

| Source file | at `de49b9b` | at HEAD | working tree | |
|---|---|---|---|---|
| `research/semester/__init__.py` | `161e6a19041dccd5e91fe83a09183124d7d5c15f36ec6fc267cbc70f3afd2358` | `161e6a19041dccd5e91fe83a09183124d7d5c15f36ec6fc267cbc70f3afd2358` | `161e6a19041dccd5e91fe83a09183124d7d5c15f36ec6fc267cbc70f3afd2358` | identical |
| `research/semester/config.py` | `d9819088eb5d1685ab55895afad5f654f152c8b8c46471c2dd1b2ce5bde9e918` | `d9819088eb5d1685ab55895afad5f654f152c8b8c46471c2dd1b2ce5bde9e918` | `d9819088eb5d1685ab55895afad5f654f152c8b8c46471c2dd1b2ce5bde9e918` | identical |
| `research/semester/models.py` | `1e4abe35d34704e9a6cd3ef841a1f18ad9d63dd1e010b221712c2d782fedb57b` | `1e4abe35d34704e9a6cd3ef841a1f18ad9d63dd1e010b221712c2d782fedb57b` | `cb0edadbed835f91d64580ac639bf5970baabc5d3c2e042bd70817f2eb212345` | working tree differs (see below) |
| `research/semester/data.py` | `5a17bfbf329151fe5cdec0e3e92e3864487506884384b6efdcdec514804a777b` | `5a17bfbf329151fe5cdec0e3e92e3864487506884384b6efdcdec514804a777b` | `5a17bfbf329151fe5cdec0e3e92e3864487506884384b6efdcdec514804a777b` | identical |
| `research/semester/train.py` | `e3aa3828a175b433712feea4b4f1d74c1356815e6bfb3c357c5a0800a9cd7152` | `e3aa3828a175b433712feea4b4f1d74c1356815e6bfb3c357c5a0800a9cd7152` | `e3aa3828a175b433712feea4b4f1d74c1356815e6bfb3c357c5a0800a9cd7152` | identical |
| `research/semester/metrics.py` | `7de8173c9d53aa4c0046870e53e53fce0e528d7a9ded210244a0b12151c39c05` | `7de8173c9d53aa4c0046870e53e53fce0e528d7a9ded210244a0b12151c39c05` | `7de8173c9d53aa4c0046870e53e53fce0e528d7a9ded210244a0b12151c39c05` | identical |
| `research/semester/baselines.py` | `b9af61ea9d3b7b37374da7162fa94185e2519b73fd2d7a998af6f85b936686be` | `b9af61ea9d3b7b37374da7162fa94185e2519b73fd2d7a998af6f85b936686be` | `b9af61ea9d3b7b37374da7162fa94185e2519b73fd2d7a998af6f85b936686be` | identical |
| `research/semester/evaluate.py` | `93b11ad3a044bc6ec61e418891979395a373502c1b1b9d7d1100858af4a60225` | `93b11ad3a044bc6ec61e418891979395a373502c1b1b9d7d1100858af4a60225` | `93b11ad3a044bc6ec61e418891979395a373502c1b1b9d7d1100858af4a60225` | identical |
| `research/semester/run_experiment.py` | `2858e24a461426a47512e4267f7ccdb1a6097c0b5142cc4033db5c67cd79ae00` | `2858e24a461426a47512e4267f7ccdb1a6097c0b5142cc4033db5c67cd79ae00` | `2858e24a461426a47512e4267f7ccdb1a6097c0b5142cc4033db5c67cd79ae00` | identical |
| `research/semester/build_data.py` | `cd849552494897b5d9cad47a2927d5a091f1a27392c2180128eb38e676885d60` | `cd849552494897b5d9cad47a2927d5a091f1a27392c2180128eb38e676885d60` | `cd849552494897b5d9cad47a2927d5a091f1a27392c2180128eb38e676885d60` | identical |
| `research/semester/h1_report.py` | `4982247dc2063ff9c3d7d99a448d0a0c4fa4293369b4ad13bf986dcc2688d9dd` | `4982247dc2063ff9c3d7d99a448d0a0c4fa4293369b4ad13bf986dcc2688d9dd` | `4982247dc2063ff9c3d7d99a448d0a0c4fa4293369b4ad13bf986dcc2688d9dd` | identical |
| `research/semester/h1_supplementary.py` | `—` | `cb2fb315db1c5480b2495a2be755273b911e66712404e506216b548d09e9a930` | `cb2fb315db1c5480b2495a2be755273b911e66712404e506216b548d09e9a930` | not in de49b9b; added in ba89883 (after the runs); HEAD = working tree = ba89883 |
| `research/semester/conftest.py` | `997d474230b1dcb61489dad677e98045895b4d9b3f3d36211347dc6d04009af1` | `997d474230b1dcb61489dad677e98045895b4d9b3f3d36211347dc6d04009af1` | `997d474230b1dcb61489dad677e98045895b4d9b3f3d36211347dc6d04009af1` | identical |
| `research/semester/pytest.ini` | `737ca65d1d51c86072275a860669160b0328f8c0291a9f817a6aff3639e5489d` | `737ca65d1d51c86072275a860669160b0328f8c0291a9f817a6aff3639e5489d` | `737ca65d1d51c86072275a860669160b0328f8c0291a9f817a6aff3639e5489d` | identical |
| `research/semester/tests/test_data_leakage.py` | `21a86649e80bc4bcda8d90fa77ea819d7019844fc622beb6c949a25e6f11d551` | `21a86649e80bc4bcda8d90fa77ea819d7019844fc622beb6c949a25e6f11d551` | `21a86649e80bc4bcda8d90fa77ea819d7019844fc622beb6c949a25e6f11d551` | identical |
| `research/semester/tests/test_models_eval.py` | `f07c7c00b7563e38b9d22da15b279cd95283c1bd4e6b9bd9256e75b3317805ae` | `f07c7c00b7563e38b9d22da15b279cd95283c1bd4e6b9bd9256e75b3317805ae` | `f07c7c00b7563e38b9d22da15b279cd95283c1bd4e6b9bd9256e75b3317805ae` | identical |
| `load_data_task1_kz_raw.py` | `0a3c761c9f5c00af9849538d04ee934a991f313dd16e23cdfa19f4de7b0c99c5` | `0a3c761c9f5c00af9849538d04ee934a991f313dd16e23cdfa19f4de7b0c99c5` | `0a3c761c9f5c00af9849538d04ee934a991f313dd16e23cdfa19f4de7b0c99c5` | identical |
| `model_lstm_attention.py` | `4fdbd6d9fc553b39ef118cb8453fdc957477b478c18e29efe46b028aeac6e7ae` | `4fdbd6d9fc553b39ef118cb8453fdc957477b478c18e29efe46b028aeac6e7ae` | `4fdbd6d9fc553b39ef118cb8453fdc957477b478c18e29efe46b028aeac6e7ae` | identical |
| `metrics_task_spec.py` | `d52dcde0704d3607c43ffdec0f505644a4e820f98fc594ab4801386524e96029` | `d52dcde0704d3607c43ffdec0f505644a4e820f98fc594ab4801386524e96029` | `d52dcde0704d3607c43ffdec0f505644a4e820f98fc594ab4801386524e96029` | identical |
| `research/framework/kzdrought/paths.py` | `13531d407502add94bb2da0b70998337a8dd9f35e8ce2a70eb2e43d0f6b87e68` | `13531d407502add94bb2da0b70998337a8dd9f35e8ce2a70eb2e43d0f6b87e68` | `13531d407502add94bb2da0b70998337a8dd9f35e8ce2a70eb2e43d0f6b87e68` | identical |
| `research/framework/kzdrought/config.py` | `dadd93d5b7e531426c8af1a61ae27d42e20bde47cd166121ce7ba1252ac7a1da` | `dadd93d5b7e531426c8af1a61ae27d42e20bde47cd166121ce7ba1252ac7a1da` | `dadd93d5b7e531426c8af1a61ae27d42e20bde47cd166121ce7ba1252ac7a1da` | identical |
| `research/framework/kzdrought/provenance/environment.py` | `8d2f811e8103e32b4fbad87b43bb3ec3f4194285cb27e4cf58deb1d0042e84f6` | `8d2f811e8103e32b4fbad87b43bb3ec3f4194285cb27e4cf58deb1d0042e84f6` | `8d2f811e8103e32b4fbad87b43bb3ec3f4194285cb27e4cf58deb1d0042e84f6` | identical |
| `research/framework/kzdrought/legacy/h0.py` | `42637f40fc3a6d6ac6b8be96c428bccc25ccfd556fcaef60b6b057e872535b31` | `42637f40fc3a6d6ac6b8be96c428bccc25ccfd556fcaef60b6b057e872535b31` | `42637f40fc3a6d6ac6b8be96c428bccc25ccfd556fcaef60b6b057e872535b31` | identical |
| `research/framework/kzdrought/leakage.py` | `9bdb63fd069abf77428b5e836522f1eab8ab77f98b322c744d9043f7f6be5d33` | `9bdb63fd069abf77428b5e836522f1eab8ab77f98b322c744d9043f7f6be5d33` | `9bdb63fd069abf77428b5e836522f1eab8ab77f98b322c744d9043f7f6be5d33` | identical |

The only working-tree difference is `research/semester/models.py`: an uncommitted edit of the module
docstring (the description of the encoders). Its code is identical to the run commit (abstract syntax
trees equal once docstrings are removed). The package copies the run-commit version.

## 3. Package code files

| Package file | Source @ commit | Kind | SHA-256 (first 16) |
|---|---|---|---|
| `frozen_h0/load_data_task1_kz_raw.py` | `load_data_task1_kz_raw.py` @ `de49b9b` | unchanged | `45cc08405bfe457c` |
| `frozen_h0/model_lstm_attention.py` | `model_lstm_attention.py` @ `de49b9b` | unchanged | `c3e609dc800f6bfb` |
| `frozen_h0/metrics_task_spec.py` | `metrics_task_spec.py` @ `de49b9b` | unchanged | `bc77033f74010cee` |
| `semester/__init__.py` | `research/semester/__init__.py` @ `de49b9b` | edited | `a07165e4242b5208` |
| `semester/config.py` | `research/semester/config.py` @ `de49b9b` | unchanged | `fcb27e3db421eb2f` |
| `semester/baselines.py` | `research/semester/baselines.py` @ `de49b9b` | unchanged | `2e36736dcc8ecec5` |
| `semester/evaluate.py` | `research/semester/evaluate.py` @ `de49b9b` | unchanged | `eb8241a4c6b9f70a` |
| `semester/models.py` | `research/semester/models.py` @ `de49b9b` | edited | `55fe9a806d6fb920` |
| `semester/metrics.py` | `research/semester/metrics.py` @ `de49b9b` | edited | `0a2cae519ca9835d` |
| `semester/train.py` | `research/semester/train.py` @ `de49b9b` | edited | `d072c5f7490a599e` |
| `semester/data.py` | `research/semester/data.py` @ `de49b9b` | edited | `4c84d7203f4bddba` |
| `semester/run_experiment.py` | `research/semester/run_experiment.py` @ `de49b9b` | edited | `8f8bafa0871a727e` |
| `semester/build_data.py` | `research/semester/build_data.py` @ `de49b9b` | edited | `b7ecda09290613b0` |
| `semester/h1_report.py` | `research/semester/h1_report.py` @ `de49b9b` | edited | `f46a60d51dd6fc84` |
| `semester/h1_supplementary.py` | `research/semester/h1_supplementary.py` @ `ba89883` | edited | `70b95c480ca95f49` |
| `semester/paths.py` | `research/framework/kzdrought/paths.py` @ `de49b9b` | replaced (paths only) | `7e6117218531c1a6` |
| `semester/legacy_h0.py` | `research/framework/kzdrought/legacy/h0.py` @ `de49b9b` | verbatim excerpt | `255645789edbe63a` |
| `semester/leakage.py` | `research/framework/kzdrought/leakage.py` @ `de49b9b` | verbatim excerpt | `9070e27b3f948d74` |
| `semester/provenance.py` | `research/framework/kzdrought/config.py + research/framework/kzdrought/provenance/environment.py` @ `de49b9b` | verbatim excerpt | `680839ee5dff4c48` |
| `semester/conftest.py` | `research/semester/conftest.py` @ `de49b9b` | edited | `1979e3661a284a83` |
| `pytest.ini` | `research/semester/pytest.ini` @ `de49b9b` | edited | `6490f91b151a5d30` |
| `semester/tests/test_models_eval.py` | `research/semester/tests/test_models_eval.py` @ `de49b9b` | edited | `0211ae7fe96877db` |
| `semester/tests/test_data_leakage.py` | `research/semester/tests/test_data_leakage.py` @ `de49b9b` | edited | `3c69b1c6c02bfed0` |

"unchanged" files have the same code as the source; as in every Python file here, their comments,
docstrings and blank lines were removed (see the note at the top). The three modules in `frozen_h0/` are the
frozen H0 modules; the extracted code imports them exactly as in the development repository.

Origin of the three baseline modules in `frozen_h0/`: they were first added to the development repository in
commit `ab3c722fb80665786bc77aab01d66e0dd5e4d579` (2026-09-26 15:49:10 +0500). No commit between `ab3c722` and
the run commit `de49b9b` changed them, and each file is byte-identical at `ab3c722` and at `de49b9b`
(source SHA-256 prefixes `0a3c761c9f5c00af` `load_data_task1_kz_raw.py`, `4fdbd6d9fc553b39`
`model_lstm_attention.py`, `d52dcde0704d3607` `metrics_task_spec.py`; full values in the table above). They
were copied from `de49b9b`, the commit recorded by the training runs.

Files written for this package (no source in the development repository): `drought_demo/` (the
dependency-light inference copy; its model classes and class function are tested to be identical to
`semester/models.py` and to the frozen `spei_to_class_4`), `demo_predict.py`, `verify_package.py`,
`run_demo.ps1`, `run_verify.ps1`, `conftest.py` (package root: the pytest options that keep the rebuild,
training and analysis tests off unless requested), `semester/equivalence.py` (the verdict logic of the
training-equivalence test), `semester/tests/test_package.py`, `semester/tests/test_equivalence.py` and the
documentation.

## 4. Every modification

**`semester/__init__.py`** (from `research/semester/__init__.py` @ `de49b9b`)

- docstring describes the package layout
- RUNS_DIR -> outputs/runs/ (was research/semester_runs/); DATA_DIR -> data/ (was research/semester_runs/data/)
- added ORIGINAL_RUNS_DIR (bundled original run outputs) and FROZEN_DIR
- sys.path: frozen_h0/ instead of research/framework/ and the project root (where the frozen modules live)
- CUBLAS_WORKSPACE_CONFIG line unchanged

**`semester/models.py`** (from `research/semester/models.py` @ `de49b9b`)

- import: kzdrought.paths -> semester.paths (package path helper)

**`semester/metrics.py`** (from `research/semester/metrics.py` @ `de49b9b`)

- import: kzdrought.paths -> semester.paths (package path helper)

**`semester/train.py`** (from `research/semester/train.py` @ `de49b9b`)

- import: kzdrought.config.stable_hash -> semester.provenance (verbatim copy)
- import: kzdrought.provenance.environment.record_environment -> semester.provenance (verbatim copy)

**`semester/data.py`** (from `research/semester/data.py` @ `de49b9b`)

- import: kzdrought.legacy.h0 -> semester.legacy_h0 (verbatim excerpt)
- import: kzdrought.paths -> semester.paths (mask file location)
- h0_reference_sha256(): reads the recorded spei_6.nc hash from data/C_h1_meta.json (same value) instead of the H0 manifest

**`semester/run_experiment.py`** (from `research/semester/run_experiment.py` @ `de49b9b`)

- docstring usage path
- docstring usage path
- docstring: output location
- sys.path and imports: research.semester -> semester

**`semester/build_data.py`** (from `research/semester/build_data.py` @ `de49b9b`)

- docstring: package paths and checks
- sys.path and imports: research.semester -> semester; kzdrought.legacy.h0 -> semester.legacy_h0; output folder REBUILD_DIR
- h0_check(): package equivalent (spei_6.nc SHA-256, mask present, bundled data unchanged) instead of calling research/freeze_h0_baseline.py
- default horizons [1] (package scope is h = 1; was [1, 3, 6])
- output folder: outputs/runs/data_rebuild/ instead of the data folder
- h = 1 verification against the bundled dataset (data/) instead of the frozen H0 arrays (not bundled)
- output folder for common_test_keys.parquet
- output folder for data_build_summary.json

**`semester/h1_report.py`** (from `research/semester/h1_report.py` @ `de49b9b`)

- docstring: package paths and the two path options
- sys.path and imports: research.semester -> semester
- paths: read run folders from RUNS_IN (default original_runs/), write to OUT (default outputs/runs/analysis/); configure() sets both
- load_metrics(): read from RUNS_IN / IN
- summarise(): read history from IN
- main(): point evaluate.py at the same run folders; check presence in IN
- main(): run log read from IN
- command line: --runs-dir and --out

**`semester/h1_supplementary.py`** (from `research/semester/h1_supplementary.py` @ `ba89883`)

- docstring usage path
- docstring: output location
- sys.path and imports: research.semester -> semester
- paths: RUNS_IN (default original_runs/) and OUT (default outputs/runs/analysis/); configure()
- main(): read from RUNS_IN; analyse only the models whose run folders are present (the H0 reproduction runs are not bundled)
- main(): loop over the models present
- main(): output path
- command line: --runs-dir and --out

**`semester/paths.py`** (from `research/framework/kzdrought/paths.py` @ `de49b9b`)

- SPEI6_NC and BARREN_MASK_NC: raw_data/ inside the package or environment variables (were files in the project root)
- ensure_project_on_path(): puts frozen_h0/ on sys.path (was the project root, where the frozen modules live)
- OUTPUTS_DIR, H0_OUTPUT_DIR and H0_MANIFEST not needed and not defined

**`semester/legacy_h0.py`** (from `research/framework/kzdrought/legacy/h0.py` @ `de49b9b`)

- only DOMAIN, _frozen, H0Sample and load_h0_sample kept (verbatim)
- imports: ..paths -> .paths (package path helper); samples.features / samples.splits not needed

**`semester/leakage.py`** (from `research/framework/kzdrought/leakage.py` @ `de49b9b`)

- only CheckResult and check_normalisation_train_only kept (verbatim)

**`semester/provenance.py`** (from `research/framework/kzdrought/config.py + research/framework/kzdrought/provenance/environment.py` @ `de49b9b`)

- stable_hash copied verbatim from kzdrought/config.py
- environment.py copied verbatim below its imports; PROJECT_ROOT now the package root

**`semester/conftest.py`** (from `research/semester/conftest.py` @ `de49b9b`)

- sys.path and import: research.semester -> semester
- sample fixture: semester.legacy_h0 instead of kzdrought.legacy.h0
- horizons fixture builds h = 1 only (was 1, 3, 6)

**`pytest.ini`** (from `research/semester/pytest.ini` @ `de49b9b`)

- moved to the package root; testpaths = semester/tests
- addopts -p no:cacheprovider (no cache folder written)
- markers rebuild, training, analysis added; slow marker text says h = 1

**`semester/tests/test_models_eval.py`** (from `research/semester/tests/test_models_eval.py` @ `de49b9b`)

- imports: research.semester -> semester (PROJECT_ROOT no longer needed)
- removed test_recipe_equals_frozen_h0_runner (the frozen H0 runner is not bundled); replaced by test_recipe_and_config_hash_equal_original_runs in test_package.py
- import in test_run_refuses_to_overwrite

**`semester/tests/test_data_leakage.py`** (from `research/semester/tests/test_data_leakage.py` @ `de49b9b`)

- docstring: when these tests run
- imports: kzdrought.paths / research.semester -> semester (DATA_DIR and common_test_keys no longer needed)
- marked rebuild (runs only with --run-rebuild)
- removed test_h1_bit_identical_to_frozen_h0c (frozen H0 arrays not bundled; the rebuild is compared with the bundled dataset in test_saved_datasets_match_fresh_build, and the bundled dataset's identity with the frozen H0 arrays is recorded in CODE_PROVENANCE.md)
- h = 1 only
- removed test_embargo_counts (h = 3, 6 only; outside the package scope)
- h = 1 only
- h = 1 only; import kzdrought.leakage -> semester.leakage
- removed test_common_target_months_across_horizons (needs h = 3, 6)
- h = 1 only (compares the rebuild with the bundled data/)
- moved test_baselines_reproduce_verified_h1_metrics to test_package.py (reads the bundled original baseline metrics; no rebuild needed)

## 5. Data and run records

All copied unchanged except `original_runs/run_environment.json`; SHA-256 and source paths are listed in
`assets/MANIFEST.json`.

- `original_runs/run_environment.json`: selected fields of the manifests of the 12 controlled runs and of
  the 8 determinism reruns (start and end time, configuration and data hashes, determinism flags, Python,
  platform, imported package versions, Git commit, GPU and CUDA version). The interpreter path is omitted.
  The environment is identical in all 20 manifests.
- `original_runs/determinism_a/`, `original_runs/determinism_b/`: `config.json` and `history.csv` of the
  two 3-epoch reruns of each controlled model with seed 42 (`research/semester_runs/determinism_*`), made at
  commit 1699ee8 before the controlled runs. Their epochs 1-3 equal those of the controlled runs exactly.

- `data/C_h1.npz`, `data/C_h1_keys.parquet`, `data/C_h1_meta.json`: the h = 1 dataset used by all runs
  (`research/semester_runs/data/`). Before copying, both data files were checked against the SHA-256
  recorded in `C_h1_meta.json`, which is also the dataset hash recorded in all 12 run manifests. The eight
  arrays of `C_h1.npz` are bit-identical to the frozen H0 Scenario C dataset `sequences_task1_kz_raw.npz`
  (SHA-256 `2a887a2df09f8adbfaf22354aa578e8f1d979175d2e71e4b9fa0b682221ba3f2`, as recorded in the H0 manifest); this replaces the original test
  `test_h1_bit_identical_to_frozen_h0c`, whose frozen file is not bundled.
- `original_runs/core/<model>/h1/seed<seed>/`: `config.json`, `history.csv`, `metrics.json`,
  `predictions_test.parquet` of each run; `original_runs/baselines/`: the two baselines. The run
  checkpoints (`best.pt`) are in `assets/checkpoints/` (same SHA-256 as the originals).
- `results/h1_supplementary.json`: output of `h1_supplementary.py` in the development repository.

## 6. Not included, and why

- H0 reproduction runs (`h0_lstm_attention`, commit `5bc837a`) and the historical H0 results they were
  compared with (G2): not part of the controlled comparison. The report of that check, `results/G2_report.json`,
  is included for reference. `h1_report.py` skips G2 when these runs are
  absent; `h1_supplementary.py` analyses only the models present (edit listed above).
- `run_task1_controlled.py` (frozen H0 runner), `freeze_h0_baseline.py`, `H0_BASELINE_MANIFEST.json`
  and the frozen H0 arrays: development-repository integrity checks; replaced by the checks described above.
- `manifest.json` of each run and `run_log.jsonl`: they contain local file-system paths. The facts
  needed here (commit, timing, environment, determinism settings) are reproduced in section 1 and in
  `original_runs/run_environment.json`.
- `predictions_val.parquet` of each run: not used by any analysis.
- h = 3 and h = 6 datasets and runs: outside the scope of this package.
- `spei_6.nc` (1.14 GB) and `CA_green_hr_cover.nc`: obtain from CEDA (see README.md).
- The rest of the `kzdrought` framework: only the excerpts listed above are used by this code.

## Appendix: diffs of the modified files (source at commit -> package)

### `semester/__init__.py`

```diff
--- research/semester/__init__.py @ de49b9b
+++ semester/__init__.py
@@ -2,4 +2,8 @@
 
-Built on the frozen H0 pipeline (read-only) and the P0 `kzdrought` framework.
-Outputs go to research/semester_runs/ (never to H0 files or historical results).
+Standalone copy of research/semester/ from the project's development repository (see
+CODE_PROVENANCE.md). The paths below point inside this package instead of the development repository:
+  data/            the bundled h = 1 dataset (read-only)
+  original_runs/   the bundled outputs of the 12 controlled runs and the two baselines (read-only)
+  outputs/runs/    everything the code writes: new training runs, rebuilt data, analyses (git-ignored)
+  frozen_h0/       the frozen H0 modules, code identical to the development repository
 """
@@ -10,8 +14,9 @@
 SEMESTER_DIR = Path(__file__).resolve().parent
-RESEARCH_DIR = SEMESTER_DIR.parent
-PROJECT_ROOT = RESEARCH_DIR.parent
-RUNS_DIR = RESEARCH_DIR / "semester_runs"
-DATA_DIR = RUNS_DIR / "data"
+PROJECT_ROOT = SEMESTER_DIR.parent
+RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
+DATA_DIR = PROJECT_ROOT / "data"
+ORIGINAL_RUNS_DIR = PROJECT_ROOT / "original_runs"
+FROZEN_DIR = PROJECT_ROOT / "frozen_h0"
 
-for p in (str(RESEARCH_DIR / "framework"), str(PROJECT_ROOT)):
+for p in (str(FROZEN_DIR),):
     if p not in sys.path:
```

### `semester/models.py`

```diff
--- research/semester/models.py @ de49b9b
+++ semester/models.py
@@ -40,3 +40,3 @@
 
-from kzdrought.paths import ensure_project_on_path
+from .paths import ensure_project_on_path
```

### `semester/metrics.py`

```diff
--- research/semester/metrics.py @ de49b9b
+++ semester/metrics.py
@@ -16,3 +16,3 @@
 
-from kzdrought.paths import ensure_project_on_path  # noqa: E402
+from .paths import ensure_project_on_path  # noqa: E402
```

### `semester/train.py`

```diff
--- research/semester/train.py @ de49b9b
+++ semester/train.py
@@ -33,4 +33,4 @@
 
-from kzdrought.config import stable_hash  # noqa: E402
-from kzdrought.provenance.environment import record_environment  # noqa: E402
+from .provenance import stable_hash  # noqa: E402
+from .provenance import record_environment  # noqa: E402
```

### `semester/data.py`

```diff
--- research/semester/data.py @ de49b9b
+++ semester/data.py
@@ -30,3 +30,3 @@
 
-from kzdrought.legacy import h0 as legacy  # noqa: E402
+from . import legacy_h0 as legacy  # noqa: E402
 
@@ -53,3 +53,3 @@
     import xarray as xr
-    from kzdrought.paths import BARREN_MASK_NC
+    from .paths import BARREN_MASK_NC
     with xr.open_dataset(BARREN_MASK_NC) as m:
@@ -173,4 +173,5 @@
 def h0_reference_sha256() -> str:
-    """spei_6.nc hash as frozen in the H0 manifest (avoids re-hashing 1.1 GB per run)."""
-    doc = json.loads((PROJECT_ROOT / "research" / "H0_BASELINE_MANIFEST.json").read_text(encoding="utf-8"))
-    return doc["files"]["spei_6.nc"]["sha256"]
+    """spei_6.nc hash as frozen in the H0 manifest. The H0 manifest is not part of this package; the same
+    value was written into data/C_h1_meta.json when the original datasets were built, and is read from there."""
+    doc = json.loads((DATA_DIR / "C_h1_meta.json").read_text(encoding="utf-8"))
+    return doc["spei_6_nc_sha256"]
```

### `semester/run_experiment.py`

```diff
--- research/semester/run_experiment.py @ de49b9b
+++ semester/run_experiment.py
@@ -2,6 +2,7 @@
 
-    python research/semester/run_experiment.py --experiment smoke --models lstm_last --horizons 1 --seeds 42 --max-epochs 1
-    python research/semester/run_experiment.py --experiment core --models lstm_last lstm_attn tf1 tf2 --horizons 1 --seeds 42 123 2026
+    python semester/run_experiment.py --experiment smoke --models lstm_last --horizons 1 --seeds 42 --max-epochs 1
+    python semester/run_experiment.py --experiment core --models lstm_last lstm_attn tf1 tf2 --horizons 1 --seeds 42 123 2026
 
-The full matrix is launched only after gate approval (research/semester/README.md).
+Runs are written to outputs/runs/<experiment>/ (an existing run folder is never overwritten).
+In the development repository the full matrix was launched only after gate approval.
 """
@@ -17,7 +18,7 @@
 
-sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
-import research.semester  # noqa: E402,F401
-from research.semester import RUNS_DIR  # noqa: E402
-from research.semester.config import RunConfig  # noqa: E402
-from research.semester.train import run  # noqa: E402
+sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+import semester  # noqa: E402,F401
+from semester import RUNS_DIR  # noqa: E402
+from semester.config import RunConfig  # noqa: E402
+from semester.train import run  # noqa: E402
```

### `semester/build_data.py`

```diff
--- research/semester/build_data.py @ de49b9b
+++ semester/build_data.py
@@ -1,8 +1,13 @@
-"""Build the h = 1, 3, 6 datasets and the baseline artefacts.
+"""Build the h = 1 dataset (h = 3, 6 on request) and the baseline artefacts from spei_6.nc.
 
-    python research/semester/build_data.py [--horizons 1 3 6]
+    python semester/build_data.py [--horizons 1]
 
-Writes research/semester_runs/data/ (C_h{h}.npz [git-ignored], keys parquet, meta json,
-common_test_keys.parquet) and research/semester_runs/baselines/.
-Checks H0 integrity before and after, and verifies h = 1 against the frozen arrays.
+Needs raw_data/spei_6.nc and raw_data/CA_green_hr_cover.nc (or the SPEI6_NC and BARREN_MASK_NC
+environment variables) and the packages in requirements-rebuild.txt.
+Writes outputs/runs/data_rebuild/ (C_h{h}.npz, keys parquet, meta json) and outputs/runs/baselines/;
+the bundled data/ folder is only read.
+Checks the inputs before and after (spei_6.nc SHA-256 against the value recorded when the original
+datasets were built; bundled dataset unchanged), and verifies h = 1 against the bundled dataset.
+In the development repository this script checked the frozen H0 files before and after, built
+h = 1, 3 and 6 by default, and verified h = 1 against the frozen H0 arrays.
 """
@@ -16,9 +21,14 @@
 
-sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
-import research.semester as sem  # noqa: E402,F401  (sets paths)
-from research.semester import DATA_DIR, PROJECT_ROOT, RUNS_DIR  # noqa: E402
-from research.semester.baselines import write_baselines  # noqa: E402
-from research.semester.data import build_horizon, common_test_keys, h0_reference_sha256, save_horizon  # noqa: E402
+import numpy as np
 
-from kzdrought.legacy import h0 as legacy  # noqa: E402
+sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+import semester as sem  # noqa: E402,F401  (sets paths)
+from semester import DATA_DIR, PROJECT_ROOT, RUNS_DIR  # noqa: E402
+from semester.baselines import write_baselines  # noqa: E402
+from semester.data import _sha256, build_horizon, common_test_keys, h0_reference_sha256, load_horizon, save_horizon  # noqa: E402
+from semester.paths import BARREN_MASK_NC, SPEI6_NC  # noqa: E402
+
+from semester import legacy_h0 as legacy  # noqa: E402
+
+REBUILD_DIR = RUNS_DIR / "data_rebuild"   # the bundled data/ folder is never written
 
@@ -26,7 +36,17 @@
 def h0_check() -> str:
-    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "research" / "freeze_h0_baseline.py"), "--check"],
-                       capture_output=True, text=True, cwd=PROJECT_ROOT)
-    if r.returncode != 0:
-        raise SystemExit("H0 integrity check failed:\n" + r.stdout + r.stderr)
-    return r.stdout.strip()
+    """Replaces the development repository's H0 integrity check (research/freeze_h0_baseline.py --check,
+    which verified the frozen H0 files, spei_6.nc included, against the H0 manifest; not part of this
+    package): spei_6.nc must have the SHA-256 recorded when the original datasets were built, the mask
+    file must exist, and the bundled dataset files must still match their recorded checksums."""
+    for p in (SPEI6_NC, BARREN_MASK_NC):
+        if not p.exists():
+            raise SystemExit(f"input file not found: {p} (see README.md, 'Rebuilding the dataset')")
+    got, want = _sha256(SPEI6_NC), h0_reference_sha256()
+    if got != want:
+        raise SystemExit(f"spei_6.nc SHA-256 {got} differs from the recorded {want}")
+    meta = json.loads((DATA_DIR / "C_h1_meta.json").read_text(encoding="utf-8"))
+    if _sha256(DATA_DIR / meta["keys"]) != meta["keys_sha256"]:
+        raise SystemExit("bundled data/C_h1_keys.parquet does not match its recorded checksum")
+    load_horizon(1, DATA_DIR)  # raises if data/C_h1.npz does not match its recorded checksum
+    return "spei_6.nc SHA-256 matches the recorded value; bundled data/ files match their checksums"
 
@@ -35,3 +55,3 @@
     ap = argparse.ArgumentParser()
-    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6])
+    ap.add_argument("--horizons", type=int, nargs="+", default=[1])
     args = ap.parse_args()
@@ -45,11 +65,9 @@
         built[h] = d
-        meta = save_horizon(d, spei_sha256=sha)
+        meta = save_horizon(d, out_dir=REBUILD_DIR, spei_sha256=sha)
         if h == 1:
-            rep = legacy.compare_to_frozen({**d.arrays,
-                                            "S_train": legacy._frozen("model_lstm_attention").make_zero_static(len(d.arrays["X_train"])),
-                                            "S_val": legacy._frozen("model_lstm_attention").make_zero_static(len(d.arrays["X_val"])),
-                                            "S_test": legacy._frozen("model_lstm_attention").make_zero_static(len(d.arrays["X_test"])),
-                                            "feature_names": legacy.np.array(["spei_raw"])}, "C")
-            meta["h1_bit_identical_to_frozen_H0C"] = rep["_all_identical"]
-            print("h=1 bit-identical to frozen H0-C:", rep["_all_identical"])
+            arrays, keys, _ = load_horizon(1, DATA_DIR)
+            same = (set(arrays) == set(d.arrays) and keys.equals(d.keys)
+                    and all(arrays[k].dtype == v.dtype and np.array_equal(arrays[k], v) for k, v in d.arrays.items()))
+            meta["h1_identical_to_bundled_dataset"] = same
+            print("h=1 identical to the bundled dataset (all arrays and the split table):", same)
         base = write_baselines(d.keys, h)
@@ -60,6 +78,6 @@
         ck = common_test_keys(built)
-        ck.to_parquet(DATA_DIR / "common_test_keys.parquet", index=False)
+        ck.to_parquet(REBUILD_DIR / "common_test_keys.parquet", index=False)
         summary["common_test_keys"] = {"horizons": sorted(built), "n": int(len(ck))}
         print("common (cell, target) test keys across horizons:", len(ck))
-    (RUNS_DIR / "data_build_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
+    (REBUILD_DIR / "data_build_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
     print("[post]", h0_check())
```

### `semester/h1_report.py`

```diff
--- research/semester/h1_report.py @ de49b9b
+++ semester/h1_report.py
@@ -2,5 +2,7 @@
 
-    python research/semester/h1_report.py [--n-boot 10000]
-
-Writes research/semester_runs/core/h1_report.json, h1_report.md and figures/.
+    python semester/h1_report.py [--n-boot 10000] [--runs-dir original_runs] [--out outputs/runs/analysis]
+
+Reads the run folders under --runs-dir (default: the bundled original_runs/) and writes h1_report.json,
+h1_report.md and figures/ to --out (default: outputs/runs/analysis/). In the development repository
+it read and wrote research/semester_runs/core/.
 """
@@ -16,7 +18,7 @@
 
-sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
-import research.semester  # noqa: E402,F401
-from research.semester import RUNS_DIR  # noqa: E402
-from research.semester.config import CLASS_LABELS  # noqa: E402
-from research.semester.evaluate import compare, plot_confusion, plot_learning_curves  # noqa: E402
+sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+import semester  # noqa: E402,F401
+from semester import ORIGINAL_RUNS_DIR, RUNS_DIR, evaluate  # noqa: E402
+from semester.config import CLASS_LABELS  # noqa: E402
+from semester.evaluate import compare, plot_confusion, plot_learning_curves  # noqa: E402
 
@@ -27,4 +29,13 @@
 G2_REF = {"Macro F1": 0.5648, "Accuracy": 0.8508, "tol": 0.01}   # task1_results.json, Scenario C mean
-OUT = RUNS_DIR / EXP
+RUNS_IN = ORIGINAL_RUNS_DIR     # read: RUNS_IN/<EXP>/<model>/h1/seed*/ and RUNS_IN/baselines/
+IN = RUNS_IN / EXP
+OUT = RUNS_DIR / "analysis"     # written: h1_report.json, h1_report.md, figures/
 FIG = OUT / "figures"
+
+
+def configure(runs_dir: Path, out_dir: Path) -> None:
+    """Choose the run folders to read and the folder to write (package addition; paths only)."""
+    global RUNS_IN, IN, OUT, FIG
+    RUNS_IN, OUT = Path(runs_dir), Path(out_dir)
+    IN, FIG = RUNS_IN / EXP, OUT / "figures"
 
@@ -33,4 +44,4 @@
     if model in BASELINES:
-        return [json.loads((RUNS_DIR / "baselines" / model / f"h{H}" / "metrics.json").read_text())]
-    return [json.loads((d / "metrics.json").read_text()) for d in sorted((OUT / model / f"h{H}").glob("seed*"))]
+        return [json.loads((RUNS_IN / "baselines" / model / f"h{H}" / "metrics.json").read_text())]
+    return [json.loads((d / "metrics.json").read_text()) for d in sorted((IN / model / f"h{H}").glob("seed*"))]
 
@@ -57,3 +68,3 @@
                   "best_epoch": [m["best_epoch"] for m in ms], "best_val_macro_f1": stat([m["best_val_macro_f1"] for m in ms])})
-        hist = [pd.read_csv(d / "history.csv") for d in sorted((OUT / model / f"h{H}").glob("seed*"))]
+        hist = [pd.read_csv(d / "history.csv") for d in sorted((IN / model / f"h{H}").glob("seed*"))]
         s["final_train_val_gap"] = stat([float(h.val_loss.iloc[-1] - h.train_loss.iloc[-1]) for h in hist])
@@ -87,4 +98,5 @@
 def main(only_g2: bool, n_boot: int) -> None:
+    evaluate.RUNS_DIR = RUNS_IN  # evaluate.py reads run folders from its module-level RUNS_DIR
     rep = {"h": H, "experiment": EXP}
-    present = [m for m in MODELS if len(list((OUT / m / f"h{H}").glob("seed*/metrics.json"))) == 3]
+    present = [m for m in MODELS if len(list((IN / m / f"h{H}").glob("seed*/metrics.json"))) == 3]
     rep["models_complete"] = present
@@ -95,3 +107,3 @@
                                                            "accuracy_diff", "pass")}, indent=1))
-    log = OUT / "run_log.jsonl"
+    log = IN / "run_log.jsonl"
     rep["failed_runs"] = [json.loads(l) for l in log.read_text().splitlines() if '"failed"' in l] if log.exists() else []
@@ -212,3 +224,6 @@
     ap.add_argument("--n-boot", type=int, default=10_000)
+    ap.add_argument("--runs-dir", type=Path, default=ORIGINAL_RUNS_DIR)
+    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis")
     a = ap.parse_args()
+    configure(a.runs_dir, a.out)
     main(a.g2_only, a.n_boot)
```

### `semester/h1_supplementary.py`

```diff
--- research/semester/h1_supplementary.py @ ba89883
+++ semester/h1_supplementary.py
@@ -2,3 +2,3 @@
 
-    python research/semester/h1_supplementary.py [--n-boot 10000]
+    python semester/h1_supplementary.py [--n-boot 10000] [--runs-dir original_runs] [--out outputs/runs/analysis]
 
@@ -13,3 +13,4 @@
      onset into Severe+ (origin < Severe+, target = Severe+), where persistence is always wrong.
-Writes research/semester_runs/core/h1_supplementary.json.
+Writes <--out>/h1_supplementary.json (default outputs/runs/analysis/); in the development repository it
+wrote research/semester_runs/core/h1_supplementary.json.
 """
@@ -25,6 +26,6 @@
 
-sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
-import research.semester  # noqa: E402,F401
-from research.semester import RUNS_DIR  # noqa: E402
-from research.semester.evaluate import _aligned, circular_month_blocks, load_predictions, month_confusions  # noqa: E402
+sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+import semester  # noqa: E402,F401
+from semester import ORIGINAL_RUNS_DIR, RUNS_DIR, evaluate  # noqa: E402
+from semester.evaluate import _aligned, circular_month_blocks, load_predictions, month_confusions  # noqa: E402
 
@@ -33,2 +34,10 @@
 SEV = 3
+RUNS_IN = ORIGINAL_RUNS_DIR     # run folders read (evaluate.py layout)
+OUT = RUNS_DIR / "analysis"     # h1_supplementary.json written here
+
+
+def configure(runs_dir: Path, out_dir: Path) -> None:
+    """Choose the run folders to read and the folder to write (package addition; paths only)."""
+    global RUNS_IN, OUT
+    RUNS_IN, OUT = Path(runs_dir), Path(out_dir)
 
@@ -108,3 +117,5 @@
 def main(n_boot: int) -> None:
-    preds = {m: load_predictions(m, H, EXP) for m in MODELS + ["persistence"]}
+    evaluate.RUNS_DIR = RUNS_IN  # evaluate.py reads run folders from its module-level RUNS_DIR
+    models = [m for m in MODELS if (RUNS_IN / EXP / m / f"h{H}").exists()]  # H0 reproduction runs are not bundled
+    preds = {m: load_predictions(m, H, EXP) for m in models + ["persistence"]}
     aligned, months, n_keys = _aligned(preds)
@@ -114,3 +125,3 @@
            "vs_persistence": {}, "disagreement": {}}
-    for m in MODELS:
+    for m in models:
         rep["vs_persistence"][m] = bootstrap_vs(cms[m], cms["persistence"], n_boot)
@@ -119,3 +130,4 @@
     rep["disagreement"]["persistence_reference"] = disagreement(aligned["persistence"])["mean"]
-    out = RUNS_DIR / EXP / "h1_supplementary.json"
+    OUT.mkdir(parents=True, exist_ok=True)
+    out = OUT / "h1_supplementary.json"
     out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
@@ -127,2 +139,6 @@
     ap.add_argument("--n-boot", type=int, default=10_000)
-    main(ap.parse_args().n_boot)
+    ap.add_argument("--runs-dir", type=Path, default=ORIGINAL_RUNS_DIR)
+    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis")
+    a = ap.parse_args()
+    configure(a.runs_dir, a.out)
+    main(a.n_boot)
```

### `semester/paths.py`

```diff
--- research/framework/kzdrought/paths.py @ de49b9b
+++ semester/paths.py
@@ -1,4 +1,9 @@
-"""Project-relative paths (no absolute paths anywhere in the framework)."""
+"""Package paths (replaces kzdrought/paths.py of the development repository; paths only).
+
+The raw input files are not bundled. Put them in raw_data/ or point the environment variables
+SPEI6_NC and BARREN_MASK_NC at them; they are needed only to rebuild the dataset (build_data.py).
+"""
 from __future__ import annotations
 
+import os
 import sys
@@ -6,9 +11,7 @@
 
-PROJECT_ROOT = Path(__file__).resolve().parents[3]
-RESEARCH_DIR = PROJECT_ROOT / "research"
-OUTPUTS_DIR = RESEARCH_DIR / "outputs"
-H0_OUTPUT_DIR = OUTPUTS_DIR / "h0"
-SPEI6_NC = PROJECT_ROOT / "spei_6.nc"
-BARREN_MASK_NC = PROJECT_ROOT / "CA_green_hr_cover.nc"
-H0_MANIFEST = RESEARCH_DIR / "H0_BASELINE_MANIFEST.json"
+from . import FROZEN_DIR, PROJECT_ROOT
+
+RAW_DIR = PROJECT_ROOT / "raw_data"
+SPEI6_NC = Path(os.environ.get("SPEI6_NC", RAW_DIR / "spei_6.nc"))
+BARREN_MASK_NC = Path(os.environ.get("BARREN_MASK_NC", RAW_DIR / "CA_green_hr_cover.nc"))
 
@@ -16,4 +19,4 @@
 def ensure_project_on_path() -> None:
-    """Make the frozen legacy modules (project root) importable, read-only."""
-    root = str(PROJECT_ROOT)
+    """Make the frozen H0 modules (frozen_h0/) importable, read-only."""
+    root = str(FROZEN_DIR)
     if root not in sys.path:
```

### `semester/legacy_h0.py`

```diff
--- research/framework/kzdrought/legacy/h0.py @ de49b9b
+++ semester/legacy_h0.py
@@ -1,13 +1,5 @@
-"""R-H0 legacy adapter (PROTOCOL.md v1.1, section 3.1).
+"""Excerpt of kzdrought/legacy/h0.py (R-H0 legacy adapter) from the development repository.
 
-Rebuilds the frozen H0 Scenario C and D datasets in two independent ways and checks that
-both are bit-identical to the frozen .npz files:
-  path A  the frozen loader functions themselves (build_per_location_sequences + normalize_and_guard)
-  path B  a key-tracking rebuild that mirrors the frozen loops and records, for every array row,
-          (cell_id, lat, lon, origin_idx, target_idx). Path B uses the frozen helper functions
-          (spei_to_class_4, build_features, normalize_and_guard, make_zero_static) unchanged.
-Path B's equality with the frozen arrays proves that the attached sample keys are aligned
-row by row with the frozen data.
-
-The frozen modules are imported and called only. Nothing is written to H0 files.
+Only what the h = 1 data builder needs: DOMAIN, _frozen, H0Sample and load_h0_sample, copied
+verbatim; only the imports differ. The frozen modules are imported and called only.
 """
@@ -16,3 +8,3 @@
 import importlib
-from dataclasses import dataclass, field
+from dataclasses import dataclass
 
@@ -21,10 +13,5 @@
 
-from ..paths import PROJECT_ROOT, SPEI6_NC, ensure_project_on_path
-from ..samples.features import H0_C_FEATURES, H0_D_FEATURE_ORDER, H0_D_FEATURES, effective_lookback, ordered
-from ..samples.splits import TEST, TRAIN, VAL
+from .paths import SPEI6_NC, ensure_project_on_path
 
 DOMAIN = "ceda_spei6_bbox_seed42_500"
-ARRAY_KEYS = ["X_train", "y_train", "S_train", "X_val", "y_val", "S_val", "X_test", "y_test", "S_test",
-              "means", "stds", "feature_names"]
-FROZEN_NPZ = {"C": PROJECT_ROOT / "sequences_task1_kz_raw.npz", "D": PROJECT_ROOT / "sequences_task1_kz_features.npz"}
 
@@ -43,12 +30,2 @@
     reproduction_identical: bool  # independent sampling reproduction == frozen load_and_sample_spei()
-
-
-@dataclass
-class H0Rebuild:
-    variant: str
-    arrays: dict
-    keys: pd.DataFrame
-    X_train_raw: np.ndarray       # pre-normalisation training inputs (for the leakage check)
-    X_all_raw: np.ndarray
-    meta: dict = field(default_factory=dict)
 
@@ -83,140 +60 @@
                     reproduction_identical=identical)
-
-
-def _split_per_location(per_loc: list[tuple[list, list, list]]):
-    """Mirror of the frozen per-location 70/15/15 split (int() truncation, loc-major order)."""
-    out = {TRAIN: ([], [], []), VAL: ([], [], []), TEST: ([], [], [])}
-    for loc_X, loc_y, loc_k in per_loc:
-        n_loc = len(loc_X)
-        if n_loc == 0:
-            continue
-        tr, va = int(n_loc * 0.7), int(n_loc * 0.85)
-        for sp, sl in [(TRAIN, slice(0, tr)), (VAL, slice(tr, va)), (TEST, slice(va, None))]:
-            out[sp][0].extend(loc_X[sl])
-            out[sp][1].extend(loc_y[sl])
-            out[sp][2].extend(loc_k[sl])
-    return out
-
-
-def _keys_frame(split_keys: dict, variant: str, sample: H0Sample, L: int, E: int, y_by_split: dict) -> pd.DataFrame:
-    frames = []
-    for sp in (TRAIN, VAL, TEST):
-        k = np.asarray(split_keys[sp], dtype=np.int64).reshape(-1, 2)  # (cell_id, origin_idx)
-        f = pd.DataFrame({"domain": DOMAIN, "variant": variant, "split": sp,
-                          "cell_id": k[:, 0], "origin_idx": k[:, 1]})
-        f["h"], f["n"], f["L"], f["E"] = 1, 6, L, E
-        f["target_idx"] = f["origin_idx"] + f["h"]
-        f["input_end_idx"] = f["origin_idx"]
-        f["row"] = np.arange(len(f), dtype=np.int64)
-        f["y"] = np.asarray(y_by_split[sp], dtype=np.int64)
-        f["lat"] = sample.lats[f["cell_id"].to_numpy()]
-        f["lon"] = sample.lons[f["cell_id"].to_numpy()]
-        f["target_month"] = sample.times[f["target_idx"].to_numpy()].strftime("%Y-%m")
-        frames.append(f)
-    return pd.concat(frames, ignore_index=True)
-
-
-def rebuild_c_path_a(sample: H0Sample) -> dict:
-    raw = _frozen("load_data_task1_kz_raw")
-    mla = _frozen("model_lstm_attention")
-    X_tr, y_tr, X_va, y_va, X_te, y_te = raw.build_per_location_sequences(sample.values)
-    X_tr, X_va, X_te, mean, std = raw.normalize_and_guard(X_tr, X_va, X_te)
-    return {"X_train": X_tr, "y_train": y_tr, "S_train": mla.make_zero_static(len(X_tr)),
-            "X_val": X_va, "y_val": y_va, "S_val": mla.make_zero_static(len(X_va)),
-            "X_test": X_te, "y_test": y_te, "S_test": mla.make_zero_static(len(X_te)),
-            "means": mean, "stds": std, "feature_names": np.array(raw.FEATURE_NAMES)}
-
-
-def rebuild_d_path_a(sample: H0Sample) -> dict:
-    feat = _frozen("load_data_task1_kz_features")
-    mla = _frozen("model_lstm_attention")
-    X_tr, y_tr, X_va, y_va, X_te, y_te = feat.build_per_location_sequences(sample.values)
-    X_tr, X_va, X_te, mean, std = feat.normalize_and_guard(X_tr, X_va, X_te)
-    return {"X_train": X_tr, "y_train": y_tr, "S_train": mla.make_zero_static(len(X_tr)),
-            "X_val": X_va, "y_val": y_va, "S_val": mla.make_zero_static(len(X_va)),
-            "X_test": X_te, "y_test": y_te, "S_test": mla.make_zero_static(len(X_te)),
-            "means": mean, "stds": std, "feature_names": np.array(feat.FEATURE_NAMES)}
-
-
-def rebuild_c_path_b(sample: H0Sample) -> H0Rebuild:
-    raw = _frozen("load_data_task1_kz_raw")
-    mla = _frozen("model_lstm_attention")
-    SEQ = raw.SEQ_LEN_MONTHS
-    per_loc = []
-    for loc_i in range(sample.values.shape[1]):
-        series = sample.values[:, loc_i]
-        lx, ly, lk = [], [], []
-        for t in range(SEQ - 1, len(series) - 1):
-            window = series[t - (SEQ - 1):t + 1]
-            target = series[t + 1]
-            if np.isnan(window).any() or np.isnan(target):
-                continue
-            lx.append(window)
-            ly.append(raw.spei_to_class_4(target))
-            lk.append((loc_i, t))
-        per_loc.append((lx, ly, lk))
-    sp = _split_per_location(per_loc)
-    Xr = {s: np.array(sp[s][0], dtype=np.float32).reshape(-1, SEQ, 1) for s in sp}
-    y = {s: np.array(sp[s][1], dtype=np.int64) for s in sp}
-    X_tr, X_va, X_te, mean, std = raw.normalize_and_guard(Xr[TRAIN], Xr[VAL], Xr[TEST])
-    E = effective_lookback(SEQ, H0_C_FEATURES)
-    arrays = {"X_train": X_tr, "y_train": y[TRAIN], "S_train": mla.make_zero_static(len(X_tr)),
-              "X_val": X_va, "y_val": y[VAL], "S_val": mla.make_zero_static(len(X_va)),
-              "X_test": X_te, "y_test": y[TEST], "S_test": mla.make_zero_static(len(X_te)),
-              "means": mean, "stds": std, "feature_names": np.array(raw.FEATURE_NAMES)}
-    keys = _keys_frame({s: sp[s][2] for s in sp}, "C", sample, SEQ, E, y)
-    return H0Rebuild("C", arrays, keys, Xr[TRAIN], np.concatenate([Xr[TRAIN], Xr[VAL], Xr[TEST]]),
-                     meta={"L": SEQ, "E": E, "nan_policy": "drop window if any NaN in the 6 raw values or target"})
-
-
-def rebuild_d_path_b(sample: H0Sample) -> H0Rebuild:
-    feat = _frozen("load_data_task1_kz_features")
-    mla = _frozen("model_lstm_attention")
-    SEQ, REACH, MIN_HIST = feat.SEQ_LEN_MONTHS, feat.FEATURE_REACH, feat.MIN_HISTORY
-    if [s.name for s in ordered(H0_D_FEATURES, H0_D_FEATURE_ORDER)] != list(feat.FEATURE_NAMES):
-        raise AssertionError("declared H0 D feature order differs from the frozen FEATURE_NAMES")
-    per_loc = []
-    for loc_i in range(sample.values.shape[1]):
-        series = sample.values[:, loc_i]
-        if len(series) < MIN_HIST:
-            continue  # mirrors the frozen loader (no entry appended)
-        feats = feat.build_features(series)
-        lx, ly, lk = [], [], []
-        for t in range(REACH + SEQ - 1, len(series) - 1):
-            window = feats[t - (SEQ - 1):t + 1]
-            target_val = series[t + 1]
-            if np.isnan(window).any() or np.isnan(target_val):
-                continue
-            lx.append(window)
-            ly.append(feat.spei_to_class_4(target_val))
-            lk.append((loc_i, t))
-        per_loc.append((lx, ly, lk))
-    sp = _split_per_location(per_loc)
-    nf = feat.N_FEATURES
-    Xr = {s: np.array(sp[s][0], dtype=np.float32).reshape(-1, SEQ, nf) for s in sp}
-    y = {s: np.array(sp[s][1], dtype=np.int64) for s in sp}
-    X_tr, X_va, X_te, mean, std = feat.normalize_and_guard(Xr[TRAIN], Xr[VAL], Xr[TEST])
-    E = effective_lookback(SEQ, H0_D_FEATURES)
-    arrays = {"X_train": X_tr, "y_train": y[TRAIN], "S_train": mla.make_zero_static(len(X_tr)),
-              "X_val": X_va, "y_val": y[VAL], "S_val": mla.make_zero_static(len(X_va)),
-              "X_test": X_te, "y_test": y[TEST], "S_test": mla.make_zero_static(len(X_te)),
-              "means": mean, "stds": std, "feature_names": np.array(feat.FEATURE_NAMES)}
-    keys = _keys_frame({s: sp[s][2] for s in sp}, "D", sample, SEQ, E, y)
-    return H0Rebuild("D", arrays, keys, Xr[TRAIN], np.concatenate([Xr[TRAIN], Xr[VAL], Xr[TEST]]),
-                     meta={"L": SEQ, "E": E, "feature_reach_max": REACH,
-                           "nan_policy": "nan-aware rolling statistics (nanmean/nanmin/...) inside the 12-month reach; "
-                                         "window dropped if any engineered value or the target is NaN"})
-
-
-def compare_to_frozen(arrays: dict, variant: str) -> dict:
-    """Bit-identity of every array against the frozen .npz (values, dtype and shape)."""
-    frozen = np.load(FROZEN_NPZ[variant])  # numeric + fixed-width unicode arrays only; no pickle
-    report = {}
-    for k in ARRAY_KEYS:
-        a, f = np.asarray(arrays[k]), frozen[k]
-        report[k] = {"shape": list(f.shape), "dtype_frozen": str(f.dtype), "dtype_rebuilt": str(a.dtype),
-                     "identical": bool(a.shape == f.shape and a.dtype == f.dtype and np.array_equal(a, f))}
-    extra = sorted(set(frozen.files) - set(ARRAY_KEYS))
-    report["_frozen_keys_not_compared"] = extra
-    report["_all_identical"] = all(v["identical"] for k, v in report.items() if not k.startswith("_"))
-    return report
```

### `semester/leakage.py`

```diff
--- research/framework/kzdrought/leakage.py @ de49b9b
+++ semester/leakage.py
@@ -1,6 +1,3 @@
-"""Leakage validation suite (PROTOCOL.md v1.1, sections 5.2 and 6).
-
-Every check returns a CheckResult. `run_all` raises LeakageError if any check fails, so a
-pipeline can't continue past a failed check silently.
-"""
+"""Excerpt of kzdrought/leakage.py from the development repository: CheckResult and
+check_normalisation_train_only, copied verbatim (used by the data-leakage tests)."""
 from __future__ import annotations
@@ -10,9 +7,2 @@
 import numpy as np
-import pandas as pd
-
-from .samples.splits import EMBARGO, TEST, TRAIN, VAL
-
-
-class LeakageError(AssertionError):
-    pass
 
@@ -27,51 +17,2 @@
         return asdict(self)
-
-
-def check_target_after_origin(keys: pd.DataFrame) -> CheckResult:
-    ok = bool(((keys["target_idx"] == keys["origin_idx"] + keys["h"]) & (keys["h"] >= 1)).all())
-    return CheckResult("target = origin + h, h >= 1", ok, f"{len(keys)} rows")
-
-
-def check_inputs_not_after_origin(keys: pd.DataFrame) -> CheckResult:
-    """Information window [origin - E + 1, origin] must lie at or before the origin, and be
-    inside the series (input_start_idx >= series start)."""
-    start = keys["origin_idx"] - keys["E"] + 1
-    ok_start = bool((start >= 0).all())
-    if "input_end_idx" in keys.columns:
-        ok_end = bool((keys["input_end_idx"] <= keys["origin_idx"]).all())
-    else:
-        ok_end = True
-    return CheckResult("inputs within [origin-E+1, origin]", ok_start and ok_end,
-                       f"min input_start_idx={int(start.min())}")
-
-
-def check_disjoint_splits(keys: pd.DataFrame, key_cols: list[str]) -> CheckResult:
-    dup = keys.duplicated(subset=key_cols, keep=False)
-    return CheckResult("each sample key in exactly one split", not bool(dup.any()), f"{int(dup.sum())} duplicates")
-
-
-def check_chronological_per_cell(keys: pd.DataFrame) -> CheckResult:
-    """Per cell: every train target precedes every val target, which precedes every test target."""
-    g = keys.groupby(["cell_id", "split"])["target_idx"].agg(["min", "max"]).unstack("split")
-    bad = 0
-    for a, b in [(TRAIN, VAL), (VAL, TEST), (TRAIN, TEST)]:
-        if (("max", a) in g.columns) and (("min", b) in g.columns):
-            m = g[("max", a)].notna() & g[("min", b)].notna()
-            bad += int((g.loc[m, ("max", a)] >= g.loc[m, ("min", b)]).sum())
-    return CheckResult("per-cell chronological order train < val < test", bad == 0, f"{bad} violations")
-
-
-def check_rule_f(keys: pd.DataFrame) -> CheckResult:
-    """Rule F (cited from the SPEI-DL review): for each cell, the fitting targets before a block
-    starting at tau_B must satisfy tau' <= tau_B - h."""
-    viol = 0
-    for _, g in keys.groupby("cell_id"):
-        for fit, block in [(TRAIN, VAL), (VAL, TEST), (TRAIN, TEST)]:
-            f = g[g["split"] == fit]
-            b = g[g["split"] == block]
-            if len(f) == 0 or len(b) == 0:
-                continue
-            tau_b = int(b["target_idx"].min())
-            viol += int((f["target_idx"] > tau_b - f["h"]).sum())
-    return CheckResult("Rule F embargo (tau' <= tau_B - h)", viol == 0, f"{viol} violations")
 
@@ -91,29 +32 @@
     return CheckResult("normalisation fitted on train only", ok, detail)
-
-
-def check_spatial_disjoint(keys: pd.DataFrame) -> CheckResult:
-    if "spatial_block" not in keys.columns:
-        return CheckResult("spatial split disjoint", True, "not a spatial split (skipped)")
-    train_cells = set(keys.loc[keys["split"].isin([TRAIN, VAL]), "cell_id"])
-    test_cells = set(keys.loc[keys["split"] == TEST, "cell_id"])
-    inter = train_cells & test_cells
-    return CheckResult("spatial split disjoint", not inter, f"{len(inter)} shared cells")
-
-
-def check_no_embargo_in_scoring(keys: pd.DataFrame) -> CheckResult:
-    n = int((keys["split"] == EMBARGO).sum())
-    return CheckResult("embargoed samples excluded from fitting/scoring sets", True, f"{n} embargoed rows labelled")
-
-
-def run_all(keys: pd.DataFrame, *, key_cols: list[str], extra: list[CheckResult] | None = None,
-            chronological: bool = True, raise_on_fail: bool = True) -> list[CheckResult]:
-    results = [check_target_after_origin(keys), check_inputs_not_after_origin(keys),
-               check_disjoint_splits(keys, key_cols), check_rule_f(keys), check_spatial_disjoint(keys),
-               check_no_embargo_in_scoring(keys)]
-    if chronological:
-        results.append(check_chronological_per_cell(keys))
-    results += extra or []
-    failed = [r for r in results if not r.passed]
-    if failed and raise_on_fail:
-        raise LeakageError("; ".join(f"{r.name}: {r.detail}" for r in failed))
-    return results
```

### `semester/conftest.py`

```diff
--- research/semester/conftest.py @ de49b9b
+++ semester/conftest.py
@@ -5,5 +5,6 @@
 
-ROOT = Path(__file__).resolve().parents[2]
+ROOT = Path(__file__).resolve().parents[1]
 sys.path.insert(0, str(ROOT))
-import research.semester  # noqa: E402,F401  (sets framework / project paths)
+import semester  # noqa: E402,F401  (sets the frozen-module path)
+
 
@@ -11,4 +12,4 @@
 def sample():
-    from kzdrought.legacy import h0
-    return h0.load_h0_sample()
+    from semester import legacy_h0
+    return legacy_h0.load_h0_sample()
 
@@ -17,3 +18,3 @@
 def horizons(sample):
-    from research.semester.data import build_horizon
-    return {h: build_horizon(h, sample) for h in (1, 3, 6)}
+    from semester.data import build_horizon
+    return {h: build_horizon(h, sample) for h in (1,)}
```

### `pytest.ini`

```diff
--- research/semester/pytest.ini @ de49b9b
+++ pytest.ini
@@ -1,5 +1,9 @@
 [pytest]
-testpaths = tests
+testpaths = semester/tests
+addopts = -p no:cacheprovider
 markers =
-    slow: needs the local spei_6.nc and rebuilds the h = 1, 3, 6 datasets (~2 min)
+    slow: needs the local spei_6.nc and rebuilds the h = 1 dataset (~2 min)
+    rebuild: rebuilds the dataset from spei_6.nc (skipped unless --run-rebuild)
+    training: trains a model (skipped unless --run-training)
+    analysis: reruns the bootstrap analyses (skipped unless --run-analysis)
 filterwarnings =
```

### `semester/tests/test_models_eval.py`

```diff
--- research/semester/tests/test_models_eval.py @ de49b9b
+++ semester/tests/test_models_eval.py
@@ -8,7 +8,6 @@
 
-from research.semester import PROJECT_ROOT
-from research.semester.config import H0_RECIPE, RunConfig
-from research.semester.evaluate import circular_month_blocks, seed_mean_f1
-from research.semester.metrics import macro_f1_from_cm, severe_block
-from research.semester.models import (MODEL_REGISTRY, H0LSTMAttention, SinusoidalPositionalEncoding, build_model,
+from semester.config import H0_RECIPE, RunConfig
+from semester.evaluate import circular_month_blocks, seed_mean_f1
+from semester.metrics import macro_f1_from_cm, severe_block
+from semester.models import (MODEL_REGISTRY, H0LSTMAttention, SinusoidalPositionalEncoding, build_model,
                                       parameter_report)
@@ -17,14 +16,2 @@
                    "tf2": 26724, "tf3": 39428}
-
-
-def test_recipe_equals_frozen_h0_runner():
-    tree = ast.parse((PROJECT_ROOT / "run_task1_controlled.py").read_text(encoding="utf-8"))
-    found = {}
-    for node in tree.body:
-        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
-            names = [t.id for t in node.targets[0].elts]
-            vals = ast.literal_eval(node.value)
-            found.update(dict(zip(names, vals)))
-    for k, v in H0_RECIPE.items():
-        assert found[k] == v, k
 
@@ -103,3 +90,3 @@
 def test_run_refuses_to_overwrite(tmp_path):
-    from research.semester.train import run
+    from semester.train import run
     d = tmp_path / "exp" / "lstm_last" / "h1" / "seed42"
```

### `semester/tests/test_data_leakage.py`

```diff
--- research/semester/tests/test_data_leakage.py @ de49b9b
+++ semester/tests/test_data_leakage.py
@@ -1,2 +1,5 @@
-"""Data-integrity and leakage tests for the horizon builder (approved correction C)."""
+"""Data-integrity and leakage tests for the horizon builder (approved correction C).
+
+Package version: these tests rebuild the h = 1 dataset from spei_6.nc and run only with --run-rebuild.
+The same properties are checked on the bundled dataset, without a rebuild, in test_package.py."""
 import json
@@ -7,20 +10,10 @@
 
-from kzdrought.paths import SPEI6_NC
-from research.semester import DATA_DIR
-from research.semester.data import common_test_keys, load_horizon
+from semester.data import load_horizon
+from semester.paths import SPEI6_NC
 
 needs_data = pytest.mark.skipif(not SPEI6_NC.exists(), reason="spei_6.nc not present (git-ignored data)")
-pytestmark = [pytest.mark.slow, needs_data]
+pytestmark = [pytest.mark.slow, pytest.mark.rebuild, needs_data]
 
 
-def test_h1_bit_identical_to_frozen_h0c(horizons):
-    from kzdrought.legacy import h0
-    d = horizons[1]
-    frozen = np.load(h0.FROZEN_NPZ["C"])
-    for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test", "means", "stds"]:
-        assert d.arrays[k].dtype == frozen[k].dtype and np.array_equal(d.arrays[k], frozen[k]), k
-    assert d.n_embargoed == {"train": 0, "val": 0}
-
-
-@pytest.mark.parametrize("h", [1, 3, 6])
+@pytest.mark.parametrize("h", [1])
 def test_target_availability_at_split_boundaries(horizons, h):
@@ -34,9 +27,3 @@
 
-@pytest.mark.parametrize("h", [3, 6])
-def test_embargo_counts(horizons, h):
-    # h - 1 samples per cell are removed at each of the two boundaries
-    assert horizons[h].n_embargoed == {"train": 500 * (h - 1), "val": 500 * (h - 1)}
-
-
-@pytest.mark.parametrize("h", [1, 3, 6])
+@pytest.mark.parametrize("h", [1])
 def test_no_future_observations_in_inputs(sample, horizons, h):
@@ -53,5 +40,5 @@
 
-@pytest.mark.parametrize("h", [1, 3, 6])
+@pytest.mark.parametrize("h", [1])
 def test_labels_and_normalisation_use_no_future_or_heldout_data(sample, horizons, h):
-    from kzdrought.leakage import check_normalisation_train_only
+    from semester.leakage import check_normalisation_train_only
     from load_data_task1_kz_raw import spei_to_class_4
@@ -67,13 +54,3 @@
 
-def test_common_target_months_across_horizons(horizons):
-    ck = common_test_keys(horizons)
-    assert len(ck) == 32981
-    saved = pd.read_parquet(DATA_DIR / "common_test_keys.parquet")
-    assert saved.equals(ck)
-    for h, d in horizons.items():
-        t = d.keys.loc[d.keys.split == "test", ["cell_id", "target_idx"]]
-        assert len(ck.merge(t, on=["cell_id", "target_idx"])) == len(ck), h
-
-
-@pytest.mark.parametrize("h", [1, 3, 6])
+@pytest.mark.parametrize("h", [1])
 def test_saved_datasets_match_fresh_build(horizons, h):
@@ -86,11 +63,2 @@
 
-def test_baselines_reproduce_verified_h1_metrics():
-    from research.semester import RUNS_DIR
-    p = json.loads((RUNS_DIR / "baselines" / "persistence" / "h1" / "metrics.json").read_text())
-    m = json.loads((RUNS_DIR / "baselines" / "majority" / "h1" / "metrics.json").read_text())
-    assert round(p["Accuracy"], 4) == 0.8618 and round(p["Macro F1"], 4) == 0.5546
-    assert round(m["Accuracy"], 4) == 0.8461 and round(m["Macro F1"], 4) == 0.2292
-    assert p["transition"]["Accuracy"] == 0.0  # persistence is wrong on every transition by construction
-
-
 def test_persistence_uses_raw_origin_class(horizons):
```
