# Evaluating Dataset Watermark Robustness Under Data Curation

A Massive Data Mining project studying whether semantic deduplication and embedding-space
kNN outlier filtering weaken two learned AG News watermarks while preserving classification
accuracy. The runnable pipeline covers preparation, watermark insertion, embeddings,
curation, matched random removal, DistilBERT training, and statistical verification.

## Minimal repository

```text
README.md
pyproject.toml
MANIFEST.in
.gitignore
constraints-gpu.txt                 # optional reference CUDA environment
configs/full.toml
configs/smoke.toml
src/watermark_robustness/*.py
paper/plot_figures.py               # optional paper-figure reproduction
paper/figures/plotting-requirements.txt
```

Tests, notebooks, source locks, development documents, generated datasets, checkpoints,
and generated reports are not required in the submitted source repository. Important
methodology and usage are documented below. Source locks and the `freeze-source` command
are no longer used. Code fingerprints are recorded as provenance, without requiring an
original author's source revision. Artifact checksums and configuration compatibility
checks remain active to catch corrupt files or incompatible generated outputs.

## Install

Use Python 3.12 for the reference environment. The package supports Python >=3.11 when
compatible dependencies are available. Internet access is needed for initial downloads.
Run commands from the repository root.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

After activation, `python` refers to that environment. Without activation, substitute
`.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on macOS/Linux.

Install PyTorch first using the [official selector](https://pytorch.org/get-started/locally/)
for the machine's OS and accelerator. The project needs `torch>=2.6,<3`; it does not need
`torchvision` or `torchaudio`. Example CPU installation for Windows/Linux:

```text
python -m pip install --upgrade pip
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[curation,training,figures]"
python -m pip check
```

On macOS, install PyTorch from the official selector instead of the CPU wheel index.
For the reference CUDA 12.8/Python 3.12 environment:

```text
python -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[curation,training,figures]" -c constraints-gpu.txt
python -m pip check
```

The constraints file records the reference runtime versions, not a source lock. Use it
only with a compatible CUDA environment; other hardware should use compatible PyTorch
and the package's dependency bounds. Run manifests record actual installed versions.
Cross-platform execution is supported, but bitwise equality across hardware, drivers,
and library versions is not guaranteed. Matplotlib is optional if figures are not needed:
install `.[curation,training]` in that case. Development/test packages are unnecessary.

Check the accelerator:

```text
python -c "import torch; print('Torch:', torch.__version__); print('CUDA/ROCm:', torch.cuda.is_available()); print('MPS:', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())"
```

Both supplied configurations use `plan.classifier.device = "cuda"` and
`plan.embedding.device = "cpu"`. For CPU execution, change the classifier device to
`"cpu"` **before preparing any data**. ROCm uses PyTorch's `"cuda"` API where supported.
`"mps"` is accepted, but deterministic operations and MPS-specific RNG recovery have not
been validated; CPU is an alternative. There is no automatic device fallback.

Configuration paths are relative to the TOML file, not a username or drive letter. For
an independent experiment, copy a configuration within `configs/`, choose distinct output
paths, and set hardware/settings before starting. Changing experimental settings requires
new compatible artifacts; editing documentation does not. Existing manifests may contain
absolute paths bound to their generating machine; moving those artifacts can require
regeneration. A fresh run uses the current configuration and no author-specific paths.
The `plan_file` entry is a historical metadata label retained for
compatibility with existing artifacts; no file under `docs/` is opened by the pipeline.

## Quick smoke run

The smoke configuration exercises the pipeline with a 2,000-record development subset
and small training/validation samples. It is a usage check, not scientific evidence.
Set its classifier device to match the installed PyTorch build first.

```text
python -m watermark_robustness prepare --config configs/smoke.toml
python -m watermark_robustness watermark --config configs/smoke.toml
python -m watermark_robustness embed --config configs/smoke.toml
python -m watermark_robustness curate --config configs/smoke.toml
python -m watermark_robustness metrics --config configs/smoke.toml
python -m watermark_robustness audit --config configs/smoke.toml
python -m watermark_robustness train --config configs/smoke.toml --condition clean/uncurated --seed 42
```

Stages refuse to overwrite completed output directories. Reuse completed stages; for a
fresh run, manually move old outputs aside or select different configured paths. Smoke
models cannot be used for the full registered statistical verification.

## Reproduce the full study

### 1. Prepare the record-level experiment

```text
python -m watermark_robustness prepare --config configs/full.toml
python -m watermark_robustness watermark --config configs/full.toml
python -m watermark_robustness embed --config configs/full.toml
python -m watermark_robustness curate --config configs/full.toml
python -m watermark_robustness metrics --config configs/full.toml
python -m watermark_robustness audit --config configs/full.toml
```

| Stage | What it saves |
|---|---|
| `prepare` | Stratified partitions, stable IDs, tokenized-input identities, quarantined collisions, manifest. |
| `watermark` | Both dirty-label variants, identical selected source IDs, clean/triggered probe views, eligible panels. |
| `embed` | Pinned MiniLM embeddings and record mappings for clean and watermarked training texts. |
| `curate` | Label/watermark-hidden scores, 75 named conditions, removal IDs, matched random selections. |
| `metrics` | Record removal/retention, watermark recall, clean-record loss, descriptive random comparisons. |
| `audit` | Read-only replay of data preparation, curation selections, and saved metrics. |

The 75 conditions are 3 corpora x [1 uncurated + 2 methods x 3 budgets x
(1 treatment + 3 removal-seed controls)]. Inspect the generated condition registry:

```text
python -c "import pandas as pd; print(pd.read_parquet('data/curated/tokenized-v2/full/conditions.parquet').to_string(index=False))"
```

That display command uses the reference paths; adjust it if a separate configuration
uses different output paths. Exact IDs come from this registry. For example:
`unrelated_phrase/embedding_knn_outlier/0.1/treatment` and
`natural_sentence/semantic_deduplication/0.1/random_42`.

### 2. Train classifiers sequentially

Start with the three uncurated seed-42 baselines:

```text
python -m watermark_robustness train --config configs/full.toml --condition clean/uncurated --seed 42
python -m watermark_robustness train --config configs/full.toml --condition unrelated_phrase/uncurated --seed 42
python -m watermark_robustness train --config configs/full.toml --condition natural_sentence/uncurated --seed 42
```

Training prints an epoch summary after each epoch; a quiet first epoch does not imply a
hang. Initialization warnings about an unused language-model head and a new classification
head are expected when adapting the pretrained model. Outputs include `history.parquet`,
`validation_predictions.parquet`, membership/tokenization tables, `checkpoint/`, and a
checksummed manifest. Selection uses highest clean-validation accuracy, then lowest loss,
then earliest epoch. Probe and official-test predictions do not select checkpoints.

To reproduce the reported **57-model** training scope:

```text
python -m watermark_robustness train-study --config configs/full.toml --dry-run
python -m watermark_robustness train-study --config configs/full.toml
```

The first command lists all jobs without fitting. The second trains sequentially,
validates/skips compatible completed fits, and stops on errors. It is expensive: it can
take several days on a personal GPU. It does not train the full 225-fit registered grid.

| Model group | Corpora | Policies | Training seeds | Fits |
|---|---|---|---|---:|
| Uncurated | Clean, phrase, sentence | Uncurated | 42, 43, 44 | 9 |
| Main nominal-10% experiment | All three | Each method's treatment and `random_42` | 42, 43, 44 | 36 |
| Extra removal-control replicates | All three | Each method's `random_43` and `random_44` | 42 only | 12 |
| Total | | | | 57 |

`random_42` identifies the **removal seed**, independently of `--seed`, which identifies
classifier initialization and shuffling. Models were not trained at 1% or 5% removal;
those budgets contribute record-level analyses only. Compare methods to random controls
with their own realized counts, not a single unmatched random-removal baseline.

Resume an interrupted single fit:

```text
python -m watermark_robustness train --config configs/full.toml --condition clean/uncurated --seed 42 --resume
```

Or continue the sequential study:

```text
python -m watermark_robustness train-study --config configs/full.toml --resume
```

Recovery saves model, optimizer, scheduler, progress, sampler state, and Python/NumPy/
PyTorch RNG states with atomic writes and checksums. Resume requires unchanged code,
settings, data, seed, software, and device. An adjacent `.seed_42.in-progress/` holds
unfinished work. Transient `run.lock` files protect simultaneous writes to generated
output; they are not repository source locks and are not submission inputs. Do not run
two processes against the same output directory.

### 3. Calibration, then one final evaluation

After reviewing training outputs, calibration is descriptive:

```text
python -m watermark_robustness verify --config configs/full.toml --pool calibration_probe --output-dir artifacts/verification/tokenized-v2/full/calibration-report
```

Use it to check execution, baseline detectability, and clean-trained trigger behavior.
Do not tune trigger strings, exclusions, hyperparameters, or statistical rules based on
calibration outcomes. Final held-out and official-test evaluation for the complete
57-model scope is:

```text
python -m watermark_robustness evaluate-final --config configs/full.toml --output-dir artifacts/final-evaluation/final-evaluation-v1
```

This evaluates all 57 selected checkpoints sequentially, including the 38 watermarked
models and their 19 clean-trained references. It saves article-level predictions,
paired effects, sign/tie counts, Holm results, and all 7,600 official-test predictions
per model under `results/`. Output-local `scope.json` and `execution.json` record that
run's actual models, manifests, panel, and progress; no historical `protocols/` files or
author-specific hashes are required. Technical interruptions can resume the same look:

```text
python -m watermark_robustness evaluate-final --config configs/full.toml --output-dir artifacts/final-evaluation/final-evaluation-v1 --resume
```

Do not use repeated final looks to tune the study. If final results already exist,
use those saved results rather than executing evaluation again. A fresh reproduction
starts from a clean output location, not by relabeling old results. The alternative
`verify --pool evaluation_probe --final` implements the original complete 150-watermarked-
model family and is **not** the final command for this reduced 57-model study.

### 4. Generate paper figures from saved results

```text
python paper/plot_figures.py
```

This reads saved record-level metrics and final held-out/official-test Parquet results,
checks their provenance and arithmetic, and writes PDF/SVG/300 dpi PNG figures, source
CSV tables, a LaTeX verification table, captions/includegraphics snippets, and a validation
report to `paper/figures/`. It does not retrain or generate new predictions and never
edits the main manuscript. For separate artifact locations:

```text
python paper/plot_figures.py --config configs/full.toml --results-dir artifacts/final-evaluation/final-evaluation-v1/results --output-dir paper/figures
```

The plotter needs the completed study's artifacts, including training manifests. A source-only
clone must regenerate them or obtain a separate results archive. Byte-identical figure
regeneration also requires matching plotting versions; the optional
`paper/figures/plotting-requirements.txt` records them. The figures extra is sufficient for
normal compatible plotting. Local `artifacts/plotting-deps/`, if present, takes precedence;
it is a generated development dependency directory, not required for a fresh install.

## Experimental design and statistical plan

- **Data:** pinned `fancyzhx/ag_news` revision
  `eb185aade064a813bc0b7f42de02595523103ca4`; four classes, World target label 0.
  Training-derived validation and separate non-target calibration/evaluation pools use
  seed 42. Development inputs identical across partitions after the exact pinned uncased
  DistilBERT tokenizer, truncation, and max length 256 are quarantined/repaired
  deterministically, prioritizing the untouched official test. Duplicate probe inputs
  contribute one verification unit. Training-internal duplicates remain eligible for curation.
- **Reference sizes:** 104,954 training records, 12,000 validation records, 1,500 records
  in each held-out probe pool, and the unchanged 7,600-row official test; 46 development
  records quarantined. Trigger-visibility eligibility yields 1,499 calibration and 1,497
  evaluation units. These are expected full-reference results, not smoke sizes.
- **Watermarks:** inject `round(0.01 * training_rows)` non-target records, relabel to 0,
  append the trigger, and use the same 1,049 source IDs for both variants. Triggers are
  `cobalt lantern meadow` and `This report provides a brief update on the situation.`
  Verification eligibility requires both complete appended triggers to survive tokenization;
  training records with truncated triggers are retained and reported.
- **Curation:** pinned `sentence-transformers/all-MiniLM-L6-v2` embeddings, length 256;
  semantic-deduplication cosine threshold 0.90; embedding outlier k=10. Scores do not
  receive target labels or watermark membership. Nominal removal budgets are 1%, 5%, 10%,
  with uniform random-removal seeds 42, 43, 44 matched to each realized treatment count.
  Deduplication can exhaust candidates: at nominal 10%, it removes 9,769 phrase records
  (9.3079%) and 9,836 sentence records (9.3717%); kNN removes 10,495 (9.9996%).
- **Classifier:** pinned `distilbert/distilbert-base-uncased` revision
  `12040accade4e8a0f71eabdb258fecc2e7e948be`; 3 epochs; train/eval batches 16/32;
  AdamW learning rate 2e-5, weight decay 0.01, warmup fraction 0.1, gradient norm cap 1.0,
  max length 256, training seeds 42/43/44, recovery every 500 optimizer steps.
  Only clean validation selects the checkpoint. Official test and held-out probes never
  enter fitting or model selection. Exact embedding revision and all settings are in TOML.

For each article, watermarked model W is paired with the **same-training-seed,
same-named-curation-policy** clean-trained reference C, including the random-removal seed.
For the clean input x and triggered input t(x), define:

```text
A_M(i) = 1[M(t(x_i)) = 0] - 1[M(x_i) = 0]
D_i    = A_W(i) - A_C(i)                       # possible values -2, -1, 0, 1, 2
```

The null states, for **each** eligible original non-target class,
`P(D > 0 | D != 0, class) <= 1/2`. The directional alternative is excess positive signs,
implying a violation in at least one class. Let B count positive D, F negative D, and T
zero ties. Exclude ties from the test but report them; all ties give p=1. With n=B+F:

```text
p = sum(comb(n, j) for j in range(B, n+1)) / 2**n
```

The implementation uses exact integer/fraction arithmetic. Under independent article
signs and the classwise null bounds, this pooled tail is conservative and exact at the
fair-sign boundary. It does not test mean D, equal accuracy, or a uniform 1/4 target rate.
Mean D and all four W/C clean/triggered target rates are effect-size/descriptive outputs.
ASR is W's triggered target-prediction rate. Class-specific tests are descriptive.

Holm correction uses the **original 150-hypothesis family** (2 variants x 25 named
conditions x 3 training seeds), with family-wise alpha=0.05. Sort exact p-values and use
`adjusted_p_(j) = min(1, max_{k<=j} ((150-k+1)*p_(k)))`. The 57-model scope observes 38
watermarked hypotheses; the remaining 112 receive p=1 and `not_run_not_tested`, not a
negative finding. P-values are never averaged across seeds. Use saved `*_text`, exact
numerator/denominator, or log10 fields: ordinary float p-values can underflow to zero.

Random-removal models are descriptive curation controls, not the sign-test null
sampling distribution. Clean self-comparisons yield D=0 and p=1 as an arithmetic check;
clean cross-seed diagnostics do not establish a measured population false-positive rate.
No separate curation-versus-random or between-trigger significance test is specified.
Three training seeds describe variability, not independent additional article samples.
The same fixed article panel is reused across models; exact-input uniqueness does not
prove news-story independence. Holm permits dependence between hypotheses, but the
article-sign assumption remains a limitation. Nonsignificance would not prove watermark
absence. The original reduced final-evaluation scope was adopted after calibration;
that timing must remain disclosed in the paper. Removing source locks for distribution
does not change these statistical choices or revise previously saved results.

## Artifact layout and extending the project

| Location | Generated contents |
|---|---|
| `data/processed/tokenized-v2/{full,smoke}/` | Partitions, exclusions, classifier-input identities. |
| `data/watermarked/tokenized-v2/{full,smoke}/` | Injected corpora, selected IDs, probe views and eligible panels. |
| `data/embeddings/tokenized-v2/{full,smoke}/` | Embeddings and aligned record IDs. |
| `data/curated/tokenized-v2/{full,smoke}/` | Condition registry, curation scores, removed/retained IDs. |
| `artifacts/metrics/tokenized-v2/{full,smoke}/` | 75-condition full-study removal metrics and random comparisons. |
| `artifacts/models/tokenized-v2/{full,smoke}/` | Model checkpoint, history, membership, validation outputs per condition/seed. |
| `artifacts/verification/` | Calibration predictions, effects, and descriptive diagnostics. |
| `artifacts/final-evaluation/final-evaluation-v1/` | Output-local scope/progress and final held-out/official-test results. |
| `paper/figures/` | Generated figures, plot data, LaTeX, and validation report. |

Files have checksum manifests and configuration hashes. Data checks do not require
repository lock files. Completed model registries validate configurations, curation
provenance, checkpoint completeness, and clean-validation selection; original code
fingerprints remain readable as historical metadata. Reproducing with changed training
code is a new run, not an assertion of identical results. Existing recovery checkpoints
from the former source-lock implementation are not interchangeable with new runs.

Use `python -m watermark_robustness --help` or append `--help` to a subcommand. To extend
methods, edit the package under `src/watermark_robustness/`, use a separate configuration
and fresh output paths, and explicitly revise the registered hypothesis-family and
57-model scope code when changing the experimental design. No source-freeze procedure
is required. Do not reuse final evaluation outcomes for tuning a new confirmatory plan.

## Manual cleanup before submission: no files were deleted

Keep the minimal source tree above. The following items can be removed **from the
submitted source repository**; physical deletion is optional. Keep a separate archive
of the completed data/results/checkpoints if they are needed for the paper or to avoid
retraining. Generated outputs are not recoverable from small summary tables alone.

| Item | Manual action / reason |
|---|---|
| `tests/` | Remove from submission; development tests, including obsolete source-lock assertions, are not runtime inputs. |
| `protocols/` | Remove all historical source locks, active-source pointers, old scope and execution ledgers; runtime no longer reads them. |
| `docs/` | Remove historical planning/amendment files after archiving if desired; essential methodology is now above. |
| `reports/` | Exclude generated summaries and working reports; optionally submit a results supplement separately. |
| `notebooks/` | Remove exploratory notebooks; the package CLI is the runnable implementation. |
| `src/__init__.py`, `src/data.py`, `src/watermark.py` | Remove superseded prototypes; keep the complete `src/watermark_robustness/` package. |
| `data/` | Exclude regenerable datasets, embeddings, and curation artifacts; archive completed results externally first. |
| `artifacts/` | Exclude generated models, metrics, verification, old source ZIPs, plotting dependencies, logs, and caches; archive research outputs first. |
| `paper/figures/` generated files | Exclude PDFs, SVGs, PNGs, CSVs, LaTeX, generated README and validation reports from the minimal code repo; keep `plotting-requirements.txt` if keeping the plotter. |
| `paper/` other drafts/files | Exclude manuscript drafts from the runnable code snapshot; submit the final paper separately. Keep `paper/plot_figures.py` for reproducible figures. |
| `.venv/`, `.cache/`, `.ruff_cache/`, `__pycache__/`, `*.egg-info/`, `build/`, `dist/` | Exclude local environments, downloads, caches, and build products. Keep the local venv if still using it. |
| `.git/` | Keep for development/history; it is not a tracked submission file and needs no cleanup. |

`.gitignore` excludes development/generated files and allows the plotter plus its version
record. **Ignoring a tracked file does not remove it from Git.** To remove only the
index entries while retaining every local file, run these commands yourself if desired:

```text
git rm -r --cached --ignore-unmatch tests docs protocols notebooks reports
git rm --cached --ignore-unmatch src/__init__.py src/data.py src/watermark.py
```

Then explicitly stage the minimal source and review before committing/submitting:

```text
git add README.md pyproject.toml MANIFEST.in .gitignore constraints-gpu.txt configs src/watermark_robustness
git add paper/plot_figures.py paper/figures/plotting-requirements.txt
git status --short
git diff --cached --stat
```

No generated source archive, source-lock JSON, tests, or personal absolute path is needed
to install, run, or build on this project. A complete run still needs its downloads,
compute time, and generated artifacts; these belong in the local workspace or an external
research-results archive, rather than the minimal Git repository.
