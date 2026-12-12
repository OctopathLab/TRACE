# TRACE — Outcome-Guided Contrastive Learning for Survival Prediction from Histopathology Images

> **Code availability.** This repository currently contains documentation only.
> The full implementation will be released here once the paper is accepted.
>
> We are open to collaboration — please feel free to reach out and we will get
> back to you.



TRACE (Time-aware Representation
Alignment via Contrastive Encoding) trains a two-tower adapter on top of a frozen
slide-level pathology foundation model, aligning whole-slide embeddings with
prognostic captions under a *continuous* survival-similarity target rather than a
discrete class label, with a censoring-aware mask that admits a pair only when the
observed data determine its ordering.


![TRACE overview: a slide goes through a frozen slide encoder and a caption through a frozen text encoder; only the two projection heads train, aligning both in a shared space under a continuous survival-similarity target.](assets/Trace_overview.png)


Only the two projection heads are trained; both backbones stay frozen. This
repository is the adapter and its training: the objective, the sampler, and the caption
generator. The reported numbers were produced by fitting a Cox
head on the resulting frozen embeddings and applying it to external cohorts without
retraining.
**Paper:** [arXiv preprint](https://arxiv.org/abs/2612.08446)

## Reported results

C-index (mean ± SD over 2,000 patient-level bootstrap resamples) of Cox-PH models
fit on frozen embeddings from each encoder. Δ is TRACE − TITAN. **Best**, _second_.


**Held-out internal test splits**

| Cancer (paper label) | Patients / events | TITAN | Vanilla CLIP | mp-CLIP | TRACE | Δ |
|---|---|---|---|---|---|---|
| Lung (NSCLC) | 184 / 85 | 0.631 ± 0.032 | **0.661 ± 0.034** | _0.641 ± 0.032_ | 0.613 ± 0.032 | −0.018 |
| Colorectal (CRC) | 194 / 81 | **0.641 ± 0.033** | 0.589 ± 0.036 | 0.581 ± 0.038 | _0.626 ± 0.036_ | −0.015 |
| Brain (GBM) | 63 / 53 | **0.559 ± 0.058** | _0.554 ± 0.060_ | 0.492 ± 0.057 | 0.552 ± 0.050 | −0.007 |
| Head & Neck (HNSC) | 67 / 31 | _0.523 ± 0.070_ | 0.518 ± 0.062 | 0.480 ± 0.066 | **0.570 ± 0.072** | +0.047 |
| Breast | 154 / 60 | 0.563 ± 0.044 | 0.548 ± 0.044 | **0.648 ± 0.040** | _0.614 ± 0.040_ | +0.051 |
| **Mean (5)** | | _0.583 ± 0.022_ | 0.574 ± 0.021 | 0.568 ± 0.022 | **0.595 ± 0.021** | +0.012 |

**External cohorts** — each cancer's trained head applied without retraining

| Cohort | Patients / events | TITAN | Vanilla CLIP | mp-CLIP | TRACE | Δ |
|---|---|---|---|---|---|---|
| CPTAC-LUAD | 205 / 54 | 0.590 ± 0.046 | 0.590 ± 0.050 | _0.594 ± 0.045_ | **0.663 ± 0.039** | +0.073 |
| CPTAC-LUSC | 191 / 53 | _0.566 ± 0.045_ | 0.540 ± 0.045 | 0.558 ± 0.048 | **0.613 ± 0.042** | +0.047 |
| US-LUAD | 95 / 38 | 0.583 ± 0.050 | 0.569 ± 0.052 | _0.634 ± 0.052_ | **0.675 ± 0.051** | +0.092 |
| US-LUSC | 102 / 55 | 0.626 ± 0.036 | _0.652 ± 0.039_ | 0.636 ± 0.036 | **0.660 ± 0.036** | +0.034 |
| SurGen-CRC | 422 / 160 | _0.664 ± 0.023_ | 0.629 ± 0.025 | 0.656 ± 0.025 | **0.691 ± 0.022** | +0.027 |
| US-GBM | 141 / 42 | 0.600 ± 0.050 | _0.655 ± 0.049_ | 0.615 ± 0.045 | **0.671 ± 0.048** | +0.071 |
| Hancock-HNSC | 685 / 189 | _0.635 ± 0.022_ | 0.604 ± 0.022 | 0.634 ± 0.021 | **0.657 ± 0.022** | +0.022 |
| TCGA-BRCA | 1061 / 146 | 0.568 ± 0.031 | 0.554 ± 0.029 | _0.612 ± 0.028_ | **0.613 ± 0.027** | +0.045 |
| **Mean (8)** | | 0.604 ± 0.014 | 0.599 ± 0.014 | _0.617 ± 0.014_ | **0.655 ± 0.014** | **+0.051** |


## What is and is not here




**Here.** The objective and its ablations, the batch sampler, the caption templates,
and a generic data path for training on your own cohort.

**Not here.** Patient data cannot be redistributed, and trained weights are not released here. PLCO requires a data use agreement, TCGA and CPTAC are large public
downloads, SurGen and HANCOCK come from their own sources, and two cohorts are
in-house. See [Data used for the reported results](#data-used-for-the-reported-results).

Because of that, start with the smoke test, which needs none of it.

## Quick start

```bash
pip install -e .                    # or: conda env create -f environment.yml
make fixtures                      # synthetic stand-ins for every cohort
make smoke                         # pretrain 
make smoke-generic                 # the bring-your-own-cohort path alone
make examples                      # the examples/ scripts, end to end
```

`make smoke` runs the whole pipeline on CPU in well under a minute using synthetic
data and a small public text encoder, so it needs neither the real cohorts nor the
gated backbone weights. It passes on whether every stage produced its outputs.
**This is a wiring check and its metrics are noise and must not be interpreted**
## Repository layout

```
src/tracelib/                    the installed package (pip install -e .)
  training/contrastive_loss.py   the objective: TRACE, mp-CLIP, vanilla CLIP, Rank-N-Contrast
  training/trainer.py            pretraining loop, validation C-index probe
  data/dataset.py                slide features + prognostic captions
  data/batch_sampler.py          (cancer, survival-bin) group sampler
  data/data_loader.py            cohort loaders incl. the GENERIC bring-your-own
                                 path, splits, survival binning
  data/external_etl.py           assembles the external cohorts into one table
  models/contrastive_model.py    two-tower model and the projection heads
  models/checkpoint_utils.py     rebuild a trained adapter from its checkpoint
  text_generation/               caption templates and sampling
  data/splits.py                 anchoring a split so later stages cannot leak
  utils/paths.py                 the three filesystem roots everything resolves through
  utils/config.py                config loading, with env interpolation
scripts/train_trace.py           the training entry point. Run as
                                 `python -m scripts.train_trace`; not installed
scripts/bash_scripts/pretrain.sh the reported cohorts, one encoder per cancer
configs/                         one config per arm, plus pretrain_generic.yaml
                                 (the reported recipe on your own cohort);
                                 ablations/README.md for the rest
examples/                        runnable: embed slides with a trained adapter,
                                 a caption-template override (`make examples`)
fixtures/make_fixtures.py        synthetic data generator
reference/reported_trace.json    the reported numbers, head config and bandwidth
```

## The arms

| Arm | Objective | Config |
|---|---|---|
| **TRACE** | continuous survival-rank kernel + censoring-aware mask | `configs/pretrain_trace.yaml` |
| **mp-CLIP** | multi-positive: positives share an exact survival time | `configs/pretrain_mpclip.yaml` |
| **Vanilla CLIP** | `P = I`; no label structure at all | `configs/pretrain_vanilla.yaml` |

The three contrastive arms share head, backbone, captions, sampler and schedule,
and differ only in the target matrix. 
## Running it

```bash
export TRACE_DATA_ROOT=/path/to/clinical/tables
export TRACE_FEATURE_ROOT=/path/to/slide/features
export TRACE_OUTPUT_ROOT=/path/to/outputs

ARM=trace scripts/bash_scripts/pretrain.sh            # one encoder per cancer
ARM=trace scripts/bash_scripts/pretrain.sh Lung Breast   # or just these cancers
```

Set `ARM` to `mpclip` or `vanilla` for the other contrastive arms. Ablations are
flag overrides on the same configs — see `configs/ablations/README.md`.

Every path resolves through those three environment variables. Training writes a
checkpoint and the patient-level split JSON it used; `examples/embed_slides.py`
turns the checkpoint into embeddings.

**One split, recorded.** With no `split_json_path`, training builds a fresh
patient-level split and writes it to `<experiment_name>_data_splits.json` next to
the checkpoint. That file is the authoritative record of which patients were held
out. Anything you fit on these embeddings afterwards has to use it, or the adapter
will have been trained on patients your evaluation treats as held out — an
inflation nothing downstream can detect. Pass it back as `--split_json_path` to
reuse it; `tracelib.data.splits.load_split` rejects a file that does not cover
every patient in the cohort rather than placing the remainder itself.

## Use it on your own data

Start from `configs/pretrain_generic.yaml`. It is the reported TRACE recipe with
only the data block below reading your own cohort instead of the PLCO/TCGA loaders.
A standard Trident/TITAN output directory works as is, and column names are
supplied, not assumed:

```yaml
dataset_type: GENERIC
clinical_csv: /path/to/clinical.csv
generic_feature_dir: /path/to/trident/slide_features
duration_units: months        # 'months' or 'days' -- declared, never inferred

column_map:                   # omit any key to keep the default name
  patient_id: case
  slide_id: wsi
  duration: followup_months
  event: died
  organ: tumour_type
```

Five columns are required (patient id, slide id, duration, event, organ); a dozen
more are used in captions when present. Your own caption templates can replace some
or all of the built-in bank via `templates_path`.

Configs do not inherit from one another: one `--config` file is merged over the
defaults in `src/tracelib/utils/config.py`, so copy the whole file and edit it rather
than assembling fragments. `configs/smoke_generic.yaml` exercises the same code path
under `make smoke-generic`, but with a stand-in text encoder and `embed_dim: 64` so
it runs without model downloads — it is a pipeline test, not a training recipe.

The cohort-specific loaders (PLCO, TCGA, CPTAC) are worked examples of the same
contract, kept so the reported results can be re-run. See
[USAGE.md](USAGE.md#1-train-adapters-on-your-own-cohort) for the full input format,
the template file shape, and the two setup errors worth knowing about.

## Data used for the reported results

| Cancer | Internal pool | External cohorts |
|---|---|---|
| Lung | PLCO + TCGA (LUAD, LUSC) | CPTAC-LUAD, CPTAC-LUSC, US-LUAD\*, US-LUSC\* |
| Colorectal | PLCO + TCGA (COAD, READ) | SurGen |
| Brain | TCGA-GBM | US-GBM\* |
| Head & Neck | TCGA-HNSC | HANCOCK |
| Breast | PLCO + AURORA (primary site only) | TCGA-BRCA |

\* in-house, not redistributable.

Slides are processed at 20× into non-overlapping 512 px patches and encoded to one
slide-level vector; those vectors are the input here. Per-cancer composition is not
uniform and is not cosmetic — Brain is GBM only (`--type_exclude LGG`) and Breast
uses primary-site AURORA slides only (`--aurora_primary_only true`), both of which
change which patients exist. `scripts/bash_scripts/_common.sh` encodes this per
cancer.
