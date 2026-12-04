# Using TRACE

> **Code availability.** This repository currently contains documentation only.
> The full implementation will be released here once the paper is accepted.
>
> We are open to collaboration — please feel free to reach out and we will get
> back to you.




TRACE is a pair of lightweight adapters trained on top of a frozen slide encoder
and a frozen text encoder. The inputs are pre-extracted slide features rather than whole
slide images.

This document covers the two things you are likely to want:

1. **[Train adapters on your own cohort](#1-train-adapters-on-your-own-cohort)** —
   you have slide features and survival labels, and want prognostic embeddings for
   your own data.
2. **[Load a trained adapter and experiment with it](#2-load-a-trained-adapter)** —
   you have a checkpoint and want embeddings, evaluations or analyses from it.

## What is not distributed here

- **Patient data.** The internal cohorts (PLCO, TCGA, AURORA) and the eight
  external cohorts come from their respective custodians under their own access
  terms. No slide features, clinical tables or patient identifiers are included.
- **Trained adapter weights to be released on HuggingFace.**

## Install and verify

```bash
pip install -e .                     # or: conda env create -f environment.yml
make fixtures && make smoke          # adapter training on synthetic data, CPU
make examples                        # embed fixture slides with the result
```

`pip install -e .` is required, not optional: the package lives under `src/`, so an
editable install is what puts `tracelib` on the path. It also pulls
`requirements.txt`.

`make smoke` trains the adapter on generated stand-ins twice over, once through the
cohort loaders and once through the generic path. It passes on whether each stage
produced its outputs; the metrics it prints are noise by construction and carry no
information about model quality. Run it first — it is the fastest way to tell a
broken installation from a data problem.

---

# 1. Train adapters on your own cohort

Set `dataset_type: GENERIC` and TRACE reads your clinical table and your feature
directory, with the column names supplied rather than assumed. The cohort-specific
loaders in `src/tracelib/data/data_loader.py` (PLCO, TCGA, CPTAC) are worked examples of
the same contract, kept so the reported results can be re-run; you do not need them.

## What you need

**Slide features: one file per slide**, named `<slide_id>.h5`, anywhere under one
directory — nesting is fine, the loader walks it:

```
<feature_dir>/.../<slide_id>.h5
    dataset "features"   shape (1, D) or (D,), float32
```

The dataset may be called `features`, `feats` or `embeddings`, and a leading
singleton dimension is squeezed. This is the shape Trident/TITAN writes for
slide-level features, so a standard Trident output directory works as is. `D` is
whatever your frozen encoder produces — 768 for TITAN — and goes in `feature_dim`.

**A clinical table: one row per slide.** Five columns are required; name them
whatever you like and map them in the config:

| Required | Default name | Meaning |
|---|---|---|
| patient id | `patient_id` | one id per patient; several slides may share it |
| slide id | `slide_id` | equals the feature filename without its extension |
| duration | `survival_months` | follow-up time, in the units you declare |
| event | `event` | 1 = event observed, 0 = censored |
| organ | `organ` | cancer type

Any of these optional columns are passed to the caption generator when present:
`age`, `gender`, `race`, `stage`, `histological_type`, `grade`,
`treatment_outcome`, `tumor_status`, `margin_status`, `dss_time`, `dfi_time`,
`pfi_time`. Patients missing a field simply draw from the templates that do not
need it, so a table with survival only is valid — it just yields shorter captions.

If your table already holds a `feature_path` column, those paths are used directly
and `generic_feature_dir` is ignored.

**A text encoder.** The reported configs set `text_model_name: MahmoodLab/TITAN`,
which is a **gated** HuggingFace repository: request access there and authenticate
(`huggingface-cli login`) or the first run fails on download, not on your data. Any
HuggingFace text model works instead — set `model_type: hf` with the model's name,
as `configs/smoke_generic.yaml` does with `prajjwal1/bert-tiny`. Only the two
projection heads train, so the text tower is a frozen choice, not a tuned one.


## Configure it

Copy `configs/pretrain_generic.yaml` and edit its data block. That file is the
reported TRACE recipe — identical to `pretrain_trace.yaml` from the backbone section
down, so the objective, head, sigma, temperature, sampler and schedule are the ones
the paper reports — and only its ingestion differs:

```yaml
dataset_type: GENERIC
clinical_csv: /path/to/clinical.csv
generic_feature_dir: /path/to/trident/slide_features
feature_ext: .h5
duration_units: months        # 'months' or 'days'

column_map:                   # omit any key to keep the default name
  patient_id: case
  slide_id: wsi
  duration: followup_months
  event: died
  organ: tumour_type

patient_id_column: bcr_patient_barcode   # what the loader emits; leave as is
```

**Copy the whole file, do not assemble fragments.** Configs do not inherit from one
another: `load_config` merges exactly one `--config` over the dataclass defaults in
`src/tracelib/utils/config.py`, so any key you leave out falls back to that default
rather than to `pretrain_trace.yaml`.

**Do not start from `configs/smoke_generic.yaml`.** It drives the same code path and
is what `make smoke-generic` runs, but its settings exist to make the pipeline
testable without model downloads.  It trains, and the result has
nothing to do with TRACE.

**Declare `duration_units`.** It is not inferred. Reading days as months compresses
every survival time by about 30x and still trains happily, producing curves that
look plausible and are wrong.

**Read the join line the loader prints.** It reports how many feature files it found
and how many rows matched one. A join that matches nothing is an error; a partial
match drops the unmatched rows and names examples. This is the most common setup
problem and a cheap place to catch it.

## Train

Outputs are written under `TRACE_OUTPUT_ROOT`:

```bash
export TRACE_OUTPUT_ROOT=/path/to/outputs

python -m scripts.train_trace --config my_config.yaml --organ_filter Lung
```

That writes two things you need: the checkpoint, and
`<name>_data_splits.json` recording which patients were in train, val and test.

One adapter per cancer type; `--organ_filter` selects which. `TRACE_DATA_ROOT` and
`TRACE_FEATURE_ROOT` also exist and are what the `${oc.env:...}` interpolations in
the shipped configs resolve against, but with `GENERIC` you can give absolute paths
instead and skip them.

The wrappers in `scripts/bash_scripts/` run the reported cohorts across all five
cancers; they encode PLCO/TCGA composition per cancer, so they are for reproduction
rather than for your own data:

```bash
ARM=trace scripts/bash_scripts/pretrain.sh Lung
```

**Keep the split.** Training writes the split it used to
`<experiment_name>_data_splits.json`. Whatever you fit on these embeddings
afterwards has to use that same file. Split again from scratch and the adapter will
have been trained on patients your evaluation treats as held out, which inflates the
result in a way nothing afterwards can detect.
`tracelib.data.splits.load_split` reads the file back and refuses one that does not
cover every patient in the cohort — so a cohort that has changed since is an error
rather than a quietly different split.

## Two properties of the training loop

- **Training length is set by `patience`, not `epochs`.** The loop runs until the
  primary metric has not improved for `patience` epochs. `epochs` only sets the
  horizon of the cosine learning-rate schedule, so lowering it makes the schedule
  decay faster rather than ending the run sooner.
- **The realized batch is smaller than `batch_size`.** The sampler draws whole
  groups and is capped by how many distinct contrastive keys exist, so on the
  reported cohorts TRACE realizes 64 for the well-populated cancers, 40 for Brain
  and 32 for Head & Neck. With your own cohort sizes the cap will differ; the
  realized size is printed per epoch.

## Your own caption templates

TRACE aligns slides with text describing outcomes, so the caption bank is part of
the method. To use your own wording — a different language, different clinical
conventions, fields specific to your cohort — point `templates_path` at a YAML or
JSON file:

```yaml
templates_path: /path/to/my_templates.yaml
```

`examples/my_templates.yaml` is a complete override file to copy:

```yaml
# name only the groups you are replacing
tier1:
  - "{organ} carcinoma, overall survival {os_time} months"
tier3:
  os:
    - "{organ} tumour, patient survived {os_time} months"
  censored_os:
    - "{organ} tumour, alive at last follow-up, {os_time} months"
```

Groups you do not name keep the built-in templates, so overriding one tier is a
valid and small change. Placeholders may use `organ`, `os_time` and any of the
optional columns above; a template whose fields a patient lacks is skipped for that
patient. A tier or group name that does not exist is an error rather than a silently
ignored section — see `src/tracelib/text_generation/templates.py` for the full set of
groups, and `src/tracelib/text_generation/text_generator.py` for how tiers are chosen.


---

# 2. Use the adapter you trained

Section 1 ends with a checkpoint. A trained adapter is a frozen encoder: frozen
slide features in, prognostic embedding out. What you build on those embeddings is
yours — a survival head, a classifier, a clustering, whatever the question is.

`examples/embed_slides.py` is the whole interface, and `make examples` runs it on
the fixtures.


## What a checkpoint contains

Only the two projection heads are trained, so those are the only weights that
matter. The rest of the file is the frozen backbone, which is rebuilt from the model
hub at load time rather than read from the checkpoint.

The checkpoint also stores the config it was trained with which is what lets it be reloaded without you supplying
any of them. `tracelib.models.checkpoint_utils.reconstruct_contrastive_model`
rebuilds the model from that stored config, so the architecture never has to be
restated and `load_state_dict` can stay strict.

## Get embeddings for your own slides

```bash
python examples/embed_slides.py \
    --checkpoint path/to/trace_pretrain_Lung_best_cindex_model.pt \
    --features   path/to/trident/slide_features \
    --out        embeddings.npz
```

Each
embedding is written with its slide id, which is the feature filename minus the
extension. That id is how you join the embeddings back to your clinical table.
  
The adapter has two towers. `embed_slides.py` uses the image tower,
`encode_images`: frozen slide features in, prognostic embedding out . The text tower, `encode_texts`, embeds captions into the same
space.



---

# The arms

```bash
ARM=trace   scripts/bash_scripts/pretrain.sh Lung    # continuous survival-rank kernel
ARM=mpclip  scripts/bash_scripts/pretrain.sh Lung    # multi-positive: equal survival time
ARM=vanilla scripts/bash_scripts/pretrain.sh Lung    # textbook CLIP, P = I
```

The reported TITAN baseline trains no adapter, it is the same downstream
head fit on the raw frozen features so it has no entry here.

The three contrastive arms share head, backbone, captions, sampler and schedule and
differ only in the target matrix.

Ablations are flag overrides on the same configs — see
`configs/ablations/README.md`.
