# reasoning-core

Does a small language model contain one group of neurons that carries reasoning in general, separate from knowledge?
The answer so far is that no such group was found, and that several natural ways of measuring it turned out to be wrong when tested on networks where the answer is known.

## Origin

This work continues from and builds on [Cale_Experimentation](https://github.com/ParkingSoman/Cale_Experimentation), folder `research/qwen4_35b_lab/decomposition`.
That project pruned about 97% of the MoE (mixture-of-experts) neurons of a 35B Qwen model without retraining and reported that reasoning and tool use survived while trivia knowledge did not.
This repository tests that idea on small models.
Parts of `src/rcore` (`select`, `solve`, `blocks`, `build`) are ported from it. Section 1 of the report checks the original claims against the original logs.

## Status

Paused as of December 2026. Not peer reviewed. This is one person's work, with AI assistance (Claude) for code and text.
The main question is **unanswered**, not answered "no".

## Main findings

Scores written "0 to 1" mean 0 = guessing and 1 = the untouched model.
Strength: *preregistered* means the criteria were written down beforehand (see the caveat under [Documents](#documents)); *exploratory* means they were not; *control failed* means the result may not be read as a formal one.

| Finding | Key numbers | Strength | Report |
|---|---|---|---|
| Keeping neurons by their activity on a task looks more like pruning for that task than like finding a reasoning core. What survives depends on the calibration text. | Granite 3.1 MoE 1B, 25% of MLP neurons kept: closed-book knowledge 0.08, tasks with the facts in the prompt 0.73 (0 to 1). At 50%, raw accuracy on addition is 0.73 with reasoning calibration text and 0.30 with knowledge text; on capitals, 0.26 and 0.63. | exploratory | [§3](docs/REPORT.md#3-results), [§6](docs/REPORT.md#6-where-does-the-phenomenon-come-from-architecture-pretraining-or-post-training) |
| Knowledge can be trimmed away from Granite 2B, but this did not replicate on OLMo-2 1B. | 16% of MLP neurons removed. Granite: knowledge 0.26, skills 0.96. OLMo-2: knowledge 0.62, random removal 0.73. | exploratory (on OLMo-2 the 16% level was fixed before the run) | [§8](docs/REPORT.md#8-gradually-trimming-away-knowledge), [§9](docs/REPORT.md#9-replication-on-olmo-2-1b-and-a-test-of-long-reasoning) |
| Our own index (Reasoning Core Index, RCI) accepts things that are not a shared core. | A union of six private neuron groups is accepted as a core (RCI +0.46 and +0.37, 2 of 2 seeds). Six tasks with six separate tables are accepted too (+0.92 and +0.93). | audit on known cases; trial seeds | [§11, check A](docs/REPORT.md#11-small-transformers-planted-core-no-core-and-ordinary-training-trial-run-only) |
| Moving neuron signals between sentences at all tokens calls certainly-private tables shared. | Score 0.88 to 0.98 on four private tables. | found on a planted control while designing the measure | [§15](docs/REPORT.md#15-measuring-at-every-token-on-granite-not-answered-yet-but-we-know-why) |
| In small transformers, six tasks that use the same table share neurons and code. | 15 of 15 task pairs on each of four new seeds. | preregistered, **control failed**: not a formal result | [§14](docs/REPORT.md#14-confirmation-on-new-seeds-and-on-real-models) |
| Addition and multiplication do not share a code in three real models. | Code similarity at most 0.04 (OLMo-2 1B, used to tune the method; Granite 2B and Qwen3.5 0.8B, confirmation runs). | preregistered for Granite and Qwen | [§14](docs/REPORT.md#14-confirmation-on-new-seeds-and-on-real-models) |
| Separating the arithmetic neurons from knowledge failed its criteria on Granite and Qwen. | Granite: facts with numeric answers lose 0.23 (upper bound 0.30, limit 0.20). Qwen: the measurement did not suit the model. | preregistered, failed | [§14](docs/REPORT.md#14-confirmation-on-new-seeds-and-on-real-models) |
| A measurement at every token on Granite could not be read. | Two of four controls failed. | preregistered, control failed | [§15](docs/REPORT.md#15-measuring-at-every-token-on-granite-not-answered-yet-but-we-know-why) |
| Granite 2B, answering at once, manages at most one reasoning step. | From two steps up no task reaches 0.60 accuracy. Writing the steps out solves some tasks. | exploratory | [§16](docs/REPORT.md#16-tasks-where-look-up-is-not-enough-how-many-steps-can-granite-2b-do) |
| Dory2.0-4B with four loops instead of one did not reach the bar. | Gain 0.07 [0.05, 0.09]; 0.10 was needed. | **pilot only**; the formal question set was never run | [§17](docs/REPORT.md#17-do-more-loops-help-dory20-4b-pilot-only) |

## What may be reusable

- **Small transformers with planted shared and separate computation.** They work as test cases for measures of circuit overlap: run your measure where the right answer is known before running it on a real model. They have 4 layers and 4096 MLP neurons (`src/tcore`, `experiments/tiny`). The planted boundaries are not perfectly clean; sections 13 and 14 describe where they blur.
- **A list of measures that failed on them or on other planted controls**, with the reason for each:
  - RCI (sufficiency plus necessity of a neuron set) cannot tell a shared computation from a union of private ones (§11).
  - "Break one task and see whether the others break" missed its preregistered thresholds (§11).
  - "Teach a new task to attention only" shows that an operation exists in the MLPs, not that the old tasks share it (§11).
  - "Retrain one task and see whether the others follow" passed its checks but can understate sharing, because training can go around the shared computation (§13, §14).
  - Swapping signals at all tokens confuses neurons that read the prompt with neurons that compute (§15).

## Repository layout

```
src/rcore/       selection, ridge re-solve, pruned models, tasks, RCI
src/tcore/       the small transformers and their data
experiments/     pruning (report §1-5), stages (§6), core (§7-9), rci (§10),
                 tiny (§11, 13, 14), real (§12, 14-17)
scripts/         sweep.sh, facts.sh, unpack_assets.sh, checksums
docs/            REPORT.md, THEORY.md, prereg/
tests/           pytest
data/ models/    downloaded from Google Drive (not in git)
results/         saved tables, logs and per-question results
```

## Setup

Developed on Windows 11 with a single RTX 5060 Ti (16 GB). From the repository root:

```bash
uv venv --python 3.12 .venv
source .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
pytest
```

`tests/test_port.py` compares the port with the original code. It needs a checkout of Cale_Experimentation next to this repository, or its path in `CALE_REPO`.
Dory needs a separate environment: see `results/dory/env.txt` and [PREREG_DORY.md](docs/prereg/PREREG_DORY.md).

## Models and data

Trained models and data are not in the repository. Download the archives from Google Drive:

[**Google Drive: link to be added**](https://drive.google.com/drive/folders/1WdZvyVWRhI_SJ59nlLkIAvmNE4ilBHH3?usp=sharing)

Then, with FOLDER the folder that holds them:

```bash
bash scripts/unpack_assets.sh FOLDER   # unpacks and checks SHA-256
```

| Archive | Content | Size |
|---|---|---|
| `tcore-models.tar` | the small transformers | about 1.2 GB |
| `planted-granite.tar` | only the neurons added to Granite as planted controls; no Granite weights | about 140 MB |
| `data.tar.gz` | question sets and calibration text | about 1 MB |

Intermediate masks and activations (`results/**/*.pt`, `*.npz`) are not published and must be recomputed. The base models (Granite, OLMo, Qwen and others) are not redistributed here. The `.pt` files are Python pickles: load them only if you trust this source.

## Running

Everything runs from the repository root as `python -m experiments.GROUP.NAME ARGS`. One example per group:

| Command | What it does | GPU |
|---|---|---|
| `python -m experiments.pruning.analyze` | tables and figure for §1-5 from saved results | no |
| `python -m experiments.stages.analyze_stages` | tables for §6 from saved results | no |
| `python -m experiments.core.run_repeat olmo2` | the §9 replication on OLMo-2 (needs the data; reuses saved scores) | yes |
| `python -m experiments.rci.analyze_rci toy` | RCI on networks with a known answer (§10) | no |
| `python -m experiments.tiny.confirm read 8 9 20 21` | reads the §14 criteria from saved results | no |
| `python -m experiments.real.harder table` | accuracy by number of steps (§16) | no |

Each section of the report lists its full commands.

## Documents

- [docs/REPORT.md](docs/REPORT.md): the full report, including corrections and failures.
- [docs/THEORY.md](docs/THEORY.md): definitions and proofs behind RCI.
- [docs/prereg/](docs/prereg/): criteria files for [RCI](docs/prereg/PREREG_RCI.md), [small transformers](docs/prereg/PREREG_TCORE.md), [every-token measurement](docs/prereg/PREREG_EVERYWHERE.md) and [Dory](docs/prereg/PREREG_DORY.md).

The documents were translated from Vietnamese; the originals are at commit `edc6ed7`.

**About "preregistered":** only the first version of the small-transformer criteria was committed before any of its results (`ce98206`, 2026-12-25). All other criteria, including the later additions to that file, were committed together with the results. For those, the git history does not prove that they were written first; you have only the author's statement.

## Data sources and licences

| Source | Licence |
|---|---|
| SciQ test split | CC BY-NC 3.0 (**non-commercial**) |
| GSM8K test set (`openai/gsm8k`) | MIT |
| WikiText-2, used in the calibration text | CC BY-SA |
| Model-generated calibration text | produced by Qwen3.5-0.8B and Granite 3.1 |

## Licence

The parts ported from Cale_Experimentation are under the MIT licence:

<details>
<summary>MIT licence, Copyright (c) 2026 Cale Contributors</summary>

Copyright (c) 2026 Cale Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</details>

No licence has been chosen yet for the remaining code.
