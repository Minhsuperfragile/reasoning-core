# Data

The files are not in git. They are in `data.tar.gz` on Google Drive: see "Models and data" in the main [README](../README.md).

| File | Content | Source and licence |
|---|---|---|
| `sciq_test.json` | SciQ test split | Allen Institute for AI, CC BY-NC 3.0 (non-commercial) |
| `gsm8k_test.json` | GSM8K test split | `openai/gsm8k`, MIT |
| `corpus_granite.pt`, `corpus_qwen.pt` | calibration text as tokens: model answers and WikiText-2 | written by `python -m experiments.pruning.make_corpus` and `make_facts`; WikiText-2 is CC BY-SA |
| `common.json` | the Qwen answers as plain question/answer text | written by `python -m experiments.pruning.make_common` |
