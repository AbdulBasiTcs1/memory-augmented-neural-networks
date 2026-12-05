# Memory Augmented Neural Networks for Story Question Answering

AIC380: Artificial Neural Networks and Deep Learning, Lab Terminal Project
COMSATS University Islamabad, Attock Campus. Instructor: Maryam Bibi.

A story is given to the model as separate memory sentences, together with a
question. The model must find the supporting fact in its memory and answer
with one word. Ordinary sequence models squeeze the whole story into one
fixed vector and lose that fact. This project measures that failure with 4
baselines (Lab 3), then builds a custom multi hop external memory network
that reads the memory directly (Lab 4), and serves both live in a web app
for the terminal viva (Week 3).

## Problem formulation

- Dataset: bAbI en-10k, Tasks 1, 2 and 3 (1, 2 and 3 supporting facts)
- Input: story sentences as memory slots, plus a question
- Output: one word answer, classification over the answer vocabulary
- Loss: Sparse Categorical Crossentropy
- Split: official bAbI test set locked. Official train split into train and
  validation, seed 42, stratified by task. Tokenizer fitted on train only.
- Metrics: Accuracy, Precision, Recall, Macro F1, ROC-AUC, confusion matrix,
  parameter count and inference latency. Never accuracy alone.

## Pipeline

| Phase | Tag | Deliverable |
|---|---|---|
| Lab 3, Week 1 | v1.0-lab3 | 4 literature backed baselines, saved weights, benchmark and gap analysis. DONE |
| Lab 4, Week 2 | v2.0-lab4 | Proposed multi hop memory network, ablation study, unified comparison, src/inference.py. DONE |
| Terminal, Week 3 | v3.0-terminal | Web app with live Baseline vs Proposed switcher, confidence, latency and memory attention explanation |

## Baselines (Lab 3)

TextCNN, LSTM, BiLSTM and a small Transformer Encoder. All four receive the
same flattened story plus question input and are trained under identical
conditions: same splits, Adam, early stopping, best checkpoint only.

## Proposed model (Lab 4)

End-to-End Memory Network style multi-hop external memory network
(src/proposed_model.py): the story stays as 50 separate memory sentences,
read over 3 hops of attention with residual LayerNorm updates
(u = LayerNorm(u + o)), MemN2N word-position encoding inside each sentence
embedding, and a learned sentence-position embedding so fact order is
visible. Label smoothing 0.1, dropout 0.3, same splits, seed, optimizer
and early stopping as the baselines. The final hop's attention over the
memory sentences is the model's supporting-fact explanation, served by
src/inference.py (ModelPredictor: prediction, confidence, latency,
attention explanation) for the Week 3 web app.

Locked test set results (experiments/lab4_master_comparison.csv):
proposed 0.8727 accuracy / 0.8720 Macro F1 / 0.9860 ROC-AUC with 12,230
parameters, against the best baseline (LSTM) at 0.4617. Per task:
1.000 / 0.813 / 0.805 on Tasks 1 / 2 / 3. Ablation
(experiments/lab4_ablation_table.csv): removing multi-hop costs 0.2800
accuracy, removing the residual LayerNorm costs 0.0154, and removing
label smoothing gains 0.0083, so the smoothing claim is honestly
withdrawn for this benchmark. Full write-up in
docs/Lab4_Technical_Report.pdf.

## Repository structure

```
configs/config.yaml            seed, splits, hyperparameters, paths
src/data_pipeline.py           Module 1: download, parse, split, tokenize, save preprocessors
src/metrics.py                 Module 3: shared multi-metric evaluation
src/baselines/models.py        Module 2: the 4 baseline architectures
src/baselines/train_baselines.py  train all baselines, fill the manifest and benchmark table
src/proposed_model.py          Module 4: the proposed multi-hop memory network
src/train_proposed.py          train the proposed model, fill the manifest and its table
src/ablation_study.py          Module 5: ablation variants A to D
src/inference.py               Module 6: ModelPredictor with attention explanation
src/lab4_results.py            Lab 4 master comparison, per-task table, failure cases
saved_models/preprocessors/    vocab.json, class_map.json, split_indices.json, dataset_stats.json
saved_models/baselines/        best weights of the 4 baselines
saved_models/weights_manifest.json  file, params, size, best epoch for every stored model
experiments/                   benchmark tables, learning curves, confusion matrices
docs/literature_survey.md      4 papers, 2024 to 2026, mapped to the baselines
docs/gap_analysis.md           baseline failure modes the Lab 4 model must fix
```

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data_pipeline.py
python src/baselines/train_baselines.py
```

Results land in `experiments/lab3_baselines_table.csv` and
`saved_models/weights_manifest.json`.

## Team and commit rule

Final marks are scaled by individual GitHub authorship and the live viva.
Every member commits the module they own, under their own GitHub account,
with clear messages. No member commits another member's module for them.
