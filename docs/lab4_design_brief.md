# Lab 4 Design Brief: Proposed Multi-Hop Memory Network

Status: LOCKED by Abdul on 2026-12-05. Build started the same day.
Nothing in this brief is itself a result: every number claimed for Lab 4
comes from the trained artifacts and the locked test set, measured against
the real Lab 3 benchmark (release v1.0-lab3).

## Where Lab 3 left us

Locked test set, 3,000 samples, Tasks 1, 2 and 3:

| Model | Accuracy | Macro F1 |
|---|---|---|
| TextCNN | 0.3913 | 0.3873 |
| LSTM (best baseline) | 0.4617 | 0.4614 |
| BiLSTM | 0.4460 | 0.4431 |
| Transformer | 0.3440 | 0.3413 |

Per task accuracy, Tasks 1 / 2 / 3: LSTM 0.501 / 0.445 / 0.439,
BiLSTM 0.477 / 0.430 / 0.431, TextCNN 0.569 / 0.344 / 0.261.
BiLSTM reached 0.68 train accuracy but only 0.4460 on test: it overfits.

The proven gap: every baseline squeezes the whole story into one fixed
vector, so the exact supporting fact is lost, and the loss grows as the
number of supporting facts grows. Lab 4 must win Tasks 2 and 3, where
chaining facts matters.

## The proposed model: a multi-hop external memory network

Built on End-to-End Memory Networks (Sukhbaatar et al., 2015), with two
deliberate enhancements that a plain copy of a 5th off-the-shelf model
would not have. Inputs come from the locked Lab 3 pipeline, unchanged:
`mem_ids` (50 sentences by 12 tokens), `question_ids` (12 tokens),
vocabulary 39, answer classes 6.

| Stage | What happens | Tensor shape |
|---|---|---|
| Input memory | Story sentences, most recent 50, as token ids | (50, 12) |
| Input question | Question as token ids | (12,) |
| Sentence embedding | Bag of words with positional encoding, per sentence | (50, 64) |
| Memory vectors | Input memory A and output memory C, both from the same sentences | (50, 64) each |
| Question vector | Embedded question, summed | (64,) |
| Hop, repeated 3 times | Attention over memory: p = softmax(u . m), read o = sum p_i * c_i, then u = LayerNorm(u + o) | p: (50,), u: (64,) |
| Classifier | Dense layer on the final question vector, softmax | (6,) |
| Loss | Sparse Categorical Crossentropy, label smoothing 0.1 | scalar |

### The two enhancements, and why each is there

1. **Multi-hop attention with residual connections and LayerNorm.**
   One hop can find one fact; Tasks 2 and 3 need facts chained. Each hop
   re-reads the memory with the updated question vector, and the residual
   plus LayerNorm keeps the question vector from drifting or collapsing
   across hops. This is the primary structural component, and it answers
   the Task 1 to Task 3 collapse directly.
2. **Positional encoding of memory sentences.** Task 2 and 3 stories are
   ordered: "Mary moved to the bathroom, then John went to the hallway."
   Without order, the memory cannot tell which fact came later, and the
   answer to a "before" question is a guess. The encoding is added to each
   sentence embedding so order is visible to the attention.

Training enhancement (counts as the Lab 4 loss improvement, not a third
architecture change): **label smoothing 0.1**, to fight the overfitting
BiLSTM showed (0.68 train vs 0.4460 test). Dropout 0.3 is kept, as in the
baselines.

### Explainability, built in

The attention weights p from the final hop are a probability over the 50
memory sentences. The sentence with the highest weight is the model's
supporting fact, shown highlighted in the Week 3 web app next to the
prediction. This is the token attribution the Terminal viva requires,
and it needs no extra module.

## Ablation study (statement variants A to D)

Same splits, seed 42, optimizer and early stopping as Lab 3, batch 64
as in Lab 3, one factor changed at a time:

| Variant | Change | What it proves |
|---|---|---|
| A, full proposed | Nothing removed | The headline number |
| B, w/o multi-hop | 1 hop instead of 3 | The value of chaining facts across hops |
| C, w/o residual and LayerNorm | Plain u = u + o update | The value of the stabilised hop update |
| D, w/o label smoothing | Standard crossentropy | The value of the training enhancement |

Each variant's weights go to `saved_models/ablations/`, results to
`experiments/lab4_ablation_table.csv`, with the metric delta plotted.

## Fairness rules (same as Lab 3)

Same locked test set, same `metrics.py`, same early stopping patience 5,
max 30 epochs. No new tokenizer, no new split. The master comparison
table places all 4 baselines beside the proposed model on accuracy,
precision, recall, Macro F1, ROC-AUC, parameters and latency, plus
confusion matrices and 5 concrete failure cases with root causes.

## Targets to beat

- Overall test accuracy above 0.4617 (LSTM), with Macro F1 above 0.4614.
- Task 2 accuracy above 0.445 and Task 3 above 0.439: winning these two
  tasks is the design's job, even if Task 1 stays close to the baselines.
- If the proposed model does not beat the baselines, the report says so
  honestly and the accuracy to latency trade-off is the claim instead.

## Files to build, in order

1. `src/proposed_model.py` and `src/train_proposed.py` (Module 4)
2. `src/ablation_study.py` (Module 5)
3. `src/inference.py` with a `ModelPredictor` that loads only saved
   weights and preprocessors, and returns prediction, confidence,
   latency and the attention explanation (Module 6)
4. `experiments/lab4_ablation_table.csv` and the master comparison table
5. Lab 4 report, 4 to 5 pages, tag `v2.0-lab4`

## Risks, stated before building

- Training is cheap on this CPU (vocabulary 39, embedding 64, 3 hops
  over 50 sentences), so time is not the risk; overfitting is, as
  BiLSTM proved. Dropout, label smoothing and early stopping are the
  mitigation, and the ablation will show whether they worked.
- If multi-hop attention does not beat LSTM, the honest result is still
  a complete Lab 4: the ablation table shows exactly which component
  failed, and that is what the rubric asks to prove.
