# Gap Analysis, Lab 3 Task 4

Filled from the real Lab 3 results: `experiments/lab3_baselines_table.csv`,
`experiments/per_task_accuracy.csv`, `experiments/per_class_recall.csv`,
`experiments/confusion_matrices.png` and `experiments/learning_curves.png`.
Every claim below points at one of those artifacts.

## The benchmark in one paragraph

On the locked test set (3,000 samples, 1,000 per task) the LSTM is the best
baseline overall: accuracy 0.4617, macro F1 0.4614, ROC-AUC 0.8416, with
102,086 parameters. The BiLSTM is second (0.4460) despite having the best
validation accuracy of the four (0.5200) and twice the LSTM's parameters
(201,670). TextCNN reaches 0.3913 and the Transformer is last at 0.3440.
Chance is 0.167 (6 answer classes), so every baseline learned something,
and every baseline is still wrong more often than it is right.

## Failure mode 1: the fixed vector bottleneck is real, and it is task-shaped

Per-task test accuracy (`experiments/per_task_accuracy.csv`):

| Model | Task 1 (1 fact) | Task 2 (2 facts) | Task 3 (3 facts) | Fall, T1 to T3 |
|---|---|---|---|---|
| TextCNN | 0.569 | 0.344 | 0.261 | -0.308 |
| LSTM | 0.501 | 0.445 | 0.439 | -0.062 |
| BiLSTM | 0.477 | 0.430 | 0.431 | -0.046 |
| Transformer | 0.471 | 0.331 | 0.230 | -0.241 |

The two models that compress the story hardest, TextCNN (max-pooled
convolutions) and the Transformer (masked mean of one attention block),
collapse as the number of supporting facts grows. The recurrent models
carry the story state forward, so they degrade far less, but they still
end at 0.43 to 0.44 on Task 3. No baseline can point at the sentence that
proves its answer, because none of them keeps the sentences separate.

## Failure mode 2: the second supporting fact is where the damage happens

For TextCNN and the Transformer almost the whole fall happens between
Task 1 and Task 2 (-0.225 and -0.140), the step where the answer stops
being in one sentence and has to be chained across two. The recurrent
models also drop at that step, then stay flat. This is exactly the
operation a memory-less architecture cannot do deliberately: find fact
one, use it to find fact two, then answer.

## Failure mode 3: no single answer class collapses

Per-class recall (`experiments/per_class_recall.csv`) shows errors are
spread across all 6 locations rather than concentrated in one. The
weakest cells are the Transformer's office (0.243) and garden (0.285)
and TextCNN's office (0.302); the LSTM's worst class, hallway at 0.412,
is still better than most other models' best classes. So the problem is
not class imbalance or a broken class. It is the reasoning load, which
is why the fix in Lab 4 is architectural, not a data fix.

## Failure mode 4: more capacity bought validation, not test, accuracy

The BiLSTM has the best validation accuracy (0.5200) and the most
parameters, yet loses to the LSTM on test (0.4460 vs 0.4617). Its
learning curve shows why: training accuracy reached 0.680 by epoch 29
while validation accuracy plateaued near 0.50 and validation loss rose
from about 1.20 to 1.34. That is overfitting, and it is the reason the
project uses best-checkpoint selection on validation for every model.
TextCNN shows the same pattern in milder form (validation 0.4620, test
0.3913). The LSTM has the smallest validation to test gap (0.4673 to
0.4617). On efficiency, the LSTM also gives the most test accuracy per
parameter of the recurrent models, and all four models sit in a narrow
latency band (97 to 110 ms per single sample on this CPU, dominated by
single-call overhead), so latency is not what separates them.

## The gap Lab 4 must close

The single largest, best-measured gap is Task 2 and Task 3 accuracy:
the best baseline manages only 0.445 (Task 2, LSTM) and 0.439 (Task 3,
LSTM), and the two non-recurrent baselines fall to 0.23 to 0.34 there.
To beat the best baseline overall, the Lab 4 model must exceed 0.4617
test accuracy, and the honest place to win it is the multi-fact tasks.

The Lab 4 design answers each measured failure directly:

1. **External memory slots** against failure modes 1 and 2: the story
   stays as separate sentences (the `mem_ids` view, 50 by 12, already
   produced by the Lab 3 pipeline), so the supporting sentence is never
   averaged away into a fixed vector.
2. **Multi-hop attention** against failure mode 2: the question reads
   the memory, updates, and reads again, which is the chaining
   operation Task 2 and Task 3 require and no baseline performs.
3. **Positional encoding of memory sentences** against fact-order
   errors: bAbI answers depend on the order facts arrived (who moved
   last), and a bag of sentences without order cannot express that.
4. **Same discipline** against failure mode 4: identical splits,
   identical metrics module, early stopping on validation accuracy
   and best-checkpoint selection, so the Lab 4 comparison is against
   these exact numbers on this exact test set.

## Reproducibility notes (honest record)

Two training runs (LSTM, and the Transformer's first run) were
interrupted by VM restarts, and the BiLSTM run was interrupted in its
final epoch. In each case the best checkpoint on disk was verified
against the training log (its measured validation accuracy matched the
logged best epoch) and evaluated on the locked test set through
`src/metrics.py`; the manifest records this per model. The Transformer's
first checkpoint also exposed two builder defects (Lambda layers that
Keras 3 cannot reload, and a positional embedding that was never
trained or saved); both were fixed and the Transformer was retrained
under the fixed builder, which is the result reported here. All four
final checkpoints reload with a default `load_model` call and reproduce
their recorded test accuracies exactly.
