# Gap Analysis, Lab 3 Task 4

Fill this after the benchmark in experiments/lab3_baselines_table.csv exists.
Every claim below must point at a number in that table or a confusion matrix
in experiments/. This document is the justification for the Lab 4 design, so
an unsupported claim weakens Lab 4 as well.

## Expected failure modes to test against the real results

1. Fixed vector bottleneck: all 4 baselines compress the full story into one
   vector, so the exact supporting sentence competes with every irrelevant
   sentence. Check: accuracy per task, Task 1 vs Task 2 vs Task 3.
2. Supporting fact dilution: performance should fall as the number of
   supporting facts grows from 1 to 3, because a memory-less model has no
   way to chain facts.
3. Answer class confusion: inspect the confusion matrix for systematic
   confusion between location answers and person answers.
4. Latency and size trade-off: record which baseline is most accurate per
   parameter and per millisecond, not only which is most accurate.

## Gap the Lab 4 model must close

Write here, in your own words and with the measured numbers: which failure
above is largest, and which architectural component (external memory slots,
multi hop attention, positional encoding) is expected to fix it, and by how
much it must improve to beat the best baseline on the primary metric.
