# Memory Augmented Neural Networks for Story Question Answering on bAbI

AIC380 Artificial Neural Networks and Deep Learning, Lab Assignment 3 (Week 1)
Abdul Basit, COMSATS University Islamabad, Attock Campus. Instructor: Maryam Bibi
Code and artifacts: github.com/AbdulBasiTcs1/memory-augmented-neural-networks, tag v1.0-lab3

This is the text source of `docs/Lab3_Technical_Report.pdf` (built by
`docs/build_report_pdf.py`, which reads every table from the experiment
artifacts). The PDF is the submitted deliverable.

## Abstract

This report covers Phase I of a three-week project on memory augmented neural
networks. The task is story question answering on the bAbI en-10k benchmark
(Tasks 1, 2 and 3): given a short story and a question, predict the one-word
answer, a classification over 6 location classes. Four literature-backed
baselines (TextCNN, LSTM, BiLSTM and a small Transformer encoder) were trained
under identical conditions on a leakage-free pipeline (27,000 train, 3,000
validation, 3,000 locked test samples, seed 42) and compared with a shared
multi-metric suite. The LSTM is the best baseline (test accuracy 0.4617, macro
F1 0.4614). The central finding is per-task: accuracy collapses as the number
of supporting facts grows, most sharply for the non-recurrent models (TextCNN
0.569 to 0.261 from Task 1 to Task 3). Section 6 turns that measurement into
the design requirements for the Lab 4 multi-hop memory network.

## 1. Problem formulation

Input: a story of short factual sentences (for example, "Mary moved to the
bathroom. John went to the hallway.") and a question ("Where is Mary?").
Output: one word, classified over the 6 answer classes bathroom, bedroom,
garden, hallway, kitchen and office, with Sparse Categorical Crossentropy
loss. Two tensor views of each sample are produced by the pipeline: the
baseline view seq_ids of shape (360,), the story flattened with the question
appended, and the memory view mem_ids of shape (50, 12) with question_ids of
shape (12,), which keeps the story as separate sentences for the Lab 4 memory
model. Only the most recent 50 story sentences are kept, the same memory
window for every model, because Task 3 stories can run to hundreds of
sentences. The problem tests memory precisely because the answer is provable
from one, two or three supporting sentences, and the model is never told
which sentences they are.

## 2. Literature review

| Paper (2025, journal) | Dataset | Architecture | Headline result |
|---|---|---|---|
| Liang et al., Frontiers in Artificial Intelligence | bAbI, all 20 tasks | MT-DNC: differentiable neural computer with working and long-term memory | Mean word error rate 2.2%, vs 3.2% for the previous best DNC |
| Jia et al., Transactions on Machine Learning Research | Survey of memory benchmarks | Taxonomy: implicit, explicit and agentic memory in LLMs and MLLMs | Plain retrieval often beats elaborate memory on long-conversation QA |
| Ferrand et al., PLoS ONE | bAbI 10k, all 20 tasks | MANN-inspired key-value memory layer, local learning rules, no BPTT | 13 of 20 tasks solved with random embeddings, 16 of 20 with pretrained ones |
| Wang et al., Neurocomputing | Multi-Session Chat, Carecall | Recursive summarisation as long-term dialogue memory (LLM-Rsum) | F1 20.48 vs 18.94 without memory, consistent across three LLMs |

Two 2025 conference papers complete the picture: MemReasoner (ICML 2025)
reaches 91.6% on bAbI Task 1 in BABILong by learning fact order in an episodic
memory and reading it over hops, while its transformer baselines degrade
sharply, and LongMemEval (ICLR 2025) sets the multi-metric, multi-ability
evaluation standard this project follows. The foundations are End-to-End
Memory Networks (2015), whose multi-hop soft attention over memory sentences
and 50-sentence window our Lab 4 design inherits, the Neural Turing Machine
(2014) and the Differentiable Neural Computer (2016). Liang et al. show an
external memory winning on this exact benchmark; Ferrand et al. show the
input embedding matters as much as the memory itself.

## 3. Data pipeline and split verification

| Split | Samples | Source |
|---|---|---|
| Train | 27,000 | Official bAbI train, 90%, stratified by task |
| Validation | 3,000 | Official bAbI train, 10%, stratified by task |
| Test | 3,000 | Official bAbI test, locked, 1,000 per task |

src/data_pipeline.py downloads and parses Tasks 1 to 3, then splits only the
official train files; the official test files are never used for training,
validation or fitting. The vocabulary (39 words) is built from the train
split only, so an unseen test word becomes the unknown token rather than
leaking into preprocessing. The saved artifacts, reused unchanged by Lab 4,
are vocab.json, class_map.json, split_indices.json and dataset_stats.json in
saved_models/preprocessors/. The pipeline was run end to end and its outputs
verified (shapes 27,000 by 360 and 27,000 by 50 by 12) before any model was
trained.

## 4. Baseline models

All four baselines consume the same seq_ids view and are trained under
identical conditions: Adam (learning rate 0.001), batch size 64, at most 30
epochs, early stopping with patience 5 on validation accuracy, and only the
best checkpoint saved. Batch size was raised from 32 to 64 for all four
models equally to keep CPU training time practical; architectures, data and
the stopping rule are unchanged. TextCNN applies parallel convolutions
(kernels 3, 4, 5) with global max pooling. The LSTM reads the flattened story
once and classifies from its final state. The BiLSTM concatenates forward and
backward final states. The Transformer encoder uses one 4-head self-attention
block with a learned positional embedding and masked mean pooling. The shared
deliberate weakness: each compresses the whole story into one fixed vector,
so the exact supporting fact competes with every irrelevant sentence.
Evaluation uses one shared module, src/metrics.py, on the locked test set:
accuracy, macro precision, macro recall, macro F1, ROC-AUC (one vs rest),
confusion matrix, parameter count and single-sample latency.

## 5. Results and benchmark

| Model | Params | Accuracy | Precision | Recall | Macro F1 | ROC-AUC | Latency (ms) |
|---|---|---|---|---|---|---|---|
| TextCNN | 151,238 | 0.3913 | 0.3949 | 0.3866 | 0.3873 | 0.7878 | 104.4 |
| LSTM | 102,086 | 0.4617 | 0.4649 | 0.4602 | 0.4614 | 0.8416 | 106.8 |
| BiLSTM | 201,670 | 0.4460 | 0.4437 | 0.4442 | 0.4431 | 0.8234 | 110.5 |
| Transformer | 75,910 | 0.3440 | 0.3440 | 0.3452 | 0.3413 | 0.7448 | 97.3 |

Best validation epochs: TextCNN 16, LSTM 12, BiLSTM 27, Transformer 22.
Source: experiments/lab3_baselines_table.csv, generated by the training
script; weights in saved_models/baselines/, details in
saved_models/weights_manifest.json.

| Model | Task 1 | Task 2 | Task 3 | Fall T1 to T3 |
|---|---|---|---|---|
| TextCNN | 0.569 | 0.344 | 0.261 | -0.308 |
| LSTM | 0.501 | 0.445 | 0.439 | -0.062 |
| BiLSTM | 0.477 | 0.430 | 0.431 | -0.046 |
| Transformer | 0.471 | 0.331 | 0.230 | -0.241 |

Figures in the PDF: learning curves (experiments/learning_curves.png),
per-task accuracy (experiments/per_task_accuracy.png) and confusion matrices
(experiments/confusion_matrices.png).

The LSTM is the best baseline overall (0.4617) and the most consistent across
tasks. The BiLSTM is the cautionary case: best validation accuracy (0.5200)
and the most parameters, yet second on test (0.4460), with training accuracy
reaching 0.680 while validation loss rose, a textbook overfitting signature
that best-checkpoint selection exists to contain. TextCNN starts strongest on
Task 1 (0.569, the best single-task score of any baseline) and collapses
fastest. The Transformer is last overall (0.3440) despite the fewest
parameters after the LSTM comparison and the lowest latency (97.3 ms); its
single attention block over a 360-token sequence cannot isolate the
supporting sentences. Latency is a narrow band (97 to 110 ms) for all four
and does not separate them; architecture does.

## 6. Gap analysis

Four measured failure modes, each tied to an artifact (full analysis in
docs/gap_analysis.md). First, the fixed-vector bottleneck: the two models
that compress hardest fall furthest as supporting facts grow (TextCNN
-0.308, Transformer -0.241 from Task 1 to Task 3), while the recurrent
models degrade least (LSTM -0.062, BiLSTM -0.046) but still end at 0.43 to
0.44 on Task 3. Second, the damage concentrates at the Task 1 to Task 2
step, where the answer must be chained across two sentences, an operation
none of the baselines performs deliberately. Third, it is not a class
problem: per-class recall (experiments/per_class_recall.csv) shows no
collapsed class; the weakest cells are the Transformer's office (0.243)
and garden (0.285). Fourth, capacity bought validation rather than test
accuracy (BiLSTM, Section 5), so the remedy is architectural, not more
parameters. The gap Lab 4 must close is therefore precise: beat 0.4617
overall by winning Tasks 2 and 3, where the best baseline scores only
0.445 and 0.439. The proposed design answers each point: external memory
slots keep the story as separate sentences (the mem_ids view already
produced by this pipeline), multi-hop attention performs the chaining,
positional encoding of memory sentences preserves fact order, and the same
splits, metrics and early stopping discipline keep the comparison fair.
Two engineering findings are recorded honestly: the Transformer's first
checkpoint could not be reloaded (Keras 3 Lambda deserialisation, and a
positional embedding that had never been trained or saved because it sat
outside the model graph); both defects were fixed and that model was
retrained, and three runs interrupted by VM restarts were recovered from
their verified best checkpoints, as recorded per model in
weights_manifest.json. All four final checkpoints reload with a default
load_model call and reproduce their recorded test accuracies exactly.

## 7. Conclusion and Lab 4

Lab 3 establishes the floor and the diagnosis. Four distinct baselines,
trained fairly on a leakage-free pipeline, reach at best 0.4617 on story
question answering, and their errors grow exactly where memory is needed:
multi-fact questions. Lab 4 builds the proposed multi-hop external memory
network on the identical test set and metrics, with an ablation study
(full model, without multi-hop, without external memory, without
positional encoding, without label smoothing) to prove which component
closes the gap measured here.

## References

1. Liang, Wang, Fang, Zhao and Zeng, "A brain-inspired memory transformation based differentiable neural computer for reasoning-based question answering", Frontiers in Artificial Intelligence, 2025, 8:1635932. doi:10.3389/frai.2025.1635932
2. Jia et al., "The AI Hippocampus: How Far are We From Human Memory?", Transactions on Machine Learning Research, Nov 2025. OpenReview Sk7pwmLuAY
3. Ferrand, Baronig, Unger and Legenstein, "Non-synaptic plasticity enables memory-dependent local learning", PLoS ONE, 2025, 20(3): e0313331. doi:10.1371/journal.pone.0313331
4. Wang, Ding, Cao, Tian, Wang, Tao and Guo, "Recursively Summarizing Enables Long-Term Dialogue Memory in Large Language Models", Neurocomputing, 2025, 639: 130193. doi:10.1016/j.neucom.2025.130193
5. Das et al., "Can Memory-Augmented Language Models Generalize on Reasoning-in-a-Haystack Tasks?", ICML 2025. arXiv:2503.07903
6. Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory", ICLR 2025. arXiv:2410.10813
7. Sukhbaatar, Szlam, Weston and Fergus, "End-to-End Memory Networks", NeurIPS 2015.
8. Graves, Wayne and Danihelka, "Neural Turing Machines", 2014. arXiv:1410.5401
9. Graves et al., "Hybrid computing using a neural network with dynamic external memory", Nature, 2016.
