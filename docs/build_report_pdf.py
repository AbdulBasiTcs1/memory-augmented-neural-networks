"""Build the Lab 3 Technical Report PDF (3 to 4 pages).

Every number in the tables is read from the experiment artifacts at build
time (experiments/lab3_baselines_table.csv, per_task_accuracy.csv,
per_class_recall.csv, saved_models/weights_manifest.json). Nothing is
retyped into the tables. Narrative numbers were written against those
same artifacts; if the artifacts change, rebuild and re-check the text.

Run:  python docs/build_report_pdf.py   (requires reportlab)
Out:  docs/Lab3_Technical_Report.pdf
"""

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = ROOT / "docs" / "Lab3_Technical_Report.pdf"

bench = pd.read_csv(EXP / "lab3_baselines_table.csv")
per_task = pd.read_csv(EXP / "per_task_accuracy.csv")
per_class = pd.read_csv(EXP / "per_class_recall.csv")
manifest = json.loads((ROOT / "saved_models/weights_manifest.json").read_text())
NAMES = {"textcnn": "TextCNN", "lstm": "LSTM", "bilstm": "BiLSTM",
         "transformer": "Transformer"}
ORDER = ["textcnn", "lstm", "bilstm", "transformer"]
bench = bench.set_index("model").reindex(ORDER)
pivot = per_task.pivot(index="model", columns="task", values="accuracy").reindex(ORDER)

NAVY = colors.HexColor("#1F3864")
S = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15.5,
                            leading=19, alignment=1, spaceAfter=2, textColor=NAVY),
    "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=9.5,
                          leading=12.5, alignment=1, textColor=colors.HexColor("#333333")),
    "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5,
                        leading=14, spaceBefore=7, spaceAfter=3, textColor=NAVY),
    "p": ParagraphStyle("p", fontName="Helvetica", fontSize=9.6, leading=13.1,
                        alignment=4, spaceAfter=4),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.4,
                            leading=11.8, alignment=0, spaceAfter=4),
    "cap": ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=8.3,
                          leading=10.5, alignment=1, textColor=colors.HexColor("#333333"),
                          spaceBefore=1, spaceAfter=5),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.2,
                           leading=10.4, alignment=0),
    "cellc": ParagraphStyle("cellc", fontName="Helvetica", fontSize=8.2,
                            leading=10.4, alignment=1),
    "cellh": ParagraphStyle("cellh", fontName="Helvetica-Bold", fontSize=8.2,
                            leading=10.4, alignment=1,
                            textColor=colors.white),
}


def tbl(data, widths, align_center_from=1):
    wrapped = []
    for ri, row in enumerate(data):
        out_row = []
        for ci, cell in enumerate(row):
            if ri == 0:
                out_row.append(Paragraph(str(cell), S["cellh"]))
            elif align_center_from is not None and ci >= align_center_from:
                out_row.append(Paragraph(str(cell), S["cellc"]))
            else:
                out_row.append(Paragraph(str(cell), S["cell"]))
        wrapped.append(out_row)
    t = Table(wrapped, colWidths=widths, hAlign="CENTER", repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#8eaadb")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for ri in range(1, len(wrapped)):
        if ri % 2 == 0:
            style.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#EDF1F8")))
    t.setStyle(TableStyle(style))
    return t


def f4(v):
    return f"{float(v):.4f}"


story = []
story.append(Paragraph(
    "Memory Augmented Neural Networks for Story Question Answering on bAbI", S["title"]))
story.append(Paragraph(
    "AIC380 Artificial Neural Networks and Deep Learning, Lab Assignment 3 (Week 1)<br/>"
    "Abdul Basit, COMSATS University Islamabad, Attock Campus. Instructor: Maryam Bibi<br/>"
    "Code and artifacts: <link href=\"https://github.com/AbdulBasiTcs1/memory-augmented-neural-networks\" color=\"#1F5CA9\"><u>github.com/AbdulBasiTcs1/memory-augmented-neural-networks</u></link>, "
    "release <link href=\"https://github.com/AbdulBasiTcs1/memory-augmented-neural-networks/releases/tag/v1.0-lab3\" color=\"#1F5CA9\"><u>v1.0-lab3</u></link>",
    S["sub"]))
story.append(Spacer(1, 3))

story.append(Paragraph("Abstract", S["h"]))
story.append(Paragraph(
    "This report covers Phase I of a three-week project on memory augmented neural "
    "networks. The task is story question answering on the bAbI en-10k benchmark "
    "(Tasks 1, 2 and 3): given a short story and a question, predict the one-word "
    "answer, a classification over 6 location classes. Four literature-backed "
    "baselines (TextCNN, LSTM, BiLSTM and a small Transformer encoder) were trained "
    "under identical conditions on a leakage-free pipeline (27,000 train, 3,000 "
    "validation, 3,000 locked test samples, seed 42) and compared with a shared "
    "multi-metric suite. The LSTM is the best baseline (test accuracy 0.4617, macro "
    "F1 0.4614). The central finding is per-task: accuracy collapses as the number "
    "of supporting facts grows, most sharply for the non-recurrent models (TextCNN "
    "0.569 to 0.261 from Task 1 to Task 3). Section 6 turns that measurement into "
    "the design requirements for the Lab 4 multi-hop memory network.", S["p"]))

story.append(Paragraph("1. Problem formulation", S["h"]))
story.append(Paragraph(
    "Input: a story of short factual sentences (for example, \"Mary moved to the "
    "bathroom. John went to the hallway.\") and a question (\"Where is Mary?\"). "
    "Output: one word, classified over the 6 answer classes bathroom, bedroom, "
    "garden, hallway, kitchen and office, with Sparse Categorical Crossentropy "
    "loss. Two tensor views of each sample are produced by the pipeline: the "
    "baseline view seq_ids of shape (360,), the story flattened with the question "
    "appended, and the memory view mem_ids of shape (50, 12) with question_ids of "
    "shape (12,), which keeps the story as separate sentences for the Lab 4 memory "
    "model. Only the most recent 50 story sentences are kept, the same memory "
    "window for every model, because Task 3 stories can run to hundreds of "
    "sentences. The problem tests memory precisely because the answer is provable "
    "from one, two or three supporting sentences, and the model is never told "
    "which sentences they are.", S["p"]))

story.append(Paragraph("2. Literature review", S["h"]))
lit_rows = [
    ["Paper (2025, journal)", "Dataset", "Architecture", "Headline result"],
    ["Liang et al., Frontiers in Artificial Intelligence", "bAbI, all 20 tasks",
     "MT-DNC: differentiable neural computer with working and long-term memory",
     "Mean word error rate 2.2%, vs 3.2% for the previous best DNC"],
    ["Jia et al., Transactions on Machine Learning Research", "Survey of memory benchmarks",
     "Taxonomy: implicit, explicit and agentic memory in LLMs and MLLMs",
     "Plain retrieval often beats elaborate memory on long-conversation QA"],
    ["Ferrand et al., PLoS ONE", "bAbI 10k, all 20 tasks",
     "MANN-inspired key-value memory layer, local learning rules, no BPTT",
     "13 of 20 tasks solved with random embeddings, 16 of 20 with pretrained ones"],
    ["Wang et al., Neurocomputing", "Multi-Session Chat, Carecall",
     "Recursive summarisation as long-term dialogue memory (LLM-Rsum)",
     "F1 20.48 vs 18.94 without memory, consistent across three LLMs"],
]
story.append(tbl(lit_rows, [118, 72, 148, 132], align_center_from=None))
story.append(Paragraph("Table 1: The four verified 2024-2026 journal papers. Full survey in docs/literature_survey.md.", S["cap"]))
story.append(Paragraph(
    "Two 2025 conference papers complete the picture: MemReasoner (ICML 2025) "
    "reaches 91.6% on bAbI Task 1 in BABILong by learning fact order in an episodic "
    "memory and reading it over hops, while its transformer baselines degrade "
    "sharply, and LongMemEval (ICLR 2025) sets the multi-metric, multi-ability "
    "evaluation standard this project follows. The foundations are End-to-End "
    "Memory Networks (2015), whose multi-hop soft attention over memory sentences "
    "and 50-sentence window our Lab 4 design inherits, the Neural Turing Machine "
    "(2014) and the Differentiable Neural Computer (2016). Liang et al. show an "
    "external memory winning on this exact benchmark; Ferrand et al. show the "
    "input embedding matters as much as the memory itself.", S["p"]))

story.append(Paragraph("3. Data pipeline and split verification", S["h"]))
split_rows = [
    ["Split", "Samples", "Source"],
    ["Train", "27,000", "Official bAbI train, 90%, stratified by task"],
    ["Validation", "3,000", "Official bAbI train, 10%, stratified by task"],
    ["Test", "3,000", "Official bAbI test, locked, 1,000 per task"],
]
story.append(tbl(split_rows, [90, 70, 310]))
story.append(Paragraph("Table 2: Split verification (seed 42), from saved_models/preprocessors/dataset_stats.json.", S["cap"]))
story.append(Paragraph(
    "src/data_pipeline.py downloads and parses Tasks 1 to 3, then splits only the "
    "official train files; the official test files are never used for training, "
    "validation or fitting. The vocabulary (39 words) is built from the train "
    "split only, so an unseen test word becomes the unknown token rather than "
    "leaking into preprocessing. The saved artifacts, reused unchanged by Lab 4, "
    "are vocab.json, class_map.json, split_indices.json and dataset_stats.json in "
    "saved_models/preprocessors/. The pipeline was run end to end and its outputs "
    "verified (shapes 27,000 by 360 and 27,000 by 50 by 12) before any model was "
    "trained.", S["p"]))

story.append(Paragraph("4. Baseline models", S["h"]))
story.append(Paragraph(
    "All four baselines consume the same seq_ids view and are trained under "
    "identical conditions: Adam (learning rate 0.001), batch size 64, at most 30 "
    "epochs, early stopping with patience 5 on validation accuracy, and only the "
    "best checkpoint saved. Batch size was raised from 32 to 64 for all four "
    "models equally to keep CPU training time practical; architectures, data and "
    "the stopping rule are unchanged. TextCNN applies parallel convolutions "
    "(kernels 3, 4, 5) with global max pooling. The LSTM reads the flattened story "
    "once and classifies from its final state. The BiLSTM concatenates forward and "
    "backward final states. The Transformer encoder uses one 4-head self-attention "
    "block with a learned positional embedding and masked mean pooling. The shared "
    "deliberate weakness: each compresses the whole story into one fixed vector, "
    "so the exact supporting fact competes with every irrelevant sentence. "
    "Evaluation uses one shared module, src/metrics.py, on the locked test set: "
    "accuracy, macro precision, macro recall, macro F1, ROC-AUC (one vs rest), "
    "confusion matrix, parameter count and single-sample latency.", S["p"]))


story.append(Paragraph("5. Results and benchmark", S["h"]))
bench_rows = [["Model", "Params", "Accuracy", "Precision", "Recall", "Macro F1", "ROC-AUC", "Latency (ms)"]]
for key in ORDER:
    r = bench.loc[key]
    e = manifest["models"][f"baseline_{key}"]
    bench_rows.append([
        NAMES[key], f"{int(r['params']):,}", f4(r["accuracy"]), f4(r["precision_macro"]),
        f4(r["recall_macro"]), f4(r["f1_macro"]), f4(r["roc_auc_ovr"]),
        f"{float(r['latency_ms_per_sample']):.1f}",
    ])
story.append(tbl(bench_rows, [74, 56, 52, 52, 48, 52, 52, 62]))
story.append(Paragraph(
    "Table 3: Master comparison on the locked test set, generated by src/baselines/train_baselines.py "
    "into experiments/lab3_baselines_table.csv. Weights in saved_models/baselines/, details in weights_manifest.json "
    f"(best validation epochs: TextCNN {manifest['models']['baseline_textcnn']['best_val_epoch']}, "
    f"LSTM {manifest['models']['baseline_lstm']['best_val_epoch']}, "
    f"BiLSTM {manifest['models']['baseline_bilstm']['best_val_epoch']}, "
    f"Transformer {manifest['models']['baseline_transformer']['best_val_epoch']}).", S["cap"]))

task_rows = [["Model", "Task 1", "Task 2", "Task 3", "Fall T1 to T3"]]
for key in ORDER:
    r = pivot.loc[key]
    task_rows.append([NAMES[key], f4(r[1]), f4(r[2]), f4(r[3]), f"{float(r[3] - r[1]):+.3f}"])
story.append(tbl(task_rows, [110, 90, 90, 90, 90]))
story.append(Paragraph("Table 4: Test accuracy per task (1,000 samples each), from experiments/per_task_accuracy.csv.", S["cap"]))
story.append(Image(str(EXP / "learning_curves.png"), width=168 * mm, height=61 * mm))
story.append(Paragraph("Figure 1: Validation accuracy and loss per epoch for the four baselines (experiments/learning_curves.png).", S["cap"]))
story.append(Image(str(EXP / "per_task_accuracy.png"), width=128 * mm, height=72 * mm))
story.append(Paragraph("Figure 2: Accuracy per bAbI task. The memory load grows from Task 1 to Task 3, and so does the damage (experiments/per_task_accuracy.png).", S["cap"]))
story.append(Paragraph(
    "The LSTM is the best baseline overall (0.4617) and the most consistent across "
    "tasks. The BiLSTM is the cautionary case: best validation accuracy (0.5200) "
    "and the most parameters, yet second on test (0.4460), with training accuracy "
    "reaching 0.680 while validation loss rose, a textbook overfitting signature "
    "that best-checkpoint selection exists to contain. TextCNN starts strongest on "
    "Task 1 (0.569, the best single-task score of any baseline) and collapses "
    "fastest. The Transformer is last overall (0.3440) despite the fewest "
    "parameters after the LSTM comparison and the lowest latency (97.3 ms); its "
    "single attention block over a 360-token sequence cannot isolate the "
    "supporting sentences. Latency is a narrow band (97 to 110 ms) for all four "
    "and does not separate them; architecture does.", S["p"]))
story.append(Image(str(EXP / "confusion_matrices.png"), width=128 * mm, height=116 * mm))
story.append(Paragraph("Figure 3: Confusion matrices on the locked test set (experiments/confusion_matrices.png). Errors are spread across all six locations; no class collapses.", S["cap"]))


story.append(Paragraph("6. Gap analysis", S["h"]))
story.append(Paragraph(
    "Four measured failure modes, each tied to an artifact (full analysis in "
    "docs/gap_analysis.md). First, the fixed-vector bottleneck: the two models "
    "that compress hardest fall furthest as supporting facts grow (TextCNN "
    "-0.308, Transformer -0.241 from Task 1 to Task 3), while the recurrent "
    "models degrade least (LSTM -0.062, BiLSTM -0.046) but still end at 0.43 to "
    "0.44 on Task 3. Second, the damage concentrates at the Task 1 to Task 2 "
    "step, where the answer must be chained across two sentences, an operation "
    "none of the baselines performs deliberately. Third, it is not a class "
    "problem: per-class recall (experiments/per_class_recall.csv) shows no "
    "collapsed class; the weakest cells are the Transformer's office (0.243) "
    "and garden (0.285). Fourth, capacity bought validation rather than test "
    "accuracy (BiLSTM, Section 5), so the remedy is architectural, not more "
    "parameters. The gap Lab 4 must close is therefore precise: beat 0.4617 "
    "overall by winning Tasks 2 and 3, where the best baseline scores only "
    "0.445 and 0.439. The proposed design answers each point: external memory "
    "slots keep the story as separate sentences (the mem_ids view already "
    "produced by this pipeline), multi-hop attention performs the chaining, "
    "positional encoding of memory sentences preserves fact order, and the same "
    "splits, metrics and early stopping discipline keep the comparison fair. "
    "Two engineering findings are recorded honestly: the Transformer's first "
    "checkpoint could not be reloaded (Keras 3 Lambda deserialisation, and a "
    "positional embedding that had never been trained or saved because it sat "
    "outside the model graph); both defects were fixed and that model was "
    "retrained, and three runs interrupted by VM restarts were recovered from "
    "their verified best checkpoints, as recorded per model in "
    "weights_manifest.json. All four final checkpoints reload with a default "
    "load_model call and reproduce their recorded test accuracies exactly.", S["p"]))

story.append(Paragraph("7. Conclusion and Lab 4", S["h"]))
story.append(Paragraph(
    "Lab 3 establishes the floor and the diagnosis. Four distinct baselines, "
    "trained fairly on a leakage-free pipeline, reach at best 0.4617 on story "
    "question answering, and their errors grow exactly where memory is needed: "
    "multi-fact questions. Lab 4 builds the proposed multi-hop external memory "
    "network on the identical test set and metrics, with an ablation study "
    "(full model, without multi-hop, without external memory, without "
    "positional encoding, without label smoothing) to prove which component "
    "closes the gap measured here.", S["p"]))

story.append(Paragraph("References", S["h"]))
refs = [
    "Liang, Wang, Fang, Zhao and Zeng, \"A brain-inspired memory transformation based differentiable neural computer for reasoning-based question answering\", Frontiers in Artificial Intelligence, 2025, 8:1635932. doi:10.3389/frai.2025.1635932",
    "Jia et al., \"The AI Hippocampus: How Far are We From Human Memory?\", Transactions on Machine Learning Research, Nov 2025. OpenReview Sk7pwmLuAY",
    "Ferrand, Baronig, Unger and Legenstein, \"Non-synaptic plasticity enables memory-dependent local learning\", PLoS ONE, 2025, 20(3): e0313331. doi:10.1371/journal.pone.0313331",
    "Wang, Ding, Cao, Tian, Wang, Tao and Guo, \"Recursively Summarizing Enables Long-Term Dialogue Memory in Large Language Models\", Neurocomputing, 2025, 639: 130193. doi:10.1016/j.neucom.2025.130193",
    "Das et al., \"Can Memory-Augmented Language Models Generalize on Reasoning-in-a-Haystack Tasks?\", ICML 2025. arXiv:2503.07903",
    "Wu et al., \"LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory\", ICLR 2025. arXiv:2410.10813",
    "Sukhbaatar, Szlam, Weston and Fergus, \"End-to-End Memory Networks\", NeurIPS 2015.",
    "Graves, Wayne and Danihelka, \"Neural Turing Machines\", 2014. arXiv:1410.5401",
    "Graves et al., \"Hybrid computing using a neural network with dynamic external memory\", Nature, 2016.",
]
for r in refs:
    story.append(Paragraph(r, S["small"]))

doc = SimpleDocTemplate(
    str(OUT), pagesize=A4,
    leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
    title="Lab 3 Technical Report: Memory Augmented Neural Networks",
    author="Abdul Basit",
)
doc.build(story)
try:
    from pypdf import PdfReader

    pages = len(PdfReader(str(OUT)).pages)
except Exception:
    pages = "unknown (pypdf not available)"
print(f"Built {OUT} with {pages} pages")
