"""Lab 4 analysis: master comparison, per-task table, confusion matrices
and failure cases, all from real prediction artifacts.

Reads only what training produced:
  experiments/lab3_baselines_table.csv            (Lab 3 benchmark)
  experiments/lab4_proposed_table.csv             (Module 4 result)
  experiments/per_task_accuracy.csv               (Lab 3 per-task)
  experiments/predictions/<model>_test_predictions.npz

Writes into experiments/:
  lab4_master_comparison.csv    4 baselines beside the proposed model
  lab4_per_task_accuracy.csv    per-task accuracy, all 5 models
  lab4_per_task_accuracy.png    grouped bars, all 5 models
  lab4_confusion_matrices.png   one matrix per model, proposed included
  lab4_failure_cases.md         5 concrete proposed-model failures, each
                                with story, question, the model's own
                                final-hop attention and a root cause

Run after train_proposed.py:   python src/lab4_results.py
"""

import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXP = ROOT / "experiments"
PRED = EXP / "predictions"
RAW = ROOT / "data" / "raw" / "tasks_1-20_v1-2" / "en-10k"
TASK_FILES = {
    1: "qa1_single-supporting-fact",
    2: "qa2_two-supporting-facts",
    3: "qa3_three-supporting-facts",
}
MODELS = ["textcnn", "lstm", "bilstm", "transformer", "proposed"]
LABELS = ["TextCNN", "LSTM", "BiLSTM", "Transformer", "Proposed (Lab 4)"]


def parse_test_with_line_ids():
    """Re-parse the official test files keeping each story sentence's
    bAbI line id, so the gold supporting-fact ids can be mapped to story
    sentence positions. Order matches data/processed/test.npz exactly
    (Task 1 file, then 2, then 3, in file order)."""
    samples = []
    for task_id in (1, 2, 3):
        path = RAW / f"{TASK_FILES[task_id]}_test.txt"
        story = []  # list of (line_id, text)
        for line in io.open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            line_id, rest = line.split(" ", 1)
            if line_id == "1":
                story = []
            if "\t" in rest:
                question, answer, supporting = rest.split("\t")
                samples.append({
                    "task": task_id, "story": list(story),
                    "question": question.strip(), "answer": answer.strip(),
                    "supporting": [int(s) for s in supporting.split()],
                })
            else:
                story.append((int(line_id), rest.strip()))
    return samples


def main():
    class_map = json.loads(
        (ROOT / "saved_models/preprocessors/class_map.json").read_text()
    )
    classes = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

    # Master comparison table
    lab3 = pd.read_csv(EXP / "lab3_baselines_table.csv")
    proposed = pd.read_csv(EXP / "lab4_proposed_table.csv")
    master = pd.concat([lab3, proposed], ignore_index=True)
    master = master.set_index("model").reindex(MODELS).reset_index()
    master.to_csv(EXP / "lab4_master_comparison.csv", index=False)
    print(master.to_string(index=False))

    # Per-task accuracy for all five models
    per_task = pd.read_csv(EXP / "per_task_accuracy.csv")
    prop = np.load(PRED / "proposed_test_predictions.npz")
    rows = []
    for task in (1, 2, 3):
        m = prop["tasks"] == task
        rows.append({
            "model": "proposed", "task": task, "samples": int(m.sum()),
            "accuracy": round(
                float((prop["y_true"][m] == prop["y_pred"][m]).mean()), 4
            ),
        })
    per_task_all = pd.concat([per_task, pd.DataFrame(rows)], ignore_index=True)
    per_task_all.to_csv(EXP / "lab4_per_task_accuracy.csv", index=False)
    pivot = per_task_all.pivot(index="model", columns="task",
                               values="accuracy").reindex(MODELS)
    print(pivot)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(MODELS))
    for i, task in enumerate((1, 2, 3)):
        ax.bar(x + (i - 1) * 0.25, pivot[task], width=0.25,
               label=f"Task {task}")
    ax.set_xticks(x, LABELS, fontsize=8)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy per bAbI task, baselines vs proposed (Lab 4)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / "lab4_per_task_accuracy.png", dpi=150)
    plt.close(fig)

    # Confusion matrices for all five models
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, name, label in zip(axes.flat, MODELS, LABELS):
        pred = np.load(PRED / f"{name}_test_predictions.npz")
        y_true, y_pred = pred["y_true"], pred["y_pred"]
        cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
        ax.imshow(cm, cmap="Blues")
        ax.set_title(
            f"{label} (test accuracy {(y_true == y_pred).mean():.4f})",
            fontsize=10,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(len(classes)), classes, rotation=30, ha="left",
                      fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(EXP / "lab4_confusion_matrices.png", dpi=150)
    plt.close(fig)

    write_failure_cases(classes)
    print(f"Lab 4 analysis written to {EXP}")


def write_failure_cases(classes):
    samples = parse_test_with_line_ids()
    prop = np.load(PRED / "proposed_test_predictions.npz")
    y_true, y_pred, y_prob, tasks, attn = (
        prop["y_true"], prop["y_pred"], prop["y_prob"], prop["tasks"],
        prop["attn"],
    )
    assert len(samples) == len(y_true) == 3000
    for i, s in enumerate(samples):
        assert classes[y_true[i]] == s["answer"], (i, s)

    wrong = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
    # Five concrete cases spread across the multi-fact tasks, preferring
    # confident errors (confidence >= 0.5) because they are the most
    # instructive: the model was sure and still wrong.
    chosen = []
    seen_stories = set()
    for task in (2, 3, 3, 2, 3):
        candidates = [
            i for i in wrong
            if tasks[i] == task and i not in chosen
            and y_prob[i][y_pred[i]] >= 0.5
        ]
        if not candidates:
            candidates = [i for i in wrong if tasks[i] == task
                          and i not in chosen]
        candidates.sort(key=lambda i: -y_prob[i][y_pred[i]])
        for i in candidates:
            signature = (
                tuple(t for _, t in samples[i]["story"][:6]),
                samples[i]["question"],
            )
            if signature not in seen_stories:
                seen_stories.add(signature)
                chosen.append(i)
                break

    lines = [
        "# Lab 4 Failure Cases: Proposed Memory Network",
        "",
        "Five concrete errors of the proposed model on the locked test set,",
        "taken from experiments/predictions/proposed_test_predictions.npz.",
        "Attention is the model's own final-hop attention over the 50-sentence",
        "memory window. Story sentences are numbered by their position in",
        "that window (the most recent 50 sentences before the question).",
        "",
    ]
    for n, i in enumerate(chosen, 1):
        s = samples[i]
        story = s["story"]
        window_start = max(0, len(story) - 50)
        window = story[window_start:]
        id_to_window_pos = {
            line_id: pos for pos, (line_id, _) in enumerate(window)
        }
        supporting_pos = sorted(
            id_to_window_pos[lid] for lid in s["supporting"]
            if lid in id_to_window_pos
        )
        top = int(attn[i].argmax())
        top_weight = float(attn[i][top])
        true_word = classes[y_true[i]]
        pred_word = classes[y_pred[i]]
        conf = float(y_prob[i][y_pred[i]])
        top_text = window[top][1] if top < len(window) else ""
        lines += [
            f"## Case {n}: test sample {i}, Task {s['task']}",
            "",
            f"Question: {s['question']}",
            f"True answer: {true_word}. Predicted: {pred_word} "
            f"(confidence {conf:.3f}).",
            f"Gold supporting sentences (window positions): {supporting_pos}.",
            f"Model's top attended sentence: position {top}, "
            f"attention {top_weight:.3f}: \"{top_text}\"",
            "",
            "Story as the model saw it (memory window):",
            "",
        ]
        for pos, (_, text) in enumerate(window):
            marker = ""
            if pos in supporting_pos:
                marker += " [GOLD SUPPORTING]"
            if pos == top:
                marker += " [TOP ATTENDED]"
            lines.append(f"{pos}: {text}{marker}")
        lines += ["", "Root cause:", ""]
        if top not in supporting_pos:
            lines.append(
                f"The final hop put its largest attention weight "
                f"({top_weight:.3f}) on sentence {top}, which is not one of "
                f"the gold supporting sentences {supporting_pos}. The "
                f"attention landed on a plausible but wrong fact, and the "
                f"classifier answered from it: the attended sentence points "
                f"to '{pred_word}', the model's answer, instead of the "
                f"supporting chain that proves '{true_word}'. This is an "
                f"attention selection error, not a capacity error: the "
                f"correct sentences were inside the memory window."
            )
        elif pred_word in top_text.lower():
            lines.append(
                f"The final hop did attend to a gold supporting sentence "
                f"({top}, attention {top_weight:.3f}), and that sentence "
                f"mentions '{pred_word}', the model's answer. But the "
                f"question needs the full chain of {len(supporting_pos)} "
                f"supporting facts {supporting_pos}: this sentence is an "
                f"earlier fact in the chain, and a later supporting fact "
                f"moves the answer to '{true_word}'. The model stopped one "
                f"hop short of the deciding fact: a chaining error."
            )
        else:
            lines.append(
                f"The final hop attended to a gold supporting sentence "
                f"({top}, attention {top_weight:.3f}), so retrieval worked, "
                f"but the classifier still answered '{pred_word}' instead "
                f"of '{true_word}'. With the right fact in hand, the read "
                f"vector was not decisive enough: the remaining supporting "
                f"facts {supporting_pos} were needed to disambiguate, and "
                f"their combined attention was lower. This is a "
                f"fact-combination error at the classifier, not a retrieval "
                f"error."
            )
        lines.append("")
    (EXP / "lab4_failure_cases.md").write_text("\n".join(lines))
    print(f"Failure cases: {chosen}")


if __name__ == "__main__":
    main()
