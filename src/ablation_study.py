"""Module 5: Lab 4 ablation study, variants A to D of the design brief.

Same splits, seed 42, optimizer, batch 64 and early stopping as the full
model (src/train_proposed.py does the actual training, so the code path
is identical). One factor changes at a time:

  A  full proposed          nothing removed (reuses the Module 4 result)
  B  w/o multi-hop          1 hop instead of 3
  C  w/o residual + LN      plain u = u + o update (no LayerNorm)
  D  w/o label smoothing    standard crossentropy (smoothing 0)

Weights go to saved_models/ablations/, results to
experiments/lab4_ablation_table.csv, and the accuracy / Macro F1 deltas
against the full model are plotted to
experiments/lab4_ablation_deltas.png.

Run after train_proposed.py:   python src/ablation_study.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train_proposed import train_variant  # noqa: E402

ABLATIONS_DIR = ROOT / "saved_models" / "ablations"
EXP = ROOT / "experiments"

VARIANTS = [
    {
        "variant": "B", "change": "1 hop instead of 3 (no multi-hop)",
        "key": "ablation_b_1hop", "ckpt": "b_1hop_best.keras",
        "kwargs": {"num_hops": 1},
    },
    {
        "variant": "C", "change": "plain u = u + o (no residual LayerNorm)",
        "key": "ablation_c_no_layernorm", "ckpt": "c_no_layernorm_best.keras",
        "kwargs": {"use_layernorm": False},
    },
    {
        "variant": "D", "change": "no label smoothing (standard crossentropy)",
        "key": "ablation_d_no_label_smoothing",
        "ckpt": "d_no_label_smoothing_best.keras",
        "kwargs": {"label_smoothing": 0.0},
    },
]


def main(names=None):
    full = pd.read_csv(EXP / "lab4_proposed_table.csv").iloc[0].to_dict()
    rows = [{
        "variant": "A", "change": "full proposed (3 hops, residual + "
        "LayerNorm, label smoothing 0.1)",
        **{k: full[k] for k in (
            "params", "accuracy", "precision_macro", "recall_macro",
            "f1_macro", "roc_auc_ovr", "latency_ms_per_sample")},
    }]
    wanted = [v for v in VARIANTS if names is None or v["variant"] in names]
    for v in wanted:
        print(f"\n=== Ablation {v['variant']}: {v['change']} ===")
        row = train_variant(
            variant_key=v["key"],
            ckpt_dir=ABLATIONS_DIR,
            ckpt_name=v["ckpt"],
            prediction_name=v["key"],
            manifest_note=f"Lab 4 ablation {v['variant']}: {v['change']}.",
            **v["kwargs"],
        )
        rows.append({
            "variant": v["variant"], "change": v["change"],
            **{k: row[k] for k in (
                "params", "accuracy", "precision_macro", "recall_macro",
                "f1_macro", "roc_auc_ovr", "latency_ms_per_sample")},
        })

    table = pd.DataFrame(rows)
    base = table.loc[table["variant"] == "A"].iloc[0]
    table["delta_accuracy_vs_full"] = (
        table["accuracy"] - base["accuracy"]
    ).round(4)
    table["delta_f1_vs_full"] = (table["f1_macro"] - base["f1_macro"]).round(4)
    table.to_csv(EXP / "lab4_ablation_table.csv", index=False)
    print(table.to_string(index=False))

    ablated = table[table["variant"] != "A"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(ablated))
    width = 0.38
    ax.bar([i - width / 2 for i in x], ablated["delta_accuracy_vs_full"],
           width=width, label="Delta accuracy vs full")
    ax.bar([i + width / 2 for i in x], ablated["delta_f1_vs_full"],
           width=width, label="Delta Macro F1 vs full")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(list(x), [f"{v}: {c}" for v, c in zip(
        ablated["variant"], ablated["change"])], fontsize=8)
    ax.set_ylabel("Delta vs full proposed model (A)")
    ax.set_title("Lab 4 ablation: what each removed component costs")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / "lab4_ablation_deltas.png", dpi=150)
    plt.close(fig)
    print(f"Ablation table: {EXP / 'lab4_ablation_table.csv'}")
    print(f"Delta plot: {EXP / 'lab4_ablation_deltas.png'}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
