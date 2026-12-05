"""Module 4 (runner): train the proposed multi-hop memory network.

Same locked splits, seed, optimizer, batch size, early stopping and
best-checkpoint rule as the Lab 3 baselines, so the comparison stays fair.
The full model is compiled with label smoothing 0.1 (the brief's training
enhancement). One implementation note: TensorFlow 2.19's
SparseCategoricalCrossentropy has no label_smoothing argument, so the
smoothing is applied through one-hot targets with
CategoricalCrossentropy(label_smoothing=...), which is the identical
smoothed loss. Ablation variant D uses the same path with smoothing 0.

Best weights go to saved_models/proposed/proposed_best.keras, the model
is recorded in saved_models/weights_manifest.json, and test metrics are
computed through the shared src/metrics.py on the locked test set. The
evaluation always runs on the checkpoint reloaded with a plain
keras.models.load_model call, and the script asserts that a second plain
reload reproduces the recorded test accuracy exactly.

Run after data_pipeline.py:   python src/train_proposed.py
src/ablation_study.py reuses train_variant() from this module.
"""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics, count_params, measure_latency_ms  # noqa: E402
from src.proposed_model import build_memory_network, final_hop_attention  # noqa: E402

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5
PROCESSED = ROOT / "data" / "processed"
PREP = ROOT / "saved_models" / "preprocessors"
PROPOSED_DIR = ROOT / "saved_models" / "proposed"
MANIFEST = ROOT / "saved_models" / "weights_manifest.json"
HISTORY_DIR = ROOT / "experiments" / "histories"
PREDICTION_DIR = ROOT / "experiments" / "predictions"


def load_mem_split(name):
    data = np.load(PROCESSED / f"{name}.npz")
    return data["mem_ids"], data["question_ids"], data["labels"], data["tasks"]


def load_all_splits():
    return {name: load_mem_split(name) for name in ("train", "val", "test")}


def update_manifest(key, entry):
    manifest = {"models": {}}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        manifest.setdefault("models", {})
    manifest["models"][key] = entry
    MANIFEST.write_text(json.dumps(manifest, indent=1))


def evaluate_checkpoint(ckpt_path, splits, num_classes, prediction_name):
    """Evaluate a saved checkpoint on the locked test set. The checkpoint
    is loaded with a plain load_model call (no safe_mode override, no
    custom objects argument): the registered layers in
    src/proposed_model.py are what make that work."""
    x_mem, x_q, y_test, test_tasks = splits["test"]
    best = keras.models.load_model(ckpt_path)
    probs = best.predict([x_mem, x_q], batch_size=BATCH_SIZE, verbose=0)
    preds = probs.argmax(axis=1)
    attn = final_hop_attention(best, x_mem, x_q)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PREDICTION_DIR / f"{prediction_name}_test_predictions.npz",
        y_true=y_test, y_pred=preds, y_prob=probs, tasks=test_tasks, attn=attn,
    )
    metrics = compute_metrics(y_test, preds, y_prob=probs,
                              num_classes=num_classes)
    latency = measure_latency_ms(
        lambda s: best.predict([s[0][None, :], s[1][None, :]], verbose=0),
        (x_mem[0], x_q[0]),
        repeats=20,
    )
    return best, metrics, latency, preds


def train_variant(variant_key, ckpt_dir, ckpt_name, prediction_name,
                  num_hops=3, use_layernorm=True, label_smoothing=0.1,
                  manifest_note=None):
    """Train one proposed-model variant under the shared Lab 4 rules and
    return its benchmark row. Used for the full model here and for the
    ablation variants in src/ablation_study.py."""
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    vocab = json.loads((PREP / "vocab.json").read_text())
    class_map = json.loads((PREP / "class_map.json").read_text())
    num_classes = len(class_map)
    splits = load_all_splits()
    x_mem_tr, x_q_tr, y_train, _ = splits["train"]
    x_mem_val, x_q_val, y_val, _ = splits["val"]
    y_train_oh = keras.utils.to_categorical(y_train, num_classes)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes)

    model = build_memory_network(
        vocab_size=len(vocab), num_classes=num_classes,
        num_hops=num_hops, use_layernorm=use_layernorm,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss=keras.losses.CategoricalCrossentropy(
            label_smoothing=label_smoothing
        ),
        metrics=["accuracy"],
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / ckpt_name
    history = model.fit(
        [x_mem_tr, x_q_tr],
        y_train_oh,
        validation_data=([x_mem_val, x_q_val], y_val_oh),
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=PATIENCE,
                restore_best_weights=True,
            ),
            keras.callbacks.ModelCheckpoint(
                ckpt, monitor="val_accuracy", save_best_only=True
            ),
        ],
        verbose=2,
    )
    best_epoch = int(np.argmax(history.history["val_accuracy"])) + 1
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    (HISTORY_DIR / f"{prediction_name}_history.json").write_text(
        json.dumps(
            {k: [float(v) for v in vals]
             for k, vals in history.history.items()},
            indent=1,
        )
    )

    best, metrics, latency, preds = evaluate_checkpoint(
        ckpt, splits, num_classes, prediction_name
    )
    # Reproducibility check: a second plain reload must reproduce the
    # recorded test predictions (and therefore the accuracy) exactly.
    again = keras.models.load_model(ckpt)
    preds_again = again.predict(
        [splits["test"][0], splits["test"][1]],
        batch_size=BATCH_SIZE, verbose=0,
    ).argmax(axis=1)
    assert np.array_equal(preds, preds_again), (
        f"{variant_key}: reloaded checkpoint does not reproduce predictions"
    )

    params = count_params(best)
    size_mb = ckpt.stat().st_size / (1024 * 1024)
    entry = {
        "file": f"{ckpt_dir.relative_to(ROOT / 'saved_models')}/{ckpt.name}",
        "framework": "tensorflow-keras",
        "params": params,
        "size_mb": round(size_mb, 3),
        "best_val_epoch": best_epoch,
        "test_accuracy": round(metrics["accuracy"], 4),
        "note": (
            "Reloading requires importing src.proposed_model so the "
            "registered custom layers are available; the checkpoint then "
            "loads with a plain load_model call and reproduces its "
            "recorded test accuracy exactly (asserted in training)."
        ),
    }
    if manifest_note:
        entry["note"] = manifest_note + " " + entry["note"]
    update_manifest(variant_key, entry)

    row = {
        "model": prediction_name, "params": params,
        "accuracy": round(metrics["accuracy"], 4),
        "precision_macro": round(metrics["precision_macro"], 4),
        "recall_macro": round(metrics["recall_macro"], 4),
        "f1_macro": round(metrics["f1_macro"], 4),
        "roc_auc_ovr": metrics.get("roc_auc_ovr"),
        "latency_ms_per_sample": round(latency, 3),
    }
    print(variant_key, row)
    return row


def main():
    row = train_variant(
        variant_key="proposed",
        ckpt_dir=PROPOSED_DIR,
        ckpt_name="proposed_best.keras",
        prediction_name="proposed",
        manifest_note="Lab 4 proposed multi-hop memory network (3 hops, "
                      "residual + LayerNorm, label smoothing 0.1).",
    )
    import pandas as pd

    table_path = ROOT / "experiments" / "lab4_proposed_table.csv"
    pd.DataFrame([row]).to_csv(table_path, index=False)
    print(f"\nProposed model table: {table_path}")
    print(f"Manifest updated: {MANIFEST}")


if __name__ == "__main__":
    main()
