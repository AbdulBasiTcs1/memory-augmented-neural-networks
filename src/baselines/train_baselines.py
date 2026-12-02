"""Module 2 runner: train all 4 baselines under identical conditions.

Same locked splits (produced by src/data_pipeline.py), same optimizer, same
early stopping and best-checkpoint rule for every model. Best weights go to
saved_models/baselines/<name>_best.keras and every model is recorded in
saved_models/weights_manifest.json with parameters, file size and the epoch
its best validation score came from. Test metrics are written to
experiments/lab3_baselines_table.csv through the shared src/metrics.py.

Run after data_pipeline.py:   python src/baselines/train_baselines.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines.models import BUILDERS  # noqa: E402
from src.metrics import compute_metrics, count_params, measure_latency_ms  # noqa: E402

SEED = 42
# Batch 64 for all four models equally: this VM is CPU-only, and 64 keeps the
# four runs identical to each other while roughly halving wall-clock time
# versus 32. Architectures, data, optimizer and stopping rule are unchanged.
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5
PROCESSED = ROOT / "data" / "processed"
PREP = ROOT / "saved_models" / "preprocessors"
BASELINES_DIR = ROOT / "saved_models" / "baselines"
MANIFEST = ROOT / "saved_models" / "weights_manifest.json"
HISTORY_DIR = ROOT / "experiments" / "histories"
PREDICTION_DIR = ROOT / "experiments" / "predictions"


def load_split(name):
    data = np.load(PROCESSED / f"{name}.npz")
    return data["seq_ids"], data["labels"]


def main(names=None):
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    vocab = json.loads((PREP / "vocab.json").read_text())
    class_map = json.loads((PREP / "class_map.json").read_text())
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")
    test_tasks = np.load(PROCESSED / "test.npz")["tasks"]
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {"models": {}}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        manifest.setdefault("models", {})

    # Keep rows from earlier runs of the other models, so training the models
    # one at a time still produces one complete benchmark table at the end.
    rows = []
    table_path = ROOT / "experiments" / "lab3_baselines_table.csv"
    if table_path.exists():
        import pandas as pd

        existing = pd.read_csv(table_path)
        if "model" in existing.columns and len(existing) and existing[
            "model"
        ].notna().all():
            rows = existing.to_dict("records")
    for name in names or list(BUILDERS):
        print(f"\n=== Training baseline: {name} ===")
        model = BUILDERS[name](
            vocab_size=len(vocab), num_classes=len(class_map)
        )
        model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        ckpt = BASELINES_DIR / f"{name}_best.keras"
        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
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
        (HISTORY_DIR / f"{name}_history.json").write_text(
            json.dumps(
                {k: [float(v) for v in vals] for k, vals in history.history.items()},
                indent=1,
            )
        )

        # safe_mode=False: the Transformer baseline contains Lambda layers,
        # which Keras 3 refuses to deserialize in safe mode. The checkpoint
        # is this project's own artifact, produced by the fit() above.
        best = keras.models.load_model(ckpt, safe_mode=False)
        probs = best.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
        preds = probs.argmax(axis=1)
        np.savez_compressed(
            PREDICTION_DIR / f"{name}_test_predictions.npz",
            y_true=y_test, y_pred=preds, y_prob=probs, tasks=test_tasks,
        )
        metrics = compute_metrics(
            y_test, preds, y_prob=probs, num_classes=len(class_map)
        )
        latency = measure_latency_ms(
            lambda s: best.predict(s[None, :], verbose=0), x_test[0], repeats=20
        )
        params = count_params(best)
        size_mb = ckpt.stat().st_size / (1024 * 1024)

        manifest["models"][f"baseline_{name}"] = {
            "file": f"baselines/{ckpt.name}",
            "framework": "tensorflow-keras",
            "params": params,
            "size_mb": round(size_mb, 3),
            "best_val_epoch": best_epoch,
            "test_accuracy": round(metrics["accuracy"], 4),
        }
        row = {
            "model": name, "params": params,
            "accuracy": round(metrics["accuracy"], 4),
            "precision_macro": round(metrics["precision_macro"], 4),
            "recall_macro": round(metrics["recall_macro"], 4),
            "f1_macro": round(metrics["f1_macro"], 4),
            "roc_auc_ovr": metrics.get("roc_auc_ovr"),
            "latency_ms_per_sample": round(latency, 3),
        }
        rows = [r for r in rows if r["model"] != name] + [row]
        rows.sort(key=lambda r: list(BUILDERS).index(r["model"]))
        print(name, row)

        # Persist after every model, so a long CPU run never loses a
        # finished model's manifest entry or benchmark row.
        MANIFEST.write_text(json.dumps(manifest, indent=1))
        import pandas as pd

        pd.DataFrame(rows).to_csv(table_path, index=False)

    print(f"\nBenchmark table: {table_path}")
    print(f"Manifest updated: {MANIFEST}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
