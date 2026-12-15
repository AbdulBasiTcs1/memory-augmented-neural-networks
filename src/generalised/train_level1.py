"""Level 1: retrain the proposed memory network with entity swapping.

Same architecture as Lab 4 (imported, not edited): 3 hops, residual +
LayerNorm, positional encodings, embedding dim 128 (more entities to represent). What changes is
only the data and the vocabulary:

  training data : original 27,000 train samples + 27,000 entity-
                  swapped copies (train pools + template rewrites)
  vocabulary    : base words + all train-pool entities (~200 words,
                  up from 40)
  answer classes: every train-pool place (the classifier can now say
                  "library", "university", "lt3", ...)

Known limit, measured honestly on E2: held-out entities are still
<unk> and held-out places are not in the classifier, so Level 1
cannot answer truly unseen words. That is what Level 2 fixes.

Run:  python -m src.generalised.train_level1
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.generalised.dataset import (  # noqa: E402
    augmented,
    build_word_vocab,
    encode_word_level,
    load_splits,
)
from src.generalised.entities import TRAIN_PLACES  # noqa: E402
from src.generalised.evaluate import (  # noqa: E402
    evaluate_all,
    print_results,
    save_results,
)
from src.proposed_model import build_memory_network  # noqa: E402

OUT_DIR = ROOT / "experiments" / "generalised"
BATCH_SIZE = 128
MAX_EPOCHS = 30
AUG_COPIES = 2        # 27k original + 54k swapped = 81k samples
EMBEDDING_DIM = 128   # more capacity than Lab 4's 64: 54 places and
                      # ~200 words to represent instead of 6 and 40


def main():
    tf.keras.utils.set_random_seed(42)
    train, val, test = load_splits()
    aug_train = augmented(train, copies=AUG_COPIES, seed=777)
    aug_val = augmented(val, copies=1, seed=778)
    full_train = train + aug_train
    full_val = val + aug_val
    print(f"train={len(full_train)} val={len(full_val)} test={len(test)}")

    vocab = build_word_vocab(full_train)
    class_map = {p: i for i, p in enumerate(sorted(TRAIN_PLACES))}
    id_to_class = {i: p for p, i in class_map.items()}
    print(f"vocab={len(vocab)} answer classes={len(class_map)}")

    x_mem, x_q, y = encode_word_level(full_train, vocab, class_map)
    v_mem, v_q, v_y = encode_word_level(full_val, vocab, class_map)

    model = build_memory_network(
        vocab_size=len(vocab), num_classes=len(class_map),
        embedding_dim=EMBEDDING_DIM,
        name="level1_entity_swapped_memory_network",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    start = time.time()
    history = model.fit(
        [x_mem, x_q], y,
        validation_data=([v_mem, v_q], v_y),
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=6,
                restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3,
                min_lr=1e-5),
        ],
        verbose=2,
    )
    train_seconds = time.time() - start
    epochs_run = len(history.history["loss"])
    print(f"trained {epochs_run} epochs in {train_seconds:.0f}s")

    def predict_fn(samples):
        mem, q, _ = encode_word_level(samples, vocab, class_map)
        probs = model.predict([mem, q], batch_size=256, verbose=0)
        return [id_to_class[i] for i in np.argmax(probs, axis=1)]

    results = evaluate_all(predict_fn, test)
    print_results("level1", results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUT_DIR / "level1_model.keras")
    (OUT_DIR / "level1_vocab.json").write_text(json.dumps(vocab, indent=1))
    (OUT_DIR / "level1_class_map.json").write_text(
        json.dumps(class_map, indent=1))
    save_results("level1", results, extra={
        "train_samples": len(full_train),
        "vocab_size": len(vocab),
        "answer_classes": len(class_map),
        "epochs_run": epochs_run,
        "train_seconds": round(train_seconds),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "augmented_copies": AUG_COPIES,
        "embedding_dim": EMBEDDING_DIM,
    })


if __name__ == "__main__":
    main()
