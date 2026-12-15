"""Shared trainer for Level 2 (BPE + copy) and Level 3 (+ pretrained
embeddings). The only difference between the two levels is how the
subword embedding layer is initialised, so the comparison is clean.

Training data is identical to Level 1: original 27,000 train samples
+ 27,000 entity-swapped copies. BPE merges are learned from that
corpus only; held-out entities are segmented at test time.

Run Level 2:  python -m src.generalised.train_copy --level 2
Run Level 3:  python -m src.generalised.train_copy --level 3
"""

import argparse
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

from src.generalised.bpe import BPETokenizer  # noqa: E402
from src.generalised.copy_model import (  # noqa: E402
    EMBEDDING_DIM,
    CopyBatchEncoder,
    answer_mask_loss,
    build_copy_network,
)
from src.generalised.dataset import augmented, load_splits  # noqa: E402
from src.generalised.entities import tokenize  # noqa: E402
from src.generalised.evaluate import (  # noqa: E402
    evaluate_all,
    print_results,
    save_results,
)

OUT_DIR = ROOT / "experiments" / "generalised"
BATCH_SIZE = 128
MAX_EPOCHS = 20
AUG_COPIES = 1  # 54k samples; copy model is ~7x the compute of Level 1 per step on this VM
BPE_MERGES = 500


class CopyDataset(keras.utils.PyDataset):
    def __init__(self, samples, encoder, batch_size=BATCH_SIZE,
                 shuffle=True, seed=42):
        super().__init__()
        self.samples = samples
        self.encoder = encoder
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(samples))

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.order[idx * self.batch_size:
                               (idx + 1) * self.batch_size]
        batch = [self.samples[i] for i in batch_idx]
        mem, question, _labels, answer_mask = self.encoder.encode(batch)
        return (mem, question), answer_mask

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def corpus_words(samples):
    for s in samples:
        for sent in s["story"]:
            yield from tokenize(sent)
        yield from tokenize(s["question"])
        yield s["answer"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, choices=[2, 3], required=True)
    args = parser.parse_args()
    level = args.level
    level_name = f"level{level}"

    tf.keras.utils.set_random_seed(42)
    train, val, test = load_splits()
    full_train = train + augmented(train, copies=AUG_COPIES, seed=777)
    full_val = val + augmented(val, copies=1, seed=778)
    print(f"train={len(full_train)} val={len(full_val)} test={len(test)}",
          flush=True)

    tokenizer = BPETokenizer.train(corpus_words(full_train),
                                   num_merges=BPE_MERGES)
    print(f"BPE merges={len(tokenizer.merges)} "
          f"vocab={len(tokenizer.vocab)}", flush=True)
    for word in ["awais", "maaz", "abbas", "library", "mosque"]:
        print(f"  {word}: {tokenizer.encode_word(word)}", flush=True)

    encoder = CopyBatchEncoder(tokenizer)
    # Drop samples whose answer word is outside the memory window
    # (cannot be copied); count them honestly.
    _, _, train_labels, _ = encoder.encode(full_train[:2000])
    print(f"answer-in-window rate (first 2000 train): "
          f"{float(np.mean(train_labels >= 0)):.4f}", flush=True)

    embedding_initializer = None
    extra = {}
    if level == 3:
        from src.generalised.embeddings import pretrained_init_matrix
        matrix, info = pretrained_init_matrix(tokenizer, EMBEDDING_DIM)
        embedding_initializer = keras.initializers.Constant(matrix)
        extra["pretrained_embeddings"] = info
        print(f"pretrained init: {info}", flush=True)

    model = build_copy_network(
        bpe_vocab_size=len(tokenizer.vocab),
        embedding_dim=EMBEDDING_DIM,
        embedding_initializer=embedding_initializer,
        name=f"{level_name}_copy_memory_network",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(0.003),
        loss=answer_mask_loss,
    )
    model.summary()

    train_ds = CopyDataset(full_train, encoder)
    val_ds = CopyDataset(full_val, encoder, shuffle=False)
    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5,
                restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3,
                min_lr=1e-5),
        ],
        verbose=2,
    )
    train_seconds = time.time() - start
    epochs_run = len(history.history["loss"])
    print(f"trained {epochs_run} epochs in {train_seconds:.0f}s",
          flush=True)

    def predict_fn(samples):
        predictions = []
        for i in range(0, len(samples), 256):
            batch = samples[i:i + 256]
            mem, question, _, _ = encoder.encode(batch)
            logits = model.predict([mem, question], verbose=0)
            for sample, pos in zip(batch, np.argmax(logits, axis=1)):
                predictions.append(
                    encoder.decode_prediction(sample, int(pos)))
        return predictions

    results = evaluate_all(predict_fn, test)
    print_results(level_name, results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUT_DIR / f"{level_name}_model.keras")
    tokenizer.save(OUT_DIR / f"{level_name}_bpe.json")
    save_results(level_name, results, extra={
        "train_samples": len(full_train),
        "bpe_merges": len(tokenizer.merges),
        "bpe_vocab_size": len(tokenizer.vocab),
        "embedding_dim": EMBEDDING_DIM,
        "epochs_run": epochs_run,
        "train_seconds": round(train_seconds),
        **extra,
    })


if __name__ == "__main__":
    main()
