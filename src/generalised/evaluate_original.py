"""Baseline: the original Lab 4 model on the generalisation eval sets.

This is the "before" picture. The original model has a 40-word
vocabulary and 6 answer classes, so E1/E2 entities are <unk> and
most E1/E2 answers are words it cannot say. Measured, not assumed.

Run:  python -m src.generalised.evaluate_original
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
from tensorflow import keras  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import src.proposed_model  # noqa: E402,F401  (registers custom layers)
from src.data_pipeline import tokenize as original_tokenize  # noqa: E402
from src.generalised.dataset import load_splits  # noqa: E402
from src.generalised.evaluate import (  # noqa: E402
    evaluate_all,
    print_results,
    save_results,
)

PREP = ROOT / "saved_models" / "preprocessors"
MODEL_PATH = ROOT / "saved_models" / "proposed" / "proposed_best.keras"


def main():
    vocab = json.loads((PREP / "vocab.json").read_text())
    class_map = json.loads((PREP / "class_map.json").read_text())
    id_to_class = {i: w for w, i in class_map.items()}
    model = keras.models.load_model(MODEL_PATH)

    def encode(samples):
        mem = np.zeros((len(samples), 50, 12), dtype=np.int32)
        question = np.zeros((len(samples), 12), dtype=np.int32)
        for i, s in enumerate(samples):
            for j, sent in enumerate(s["story"][-50:]):
                ids = [vocab.get(t, 1)
                       for t in original_tokenize(sent)][:12]
                mem[i, j, :len(ids)] = ids
            q_ids = [vocab.get(t, 1)
                     for t in original_tokenize(s["question"])][:12]
            question[i, :len(q_ids)] = q_ids
        return mem, question

    def predict_fn(samples):
        mem, q = encode(samples)
        probs = model.predict([mem, q], batch_size=256, verbose=0)
        return [id_to_class[i] for i in np.argmax(probs, axis=1)]

    _, _, test = load_splits()
    results = evaluate_all(predict_fn, test)
    print_results("original_lab4_baseline", results)
    save_results("original_lab4_baseline", results)


if __name__ == "__main__":
    main()
