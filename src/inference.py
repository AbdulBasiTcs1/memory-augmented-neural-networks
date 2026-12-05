"""Module 6: inference for the Lab 4 proposed memory network.

ModelPredictor loads ONLY saved artifacts (the proposed checkpoint and the
Lab 3 preprocessors) and answers a story plus question with:

  prediction    the answer word (one of the 6 location classes)
  confidence    the softmax probability of the predicted class
  latency_ms    single-sample inference latency (one warm-up call, then
                one timed call, batch size 1)
  explanation   the final hop's attention weights over the 50 memory
                sentences, the top supporting sentence and its weight:
                the model's own supporting-fact evidence, which the
                Week 3 web app renders as the explanation view.

No training code is involved. The checkpoint is loaded with a plain
keras.models.load_model call; importing src.proposed_model registers the
custom layers that make that possible.

Run a smoke test:   python src/inference.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import tokenize  # noqa: E402
from src.proposed_model import final_hop_attention, hop_attentions  # noqa: E402,F401

MAX_SENTENCES = 50
MAX_SENTENCE_LEN = 12
DEFAULT_MODEL = ROOT / "saved_models" / "proposed" / "proposed_best.keras"
PREP_DIR = ROOT / "saved_models" / "preprocessors"


class ModelPredictor:
    def __init__(self, model_path=DEFAULT_MODEL, prep_dir=PREP_DIR):
        prep = Path(prep_dir)
        self.vocab = json.loads((prep / "vocab.json").read_text())
        self.class_map = json.loads((prep / "class_map.json").read_text())
        self.id_to_class = {i: w for w, i in self.class_map.items()}
        self.model = keras.models.load_model(model_path)
        self.model_path = str(model_path)

    def _ids(self, tokens):
        return [self.vocab.get(t, 1) for t in tokens]

    def encode(self, story_sentences, question):
        """Encode raw text into the (mem_ids, question_ids) pipeline views
        and return the memory window's sentences alongside, so attention
        indices can be mapped back to text."""
        if isinstance(story_sentences, str):
            story_sentences = [
                s.strip() for s in story_sentences.split(".") if s.strip()
            ]
        window = list(story_sentences)[-MAX_SENTENCES:]
        mem = np.zeros((MAX_SENTENCES, MAX_SENTENCE_LEN), dtype=np.int32)
        for i, sent in enumerate(window):
            sent_ids = self._ids(tokenize(sent))[:MAX_SENTENCE_LEN]
            mem[i, : len(sent_ids)] = sent_ids
        q = np.zeros(MAX_SENTENCE_LEN, dtype=np.int32)
        q_ids = self._ids(tokenize(question))[:MAX_SENTENCE_LEN]
        q[: len(q_ids)] = q_ids
        return mem, q, window

    def predict(self, story_sentences, question):
        mem, q, window = self.encode(story_sentences, question)
        inputs = [mem[None, :, :], q[None, :]]
        self.model.predict(inputs, verbose=0)  # warm-up, not timed
        start = time.perf_counter()
        probs = self.model.predict(inputs, verbose=0)[0]
        latency_ms = (time.perf_counter() - start) * 1000.0
        attn = final_hop_attention(self.model, mem[None, :, :], q[None, :])[0]
        class_id = int(probs.argmax())
        top_idx = int(attn.argmax())
        return {
            "prediction": self.id_to_class[class_id],
            "class_id": class_id,
            "confidence": float(probs[class_id]),
            "probabilities": {
                self.id_to_class[i]: float(p) for i, p in enumerate(probs)
            },
            "latency_ms": round(latency_ms, 3),
            "explanation": {
                "attention_weights": [float(a) for a in attn],
                "top_sentence_index": top_idx,
                "top_sentence": window[top_idx] if top_idx < len(window) else "",
                "top_sentence_attention": float(attn[top_idx]),
            },
        }

    def predict_with_hops(self, story_sentences, question):
        """predict() plus the attention of every hop and the memory window
        sentences, for the Week 3 web app's hop by hop explanation view.
        The original predict() result is unchanged; two keys are added:
        "sentences" (the memory window, in order) and "hop_attention"
        (one list of 50 weights per hop, in hop order).
        """
        result = self.predict(story_sentences, question)
        mem, q, window = self.encode(story_sentences, question)
        hops = hop_attentions(self.model, mem[None, :, :], q[None, :])
        result["sentences"] = window
        result["num_hops"] = int(hops.shape[0])
        result["hop_attention"] = [
            [float(a) for a in hops[h, 0]] for h in range(hops.shape[0])
        ]
        return result


def main():
    predictor = ModelPredictor()
    story = [
        "Mary moved to the bathroom.",
        "John went to the hallway.",
        "Mary travelled to the office.",
    ]
    result = predictor.predict(story, "Where is Mary?")
    print(json.dumps(result, indent=1))
    assert result["prediction"] == "office", result
    assert result["explanation"]["top_sentence"] == story[-1], result
    print("Smoke test passed: prediction and supporting sentence correct.")


if __name__ == "__main__":
    main()
