"""Service layer for the Terminal web app.

Everything here reuses the locked project artifacts, nothing is retrained
and no number is recomputed differently from the benchmark:

  proposed model   src.inference.ModelPredictor over
                   saved_models/proposed/proposed_best.keras, extended
                   with the attention of all 3 hops.
  baseline LSTM    saved_models/baselines/lstm_best.keras over the
                   flattened sequence view, encoded exactly as
                   src.data_pipeline.encode_sample encodes it.
  samples          decoded from data/processed/test.npz with the saved
                   train only tokenizer (vocab.json inverted).
  results          read from experiments/*.csv at call time.

Model calls are serialised behind one lock: the app is a single user
demo, and TensorFlow predict is not safe to interleave freely here.
"""

import csv
import json
import re
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PREP_DIR = ROOT / "saved_models" / "preprocessors"
EXPERIMENTS = ROOT / "experiments"
MAX_SENTENCES = 50
MAX_SEQ_LEN = 360

_lock = threading.Lock()
_proposed = None
_lstm = None
_samples_cache = None
_samples_lock = threading.Lock()

DISPLAY_NAMES = {
    "textcnn": "TextCNN",
    "lstm": "LSTM",
    "bilstm": "BiLSTM",
    "transformer": "Transformer",
    "proposed": "Proposed Memory Network",
}


def _load_vocab():
    vocab = json.loads((PREP_DIR / "vocab.json").read_text())
    class_map = json.loads((PREP_DIR / "class_map.json").read_text())
    return vocab, class_map


def _proposed_predictor():
    global _proposed
    if _proposed is None:
        import sys

        sys.path.insert(0, str(ROOT))
        from src.inference import ModelPredictor

        _proposed = ModelPredictor()
    return _proposed


class LSTMPredictor:
    """The Lab 3 LSTM baseline over the flattened sequence view.

    Encoding matches src.data_pipeline.encode_sample exactly: story
    tokens flattened in order, question tokens appended, the LAST
    max_seq_len ids kept, zero padding at the end.
    """

    def __init__(self):
        import sys

        sys.path.insert(0, str(ROOT))
        from tensorflow import keras

        import src.baselines.models  # noqa: F401  registers custom layers
        from src.data_pipeline import tokenize

        self._tokenize = tokenize
        self.vocab, self.class_map = _load_vocab()
        self.id_to_class = {i: w for w, i in self.class_map.items()}
        self.model = keras.models.load_model(
            ROOT / "saved_models" / "baselines" / "lstm_best.keras"
        )

    def encode(self, story_sentences, question):
        def ids(tokens):
            return [self.vocab.get(t, 1) for t in tokens]

        story_tokens = [
            t for sent in story_sentences for t in self._tokenize(sent)
        ]
        seq = ids(story_tokens + self._tokenize(question))[-MAX_SEQ_LEN:]
        seq_ids = seq + [0] * (MAX_SEQ_LEN - len(seq))
        return np.array([seq_ids], dtype=np.int32)

    def predict(self, story_sentences, question):
        x = self.encode(story_sentences, question)
        self.model.predict(x, verbose=0)  # warm-up, not timed
        start = time.perf_counter()
        probs = self.model.predict(x, verbose=0)[0]
        latency_ms = (time.perf_counter() - start) * 1000.0
        class_id = int(probs.argmax())
        return {
            "prediction": self.id_to_class[class_id],
            "class_id": class_id,
            "confidence": float(probs[class_id]),
            "probabilities": {
                self.id_to_class[i]: float(p) for i, p in enumerate(probs)
            },
            "latency_ms": round(latency_ms, 3),
            "attention": None,
            "attention_note": (
                "The LSTM baseline has no attention mechanism. It reads "
                "the whole story as one flat sequence and squeezes it "
                "into a single fixed vector, so there is no sentence "
                "level explanation for its answer."
            ),
        }


def _lstm_predictor():
    global _lstm
    if _lstm is None:
        _lstm = LSTMPredictor()
    return _lstm


_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_PUNCT = {".", "?", "!"}


def parse_story(text):
    """Split pasted story text into sentences, in order."""
    if not text:
        return []
    parts = _SENTENCE_RE.findall(text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def validate_input(story_text, question):
    """Return (sentences, warnings) or raise ValueError with a clear,
    user facing message. Unknown words map to the UNK id exactly as the
    pipeline does; they are reported as a warning, and input with no
    known word at all is rejected because the models could only guess.
    """
    from src.data_pipeline import tokenize

    sentences = parse_story(story_text)
    if not sentences:
        raise ValueError(
            "The story is empty. Paste a story first, with one fact per "
            "sentence, for example: Mary moved to the bathroom."
        )
    if not question or not question.strip():
        raise ValueError("The question is empty. Ask a question about the story.")
    vocab, _ = _load_vocab()
    unknown = []
    known = 0
    total = 0
    for token in [t for s in sentences for t in tokenize(s)] + tokenize(question):
        if token in _PUNCT:
            continue
        total += 1
        if token in vocab:
            known += 1
        elif token not in unknown:
            unknown.append(token)
    if total == 0:
        raise ValueError("There are no words to read in the story or question.")
    if known == 0:
        raise ValueError(
            "None of the words are in the model vocabulary. The models "
            "were trained on the bAbI stories, so please use simple story "
            "sentences like the samples on this page."
        )
    warnings = []
    if unknown:
        shown = ", ".join(unknown[:8])
        warnings.append(
            f"These words are not in the training vocabulary and are read "
            f"as unknown: {shown}."
        )
    if len(sentences) > MAX_SENTENCES:
        warnings.append(
            f"The story has {len(sentences)} sentences. The models only "
            f"see the most recent {MAX_SENTENCES}, exactly as in training."
        )
    return sentences, warnings


def predict_proposed(sentences, question):
    with _lock:
        result = _proposed_predictor().predict_with_hops(sentences, question)
    window = result["sentences"]
    n = len(window)
    result["hop_attention"] = [hop[:n] for hop in result["hop_attention"]]
    result["explanation"]["attention_weights"] = result["explanation"][
        "attention_weights"
    ][:n]
    return result


def predict_lstm(sentences, question):
    with _lock:
        return _lstm_predictor().predict(sentences, question)


MAX_RANDOM_STORY_CHARS = 4000
MAX_RANDOM_QUESTION_CHARS = 300


def validate_random_input(story_text, question):
    """Validation for the random story (Gemini RAG) mode.

    Unlike the bAbI models there is no fixed vocabulary, so any
    names and places are allowed. Length caps protect the free
    API quota from a pasted book.
    """
    sentences = parse_story(story_text)
    if not sentences:
        raise ValueError(
            "The story is empty. Paste a story first, with one fact "
            "per sentence, for example: Awais is in the library.")
    if not question or not question.strip():
        raise ValueError("The question is empty. Ask a question about the story.")
    if len(story_text) > MAX_RANDOM_STORY_CHARS:
        raise ValueError(
            f"The story is too long for this mode. Keep it under "
            f"{MAX_RANDOM_STORY_CHARS} characters.")
    if len(question) > MAX_RANDOM_QUESTION_CHARS:
        raise ValueError(
            f"The question is too long. Keep it under "
            f"{MAX_RANDOM_QUESTION_CHARS} characters.")
    if len(sentences) > MAX_SENTENCES:
        sentences = sentences[-MAX_SENTENCES:]
    return sentences, []


def gemini_status():
    """Whether a live LLM key is configured on the server.

    Reports configuration only, never any part of a key.
    """
    import os
    import sys

    sys.path.insert(0, str(ROOT))
    try:
        from src.rag.reasoner import LLMReasoner

        reasoner = LLMReasoner()
        return {"configured": True, "provider": reasoner.provider,
                "model": reasoner.model}
    except RuntimeError:
        return {"configured": False, "provider": None,
                "model": os.environ.get("GEMINI_MODEL",
                                        "gemini-2.5-flash")}


def predict_gemini(sentences, question):
    """Random story mode: retrieve facts, answer in one word.

    With GEMINI_API_KEY set on the server the reasoner is Gemini
    (free tier). With no key, or if the API call fails or breaks
    the strict one-word contract, the clearly labelled offline
    extractive fallback answers instead, so the frontend always
    shows exactly one word and always says which source answered.
    """
    import sys

    sys.path.insert(0, str(ROOT))
    from src.rag import ExtractiveFallbackReasoner, RAGPipeline
    from src.rag.reasoner import LLMReasoner, strict_one_word

    start = time.perf_counter()
    pipeline = RAGPipeline()
    facts = pipeline.retrieve_facts(sentences, question)
    source = "fallback"
    note = ("Offline fallback answered (no Gemini key configured "
            "on the server). Set GEMINI_API_KEY to use Gemini.")
    prediction = ""
    try:
        reasoner = LLMReasoner()
    except RuntimeError:
        reasoner = None
    if reasoner is not None:
        try:
            prediction = reasoner.answer(question, facts)
            source = reasoner.provider
            note = (f"{reasoner.provider.capitalize()} "
                    f"({reasoner.model}) answered from the "
                    f"retrieved facts only.")
        except Exception:
            prediction = ""
            note = ("The live API could not give a strict one-word "
                    "answer, so the offline fallback answered.")
    if not prediction:
        prediction = ExtractiveFallbackReasoner().answer(question, facts)
    # Final server-side guarantee for the frontend contract.
    word = strict_one_word(prediction, facts)
    if word is None:
        word = "unknown"
    return {
        "prediction": word,
        "confidence": None,
        "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
        "attention": None,
        "source": source,
        "source_note": note,
        "retrieved_facts": facts,
        "one_word": True,
    }


def _detokenize(tokens):
    text = " ".join(tokens)
    text = text.replace(" .", ".").replace(" ?", "?").replace(" !", "!")
    return text[:1].upper() + text[1:] if text else text


def _decode_samples():
    """Decode the locked test split back to text and join it with the
    recorded test predictions of both models (the same checkpoints the
    app serves, evaluated in Lab 3 and Lab 4)."""
    global _samples_cache
    if _samples_cache is not None:
        return _samples_cache
    # One decode only: samples + challenges fire together on page load,
    # and parallel decodes of 3,000 stories starved the demo CPU for
    # over a minute, leaving the sample chips empty (audit 2026-12-15).
    with _samples_lock:
        if _samples_cache is not None:
            return _samples_cache
        return _decode_samples_locked()


def _decode_samples_locked():
    global _samples_cache
    vocab, class_map = _load_vocab()
    id_to_word = {i: w for w, i in vocab.items()}
    id_to_class = {i: w for w, i in class_map.items()}
    data = np.load(ROOT / "data" / "processed" / "test.npz")
    proposed = np.load(EXPERIMENTS / "predictions" / "proposed_test_predictions.npz")
    lstm = np.load(EXPERIMENTS / "predictions" / "lstm_test_predictions.npz")
    # Materialise each array ONCE: NpzFile.__getitem__ re-decompresses
    # the whole array on every access, so indexing data["mem_ids"][idx]
    # inside the loop cost ~71s and the sample chips never appeared
    # (audit 2026-12-15). Same values, read once.
    mem_ids = data["mem_ids"]
    question_ids = data["question_ids"]
    labels = data["labels"]
    tasks = data["tasks"]
    proposed_pred = proposed["y_pred"]
    proposed_prob = proposed["y_prob"]
    lstm_pred = lstm["y_pred"]
    lstm_prob = lstm["y_prob"]
    samples = []
    for idx in range(len(labels)):
        sentences = []
        for row in mem_ids[idx]:
            if not row.any():
                continue
            tokens = [id_to_word[int(t)] for t in row if int(t) != 0]
            if tokens:
                sentences.append(_detokenize(tokens))
        q_tokens = [
            id_to_word[int(t)] for t in question_ids[idx] if int(t) != 0
        ]
        samples.append(
            {
                "id": int(idx),
                "task": int(tasks[idx]),
                "sentences": sentences,
                "story": " ".join(sentences),
                "question": _detokenize(q_tokens),
                "answer": id_to_class[int(labels[idx])],
                "proposed_prediction": id_to_class[int(proposed_pred[idx])],
                "proposed_confidence": float(
                    proposed_prob[idx][int(proposed_pred[idx])]
                ),
                "lstm_prediction": id_to_class[int(lstm_pred[idx])],
                "lstm_confidence": float(
                    lstm_prob[idx][int(lstm_pred[idx])]
                ),
            }
        )
    _samples_cache = samples
    return samples


def get_samples():
    """A small, fixed set of real test stories for the playground chips:
    one Task 1 story both models answer, plus Task 2 and Task 3 stories
    where the proposed model is right and the LSTM is wrong."""
    samples = _decode_samples()
    picked, seen = [], set()

    def take(predicate, count):
        for s in samples:
            if len(picked) >= 6 or count == 0:
                return
            if s["id"] in seen or not predicate(s):
                continue
            if not (3 <= len(s["sentences"]) <= 16):
                continue
            picked.append(s)
            seen.add(s["id"])
            count -= 1

    take(lambda s: s["task"] == 1 and s["proposed_prediction"] == s["answer"]
         and s["lstm_prediction"] == s["answer"], 1)
    take(lambda s: s["task"] == 2 and s["proposed_prediction"] == s["answer"]
         and s["lstm_prediction"] != s["answer"], 2)
    take(lambda s: s["task"] == 3 and s["proposed_prediction"] == s["answer"]
         and s["lstm_prediction"] != s["answer"], 2)
    take(lambda s: s["proposed_prediction"] == s["answer"], 1)
    return picked


def get_challenges():
    """Hard examples for Challenge Mode: real Task 2 and Task 3 test
    stories where the recorded predictions show the LSTM wrong and the
    proposed model right. The cards run both models live, so what the
    visitor sees is live output, and these recorded predictions are how
    the examples were found."""
    samples = _decode_samples()
    picked = []
    for task in (2, 3):
        count = 0
        for s in samples:
            if count >= 3:
                break
            if s["task"] != task:
                continue
            if s["proposed_prediction"] != s["answer"]:
                continue
            if s["lstm_prediction"] == s["answer"]:
                continue
            if not (4 <= len(s["sentences"]) <= 20):
                continue
            picked.append(s)
            count += 1
    return picked


def _read_csv(name):
    with open(EXPERIMENTS / name, newline="") as f:
        return list(csv.DictReader(f))


def get_results():
    """All dashboard numbers, read from the experiments CSVs right now."""
    models = []
    for row in _read_csv("lab4_master_comparison.csv"):
        models.append(
            {
                "key": row["model"],
                "name": DISPLAY_NAMES.get(row["model"], row["model"]),
                "params": int(row["params"]),
                "accuracy": float(row["accuracy"]),
                "precision_macro": float(row["precision_macro"]),
                "recall_macro": float(row["recall_macro"]),
                "f1_macro": float(row["f1_macro"]),
                "roc_auc_ovr": float(row["roc_auc_ovr"]),
                "latency_ms_per_sample": float(row["latency_ms_per_sample"]),
            }
        )
    per_task = {}
    for row in _read_csv("lab4_per_task_accuracy.csv"):
        per_task.setdefault(row["model"], {})[int(row["task"])] = float(
            row["accuracy"]
        )
    ablations = []
    for row in _read_csv("lab4_ablation_table.csv"):
        ablations.append(
            {
                "variant": row["variant"],
                "change": row["change"],
                "params": int(row["params"]),
                "accuracy": float(row["accuracy"]),
                "f1_macro": float(row["f1_macro"]),
                "roc_auc_ovr": float(row["roc_auc_ovr"]),
                "delta_accuracy_vs_full": float(row["delta_accuracy_vs_full"]),
            }
        )
    stats = json.loads((PREP_DIR / "dataset_stats.json").read_text())
    return {
        "models": models,
        "per_task": [
            {"model": key, "name": DISPLAY_NAMES.get(key, key), "tasks": value}
            for key, value in per_task.items()
        ],
        "ablations": ablations,
        "dataset": stats,
    }
