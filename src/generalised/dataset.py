"""Dataset construction for the generalisation levels.

Reuses the original Lab 3 parsing and the exact same seed-42
train/validation split, so the locked bAbI test set stays locked and
every comparison is fair. New work only ADDS data views:

  augmented train : original train samples + entity-swapped copies
  E0  original locked bAbI test (3,000) - must not collapse
  E1  pool-swapped test: test stories with TRAIN-pool entities and
      template rewrites. New combinations, words seen in training.
  E2  held-out-entity test: test stories with HELD-OUT entities only.
      Names, places and objects the model has never seen in training.
      This is the honest generalisation measure.

E1/E2 are regenerated deterministically from fixed seeds, so every
level is measured on exactly the same stories.
"""

import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import TASK_FILES, TASKS, parse_babi_file  # noqa: E402
from src.generalised.entities import (  # noqa: E402
    HELDOUT_OBJECTS,
    HELDOUT_PERSONS,
    HELDOUT_PLACES,
    TRAIN_OBJECTS,
    TRAIN_PERSONS,
    TRAIN_PLACES,
    swap_sample,
    tokenize,
)

SEED = 42
MAX_SENTENCES = 50
MAX_SENTENCE_LEN = 12

ACCEPTANCE_STORY = [
    "John went to the park.",
    "Awais is in the library.",
    "Awais has the book.",
    "Maaz is in university.",
    "Abbas has racket.",
    "Abbas is in LT-3.",
]
ACCEPTANCE_QUESTION = "Where is the book?"
ACCEPTANCE_ANSWER = "library"


def load_splits():
    """Original splits, identical to src/data_pipeline.py (seed 42)."""
    lang_dir = ROOT / "data" / "raw" / "tasks_1-20_v1-2" / "en-10k"
    official_train, official_test = [], []
    for task_id in TASKS:
        base = TASK_FILES[task_id]
        official_train += parse_babi_file(
            lang_dir / f"{base}_train.txt", task_id)
        official_test += parse_babi_file(
            lang_dir / f"{base}_test.txt", task_id)

    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    for task_id in TASKS:
        idx = [i for i, s in enumerate(official_train)
               if s["task"] == task_id]
        rng.shuffle(idx)
        n_val = int(len(idx) * 0.10)
        val_idx += idx[:n_val]
        train_idx += idx[n_val:]
    train = [official_train[i] for i in sorted(train_idx)]
    val = [official_train[i] for i in sorted(val_idx)]
    return train, val, official_test


def augmented(samples, copies=1, seed=1234, **swap_kwargs):
    """Entity-swapped copies of samples (train pools by default)."""
    rng = random.Random(seed)
    out = []
    for _ in range(copies):
        for sample in samples:
            out.append(swap_sample(sample, rng, **swap_kwargs))
    return out


def eval_sets(test_samples):
    """E0/E1/E2 as described in the module docstring. Deterministic."""
    e1 = augmented(test_samples, copies=1, seed=20261215)
    e2 = augmented(
        test_samples, copies=1, seed=20261216,
        persons=HELDOUT_PERSONS, places=HELDOUT_PLACES,
        objects=HELDOUT_OBJECTS,
    )
    return {"E0_original_test": test_samples,
            "E1_pool_swapped_test": e1,
            "E2_heldout_entity_test": e2}


def build_word_vocab(samples):
    """Word vocab from the given samples. 0 = PAD, 1 = UNK. Pool words
    are added explicitly so every train-pool entity has an embedding
    even if a small sample missed it. Held-out words are NOT added:
    at Level 1 they must honestly become <unk>."""
    words = set()
    for s in samples:
        for sent in s["story"]:
            words.update(tokenize(sent))
        words.update(tokenize(s["question"]))
        words.add(s["answer"])
    words.update(TRAIN_PERSONS)
    words.update(TRAIN_PLACES)
    words.update(TRAIN_OBJECTS)
    vocab = {"<pad>": 0, "<unk>": 1}
    for word in sorted(words):
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def encode_word_level(samples, vocab, class_map,
                      max_sentences=MAX_SENTENCES,
                      max_sentence_len=MAX_SENTENCE_LEN):
    """Encode samples into (mem_ids, question_ids, labels) arrays.
    Answers outside class_map get label -1 (unanswerable by design,
    counted wrong in evaluation)."""
    n = len(samples)
    mem = np.zeros((n, max_sentences, max_sentence_len), dtype=np.int32)
    question = np.zeros((n, max_sentence_len), dtype=np.int32)
    labels = np.full(n, -1, dtype=np.int32)
    for i, s in enumerate(samples):
        for j, sent in enumerate(s["story"][-max_sentences:]):
            ids = [vocab.get(t, 1) for t in tokenize(sent)][:max_sentence_len]
            mem[i, j, :len(ids)] = ids
        q_ids = [vocab.get(t, 1)
                 for t in tokenize(s["question"])][:max_sentence_len]
        question[i, :len(q_ids)] = q_ids
        labels[i] = class_map.get(s["answer"], -1)
    return mem, question, labels
