"""Tests for Level 1 entity swapping and dataset construction.

Pure Python + numpy: these run without TensorFlow.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generalised.dataset import (  # noqa: E402
    ACCEPTANCE_ANSWER,
    ACCEPTANCE_QUESTION,
    ACCEPTANCE_STORY,
    build_word_vocab,
    encode_word_level,
    eval_sets,
    load_splits,
)
from src.generalised.entities import (  # noqa: E402
    HELDOUT_OBJECTS,
    HELDOUT_PERSONS,
    HELDOUT_PLACES,
    ORIGINAL_OBJECTS,
    ORIGINAL_PERSONS,
    ORIGINAL_PLACES,
    TRAIN_OBJECTS,
    TRAIN_PERSONS,
    TRAIN_PLACES,
    swap_sample,
    tokenize,
)

SAMPLE = {
    "task": 2,
    "story": [
        "Mary moved to the bathroom.",
        "John went to the kitchen.",
        "Mary got the football there.",
        "Mary went back to the garden.",
    ],
    "question": "Where is the football?",
    "answer": "garden",
    "supporting": [3, 4],
}


def test_tokenize_hyphen_code():
    assert tokenize("Abbas is in LT-3.") == ["abbas", "is", "in", "lt3", "."]


def test_pools_disjoint_and_acceptance_entities_in_train_pool():
    for word in ["awais", "maaz", "abbas", "john"]:
        assert word in TRAIN_PERSONS
    for word in ["library", "university", "park", "lt3"]:
        assert word in TRAIN_PLACES
    for word in ["book", "racket"]:
        assert word in TRAIN_OBJECTS
    assert not set(TRAIN_PERSONS) & set(HELDOUT_PERSONS)
    assert not set(TRAIN_PLACES) & set(HELDOUT_PLACES)
    assert not set(TRAIN_OBJECTS) & set(HELDOUT_OBJECTS)


def test_swap_is_consistent_and_answer_follows_place():
    rng = random.Random(0)
    for _ in range(50):
        out = swap_sample(SAMPLE, rng)
        text = " ".join(out["story"]) + " " + out["question"]
        # No original entity survives unless the pool re-sampled it.
        # The answer is a train-pool place and appears in the story.
        assert out["answer"] in TRAIN_PLACES
        assert out["answer"] in tokenize(text)
        # Question object is a train-pool object from the story.
        q_object = tokenize(out["question"])[-2]
        assert q_object in TRAIN_OBJECTS
        assert q_object in tokenize(" ".join(out["story"]))


def test_swap_with_heldout_pools_uses_only_heldout_entities():
    rng = random.Random(1)
    out = swap_sample(SAMPLE, rng, persons=HELDOUT_PERSONS,
                      places=HELDOUT_PLACES, objects=HELDOUT_OBJECTS)
    assert out["answer"] in HELDOUT_PLACES
    tokens = set(tokenize(" ".join(out["story"])))
    assert not tokens & set(ORIGINAL_PERSONS)
    assert not tokens & set(ORIGINAL_PLACES)
    assert not tokens & set(ORIGINAL_OBJECTS)


def test_template_rewrites_appear():
    rng = random.Random(2)
    seen_is_in = seen_has = False
    for _ in range(100):
        out = swap_sample(SAMPLE, rng)
        joined = " ".join(out["story"])
        seen_is_in |= " is in " in joined
        seen_has |= " has " in joined
    assert seen_is_in and seen_has


def test_acceptance_story_words_all_in_train_pools_or_base_vocab():
    tokens = set()
    for sent in ACCEPTANCE_STORY:
        tokens.update(tokenize(sent))
    tokens.update(tokenize(ACCEPTANCE_QUESTION))
    known = (set(TRAIN_PERSONS) | set(TRAIN_PLACES) | set(TRAIN_OBJECTS)
             | {"went", "to", "the", "is", "in", "has", "where", ".", "?"})
    assert tokens <= known
    assert ACCEPTANCE_ANSWER == "library"


def test_splits_and_eval_sets_sizes_and_determinism():
    train, val, test = load_splits()
    assert (len(train), len(val), len(test)) == (27000, 3000, 3000)
    sets_a = eval_sets(test)
    sets_b = eval_sets(test)
    assert sets_a["E1_pool_swapped_test"] == sets_b["E1_pool_swapped_test"]
    assert sets_a["E2_heldout_entity_test"] == sets_b["E2_heldout_entity_test"]
    # E2 answers are held-out places only.
    assert {s["answer"] for s in sets_a["E2_heldout_entity_test"]} \
        <= set(HELDOUT_PLACES)


def test_word_encoding_marks_heldout_answers_unanswerable():
    train, _, test = load_splits()
    vocab = build_word_vocab(train[:100])
    class_map = {p: i for i, p in enumerate(sorted(TRAIN_PLACES))}
    sets = eval_sets(test[:50])
    _, _, labels_e2 = encode_word_level(
        sets["E2_heldout_entity_test"], vocab, class_map)
    assert (labels_e2 == -1).all()  # Level 1 cannot say held-out places
    _, _, labels_e0 = encode_word_level(
        sets["E0_original_test"], vocab, class_map)
    assert (labels_e0 >= 0).all()
