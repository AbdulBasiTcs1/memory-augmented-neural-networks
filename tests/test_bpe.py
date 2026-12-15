"""Tests for the Level 2 BPE subword tokenizer. Pure Python."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generalised.bpe import BPETokenizer  # noqa: E402
from src.generalised.entities import (  # noqa: E402
    HELDOUT_PERSONS,
    HELDOUT_PLACES,
    TRAIN_PERSONS,
    TRAIN_PLACES,
)

CORPUS_WORDS = (
    TRAIN_PERSONS * 20 + TRAIN_PLACES * 20
    + ["the", "is", "in", "has", "went", "to", "where", "moved",
       "picked", "up", "dropped", "there", "before", "was"] * 50
)


def _tokenizer():
    return BPETokenizer.train(CORPUS_WORDS, num_merges=300)


def test_round_trip_train_and_heldout_words():
    tok = _tokenizer()
    for word in TRAIN_PERSONS + TRAIN_PLACES + HELDOUT_PERSONS \
            + HELDOUT_PLACES:
        symbols = tok.encode_word(word)
        assert BPETokenizer.decode_symbols(symbols) == word


def test_no_word_is_unknown_and_names_differ():
    tok = _tokenizer()
    encodings = {name: tuple(tok.encode_word_ids(name))
                 for name in ["awais", "maaz", "abbas"]}
    assert all(encodings.values())          # none empty / unknown
    assert len(set(encodings.values())) == 3  # all distinct


def test_heldout_place_encodes_to_known_ids():
    tok = _tokenizer()
    for place in HELDOUT_PLACES:
        ids = tok.encode_word_ids(place)
        assert ids, place
        assert all(0 < i < len(tok.vocab) for i in ids)


def test_save_load_round_trip(tmp_path=None):
    import tempfile
    tok = _tokenizer()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "bpe.json"
        tok.save(path)
        loaded = BPETokenizer.load(path)
    assert loaded.merges == tok.merges
    assert loaded.encode_word("university") == tok.encode_word("university")
