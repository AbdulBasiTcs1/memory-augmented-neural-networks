"""Small unit tests for the bAbI parser and tokenizer. No dataset download.

Run: python -m pytest tests/   (or)   python tests/test_data_pipeline.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline import build_vocab, parse_babi_file, tokenize

SAMPLE = """1 Mary moved to the bathroom.
2 John went to the hallway.
3 Where is Mary? \tbathroom\t1
1 Daniel went back to the hallway.
2 Where is Daniel? \thallway\t1
"""


def test_tokenize():
    assert tokenize("Where is Mary?") == ["where", "is", "mary", "?"]


def test_parse():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(SAMPLE)
        path = Path(f.name)
    samples = parse_babi_file(path, task_id=1)
    assert len(samples) == 2
    assert samples[0]["answer"] == "bathroom"
    assert samples[0]["story"] == [
        "Mary moved to the bathroom.",
        "John went to the hallway.",
    ]
    assert samples[0]["supporting"] == [1]
    assert samples[1]["story"] == ["Daniel went back to the hallway."]


def test_vocab_train_only():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(SAMPLE)
        path = Path(f.name)
    samples = parse_babi_file(path, task_id=1)
    vocab = build_vocab(samples)
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    assert "bathroom" in vocab


if __name__ == "__main__":
    test_tokenize()
    test_parse()
    test_vocab_train_only()
    print("All data pipeline tests passed.")
