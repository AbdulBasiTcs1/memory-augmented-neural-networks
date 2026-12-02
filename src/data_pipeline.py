"""Module 1: leakage-free data pipeline for bAbI story question answering.

What this script does, end to end:
  1. Downloads the official bAbI tasks 1-20 archive (if not already present).
  2. Parses Tasks 1, 2 and 3 of en-10k (1, 2 and 3 supporting facts).
  3. Keeps the OFFICIAL test set locked and untouched. The official train set
     is split into train / validation (seed 42, stratified by task).
  4. Builds the word vocabulary from the TRAIN split only, so no information
     from validation or test can leak into the preprocessing.
  5. Saves the reusable preprocessing artifacts Lab 4 must reuse:
       saved_models/preprocessors/vocab.json
       saved_models/preprocessors/class_map.json   (answer word -> class id)
       saved_models/preprocessors/split_indices.json
       saved_models/preprocessors/dataset_stats.json
     Memory window: Task 3 stories can run to hundreds of sentences, so, as
     in the original Memory Networks work, every model sees the most recent
     50 story sentences before the question. The identical window is applied
     to the baselines and to the Lab 4 memory model, so the comparison is
     about architecture, not about who saw more of the story.
  6. Saves encoded arrays to data/processed/<split>.npz in two views:
       seq_ids  : story flattened + question, padded (for the 4 baselines)
       mem_ids  : story as separate memory sentences + question (for Lab 4)

Run:  python src/data_pipeline.py
Uses only the standard library plus numpy, so it runs anywhere.
"""

import io
import json
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 42
TASKS = [1, 2, 3]
VAL_RATIO = 0.10
MAX_SENTENCES = 50
MAX_SENTENCE_LEN = 12
MAX_SEQ_LEN = 360
DATA_URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
TASK_FILES = {
    1: "qa1_single-supporting-fact",
    2: "qa2_two-supporting-facts",
    3: "qa3_three-supporting-facts",
}
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PREP_DIR = ROOT / "saved_models" / "preprocessors"

TOKEN_RE = re.compile(r"[a-z0-9]+|[.?!]")


def tokenize(text: str) -> list:
    return TOKEN_RE.findall(text.lower())


def download_and_extract() -> Path:
    lang_dir = RAW_DIR / "tasks_1-20_v1-2" / "en-10k"
    if lang_dir.exists():
        return lang_dir
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "babi.tar.gz"
    if not archive.exists():
        print(f"Downloading bAbI from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, archive)
    print("Extracting ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(RAW_DIR, filter="data")
    return lang_dir


def parse_babi_file(path: Path, task_id: int) -> list:
    """Parse one bAbI file into samples.

    Each sample: {task, story: [sentence, ...], question, answer, supporting}
    Story sentences are the numbered lines since the last reset, in order.
    """
    samples, story = [], []
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        line_id, rest = line.split(" ", 1)
        if line_id == "1":
            story = []
        if "\t" in rest:
            question, answer, supporting = rest.split("\t")
            samples.append(
                {
                    "task": task_id,
                    "story": list(story),
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "supporting": [int(s) for s in supporting.split()],
                }
            )
        else:
            story.append(rest.strip())
    return samples


def build_vocab(train_samples: list) -> dict:
    """Vocabulary from TRAIN samples only. 0 = PAD, 1 = UNK."""
    counter = Counter()
    for s in train_samples:
        for sent in s["story"]:
            counter.update(tokenize(sent))
        counter.update(tokenize(s["question"]))
        counter.update(tokenize(s["answer"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in sorted(counter.items()):
        vocab[word] = len(vocab)
    return vocab


def encode_sample(sample: dict, vocab: dict, class_map: dict) -> dict:
    def ids(tokens):
        return [vocab.get(t, 1) for t in tokens]

    story_tokens = [t for sent in sample["story"] for t in tokenize(sent)]
    seq = ids(story_tokens + tokenize(sample["question"]))[-MAX_SEQ_LEN:]
    seq_ids = seq + [0] * (MAX_SEQ_LEN - len(seq))

    mem = np.zeros((MAX_SENTENCES, MAX_SENTENCE_LEN), dtype=np.int32)
    sentences = sample["story"][-MAX_SENTENCES:]
    for i, sent in enumerate(sentences):
        sent_ids = ids(tokenize(sent))[:MAX_SENTENCE_LEN]
        mem[i, : len(sent_ids)] = sent_ids

    q_ids = ids(tokenize(sample["question"]))[:MAX_SENTENCE_LEN]
    question = np.zeros(MAX_SENTENCE_LEN, dtype=np.int32)
    question[: len(q_ids)] = q_ids

    return {
        "seq_ids": np.array(seq_ids, dtype=np.int32),
        "mem_ids": mem,
        "question_ids": question,
        "label": class_map[sample["answer"]],
        "task": sample["task"],
    }


def save_split(name: str, encoded: list) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED_DIR / f"{name}.npz",
        seq_ids=np.stack([e["seq_ids"] for e in encoded]),
        mem_ids=np.stack([e["mem_ids"] for e in encoded]),
        question_ids=np.stack([e["question_ids"] for e in encoded]),
        labels=np.array([e["label"] for e in encoded], dtype=np.int32),
        tasks=np.array([e["task"] for e in encoded], dtype=np.int32),
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    lang_dir = download_and_extract()

    official_train, official_test = [], []
    for task_id in TASKS:
        base = TASK_FILES[task_id]
        official_train += parse_babi_file(lang_dir / f"{base}_train.txt", task_id)
        official_test += parse_babi_file(lang_dir / f"{base}_test.txt", task_id)

    # Train / validation split from official train only, stratified by task.
    train_idx, val_idx = [], []
    for task_id in TASKS:
        idx = [i for i, s in enumerate(official_train) if s["task"] == task_id]
        rng.shuffle(idx)
        n_val = int(len(idx) * VAL_RATIO)
        val_idx += idx[:n_val]
        train_idx += idx[n_val:]
    train_samples = [official_train[i] for i in sorted(train_idx)]
    val_samples = [official_train[i] for i in sorted(val_idx)]
    test_samples = official_test  # locked, never used for fitting anything

    vocab = build_vocab(train_samples)
    answers = sorted({s["answer"] for s in train_samples})
    class_map = {a: i for i, a in enumerate(answers)}

    PREP_DIR.mkdir(parents=True, exist_ok=True)
    (PREP_DIR / "vocab.json").write_text(json.dumps(vocab, indent=1))
    (PREP_DIR / "class_map.json").write_text(json.dumps(class_map, indent=1))
    (PREP_DIR / "split_indices.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "val_ratio_of_train": VAL_RATIO,
                "train_indices_in_official_train": sorted(train_idx),
                "val_indices_in_official_train": sorted(val_idx),
                "test": "official bAbI test files, locked, all samples in file order",
            },
            indent=1,
        )
    )
    stats = {
        "dataset": "babi-en-10k",
        "tasks": TASKS,
        "train": len(train_samples),
        "validation": len(val_samples),
        "test": len(test_samples),
        "vocab_size": len(vocab),
        "num_answer_classes": len(class_map),
        "per_task_test": dict(Counter(s["task"] for s in test_samples)),
        "max_seq_len": MAX_SEQ_LEN,
        "max_sentences": MAX_SENTENCES,
        "max_sentence_len": MAX_SENTENCE_LEN,
    }
    (PREP_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=1))

    for name, split in [
        ("train", train_samples),
        ("val", val_samples),
        ("test", test_samples),
    ]:
        save_split(name, [encode_sample(s, vocab, class_map) for s in split])

    print(json.dumps(stats, indent=1))
    print(f"Preprocessors saved to {PREP_DIR}")
    print(f"Encoded splits saved to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
