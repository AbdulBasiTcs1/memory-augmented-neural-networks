"""Shared evaluation for the generalisation levels.

Every level is measured the same way: accuracy on E0 (original locked
test), E1 (pool-swapped test), E2 (held-out-entity test), plus
Abdul's acceptance story. A level only claims a number it actually
produced in a run.
"""

import json
from pathlib import Path

from src.generalised.dataset import (
    ACCEPTANCE_ANSWER,
    ACCEPTANCE_QUESTION,
    ACCEPTANCE_STORY,
    eval_sets,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "generalised"


def accuracy(predict_fn, samples):
    """predict_fn(samples) -> list of predicted answer strings."""
    predictions = predict_fn(samples)
    correct = sum(p == s["answer"] for p, s in zip(predictions, samples))
    return correct / len(samples)


def evaluate_all(predict_fn, test_samples):
    sets = eval_sets(test_samples)
    results = {}
    for name, samples in sets.items():
        results[name] = {
            "n": len(samples),
            "accuracy": accuracy(predict_fn, samples),
        }
    acceptance = predict_fn([{
        "task": 0,
        "story": ACCEPTANCE_STORY,
        "question": ACCEPTANCE_QUESTION,
        "answer": ACCEPTANCE_ANSWER,
        "supporting": [],
    }])[0]
    results["acceptance_story"] = {
        "story": ACCEPTANCE_STORY,
        "question": ACCEPTANCE_QUESTION,
        "expected": ACCEPTANCE_ANSWER,
        "predicted": acceptance,
        "correct": acceptance == ACCEPTANCE_ANSWER,
    }
    return results


def save_results(level_name, results, extra=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"level": level_name, "results": results}
    if extra:
        payload.update(extra)
    path = RESULTS_DIR / f"{level_name}_results.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"Saved {path}")
    return path


def print_results(level_name, results):
    print(f"--- {level_name} ---")
    for name, r in results.items():
        if name == "acceptance_story":
            print(f"  acceptance story: predicted={r['predicted']!r} "
                  f"expected={r['expected']!r} correct={r['correct']}")
        else:
            print(f"  {name}: accuracy={r['accuracy']:.4f} (n={r['n']})")
