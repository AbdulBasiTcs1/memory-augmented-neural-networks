"""Evaluate the Level 4 RAG pipeline on E0/E1/E2 + acceptance story.

Uses the LLM reasoner if an API key is in the environment, otherwise
the labelled extractive fallback. The results file records which
reasoner actually ran. LLM output is never faked: with no key, the
fallback's numbers are reported as the fallback's numbers.

Run:  python -m src.rag.evaluate_rag
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.generalised.dataset import load_splits  # noqa: E402
from src.generalised.evaluate import (  # noqa: E402
    evaluate_all,
    print_results,
    save_results,
)
from src.rag.pipeline import RAGPipeline  # noqa: E402
from src.rag.reasoner import default_reasoner  # noqa: E402


def main():
    reasoner = default_reasoner()
    print(f"Reasoner: {reasoner.name}", flush=True)
    pipeline = RAGPipeline(reasoner=reasoner)

    def predict_fn(samples):
        return [pipeline.answer(s["story"], s["question"])
                for s in samples]

    _, _, test = load_splits()
    results = evaluate_all(predict_fn, test)
    print_results("level4_rag", results)
    save_results("level4_rag", results,
                 extra={"reasoner": reasoner.name,
                        "top_k": pipeline.top_k,
                        "retrieval_hops": pipeline.hops})


if __name__ == "__main__":
    main()
