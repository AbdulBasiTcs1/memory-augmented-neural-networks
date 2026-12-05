"""The project assistant widget: a local retrieval and rules engine.

It answers only from app/chatbot_facts.json, which is generated from
the experiments CSVs by app/build_chatbot_facts.py. Scoring is simple
keyword and phrase overlap against each fact's keyword list. When no
fact matches well enough, the engine returns the fallback text from
the facts file instead of guessing. No external API, no key, fully
offline, and no number can appear in an answer unless it was written
into the facts file from a CSV.
"""

import json
import re
from pathlib import Path

FACTS_PATH = Path(__file__).resolve().parent / "chatbot_facts.json"
_WORD_RE = re.compile(r"[a-z0-9]+")

_cache = None


def _load():
    global _cache
    if _cache is None:
        _cache = json.loads(FACTS_PATH.read_text())
    return _cache


def answer(message):
    data = _load()
    text = (message or "").strip().lower()
    if not text:
        return {
            "reply": "Ask me something about this project, for example: "
                     "what is the accuracy of the proposed model?",
            "topic": "help",
            "matched": None,
        }
    tokens = set(_WORD_RE.findall(text))
    best, best_score = None, 0
    for fact in data["facts"]:
        score = 0
        for keyword in fact["keywords"]:
            if " " in keyword:
                if keyword in text:
                    score += 2
            elif keyword in tokens:
                score += 1
        # A question that names a model ("what is the LSTM accuracy")
        # should reach that model's own fact, not the generic headline.
        if fact["id"].startswith("model_") and fact["id"][6:] in tokens:
            score += 2
        if score > best_score:
            best, best_score = fact, score
    if best is None or best_score == 0:
        return {"reply": data["fallback"], "topic": "fallback", "matched": None}
    return {"reply": best["answer"], "topic": best["topic"], "matched": best["id"]}
