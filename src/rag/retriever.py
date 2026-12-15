"""TF-IDF fact retrieval for the Level 4 RAG module.

Pure Python + numpy. Facts are single sentences; retrieval scores
them against a query by TF-IDF cosine similarity. This is the
"store the facts, retrieve the relevant ones" half of RAG. The
reasoning half lives in reasoner.py.
"""

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_CODE_RE = re.compile(r"([a-z]+)-(\d+)")


def tokenize(text):
    return _TOKEN_RE.findall(
        _HYPHEN_CODE_RE.sub(r"\1\2", text.lower()))


class TfidfRetriever:
    """Index a list of fact sentences, retrieve by query."""

    def __init__(self, facts):
        self.facts = list(facts)
        tokenised = [tokenize(f) for f in self.facts]
        df = Counter()
        for tokens in tokenised:
            df.update(set(tokens))
        n = max(1, len(self.facts))
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0
                    for t, c in df.items()}
        self._vocab = {t: i for i, t in enumerate(sorted(self.idf))}
        if self.facts:
            self._matrix = np.stack(
                [self._dense(Counter(t)) for t in tokenised])
        else:
            self._matrix = np.zeros((0, len(self._vocab)))

    def _dense(self, counts):
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        for token, count in counts.items():
            if token in self._vocab:
                vec[self._vocab[token]] = count * self.idf[token]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    @classmethod
    def index(cls, facts):
        return cls(facts)

    def retrieve(self, query, k=10):
        """Return [(fact_index, fact, score), ...] best first."""
        if not self.facts:
            return []
        q = self._dense(Counter(tokenize(query)))
        scores = self._matrix @ q
        order = np.argsort(-scores)[:k]
        return [(int(i), self.facts[i], float(scores[i]))
                for i in order if scores[i] > 0]
