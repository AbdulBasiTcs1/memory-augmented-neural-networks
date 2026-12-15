"""Byte-pair encoding (BPE) subword tokenizer (Generalisation Level 2a).

Word-level vocabularies have a hard wall: a word never seen in
training becomes <unk>, and Awais / Maaz / Abbas all collapse into
the same token. BPE breaks words into frequent pieces instead:

    library    -> lib + rary        (or similar, learned from data)
    university -> uni + vers + ity
    awais      -> awa + is
    mosque     -> mos + que         (never seen whole, still encodable)

No word is ever fully unknown, and different names get different
encodings. The merges are learned from the augmented training corpus
only. Held-out words are segmented with those merges at test time,
exactly like a real subword tokenizer in production.

Implementation notes: words are represented as tuples of symbols with
an end-of-word marker "</w>" on the last symbol, the classic
Sennrich et al. (2016) setup. Pure Python, deterministic.
"""

import json
from collections import Counter
from pathlib import Path

END = "</w>"


class BPETokenizer:
    def __init__(self, merges=None):
        # merges: list of (a, b) pairs in learned order
        self.merges = [tuple(m) for m in (merges or [])]
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}
        vocab = {"<pad>": 0}
        symbols = set()
        for a, b in self.merges:
            symbols.add(a)
            symbols.add(b)
            symbols.add(a + b)
        for sym in sorted(symbols):
            if sym not in vocab:
                vocab[sym] = len(vocab)
        self.vocab = vocab

    # ---------------------------------------------------------- training
    @classmethod
    def train(cls, words, num_merges=400):
        """Learn merges from an iterable of words (with repeats)."""
        counts = Counter(words)
        # word -> tuple of symbols, last symbol carries END
        splits = {}
        for word in counts:
            if not word:
                continue
            chars = list(word)
            chars[-1] = chars[-1] + END
            splits[word] = tuple(chars)

        merges = []
        for _ in range(num_merges):
            pair_counts = Counter()
            for word, symbols in splits.items():
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += counts[word]
            if not pair_counts:
                break
            best = max(pair_counts.items(),
                       key=lambda kv: (kv[1], kv[0]))[0]
            if pair_counts[best] < 2:
                break
            merges.append(best)
            a, b = best
            for word, symbols in splits.items():
                merged, i = [], 0
                while i < len(symbols):
                    if (i < len(symbols) - 1
                            and symbols[i] == a and symbols[i + 1] == b):
                        merged.append(a + b)
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                splits[word] = tuple(merged)
        return cls(merges)

    # ---------------------------------------------------------- encoding
    def encode_word(self, word):
        """Segment one word into BPE symbols. Never fails: worst case
        is single characters, so no word is ever <unk>."""
        if word in self._cache:
            return list(self._cache[word])
        if not word:
            return []
        chars = list(word)
        chars[-1] = chars[-1] + END
        symbols = chars
        while len(symbols) > 1:
            pairs = [(self._rank.get(pair, None), pair)
                     for pair in zip(symbols, symbols[1:])]
            ranked = [(r, p) for r, p in pairs if r is not None]
            if not ranked:
                break
            _, (a, b) = min(ranked)
            merged, i = [], 0
            while i < len(symbols):
                if (i < len(symbols) - 1
                        and symbols[i] == a and symbols[i + 1] == b):
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        self._cache[word] = tuple(symbols)
        return list(symbols)

    def encode_word_ids(self, word, max_pieces=6):
        """BPE symbol ids for one word, truncated/padded by caller.
        Symbols never seen in training (rare characters) map to the
        character symbol if present, else are dropped."""
        ids = []
        for sym in self.encode_word(word)[:max_pieces]:
            if sym in self.vocab:
                ids.append(self.vocab[sym])
            else:
                # unseen symbol: fall back to its characters
                for ch in sym.replace(END, ""):
                    piece = ch + END if sym.endswith(END) else ch
                    if piece in self.vocab:
                        ids.append(self.vocab[piece])
                    elif ch in self.vocab:
                        ids.append(self.vocab[ch])
        return ids[:max_pieces]

    @staticmethod
    def decode_symbols(symbols):
        return "".join(symbols).replace(END, "")

    # ------------------------------------------------------- persistence
    def save(self, path):
        Path(path).write_text(json.dumps(
            {"merges": [list(m) for m in self.merges]}, indent=1))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(data["merges"])
