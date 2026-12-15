"""Level 3: pretrained embedding initialisation for the BPE model.

Source: GloVe wiki-gigaword 100-dimensional vectors (Pennington et
al., 2014; trained on Wikipedia 2014 + Gigaword 5, ~6B tokens),
128 MB download from the gensim-data release mirror. Chosen because
it is the smallest practical pretrained set that fits this VM; the
full GloVe 6B zip is 822 MB and FastText English vectors are larger
still.

How word vectors become subword vectors: GloVe has vectors for
whole words, our model embeds BPE pieces. Each BPE symbol is
initialised as the average of the GloVe vectors of the most frequent
60,000 GloVe words whose BPE segmentation contains that symbol.
Whole-word symbols (e.g. "university</w>") therefore start at (near)
their true pretrained vector, and pieces of unseen words (e.g. the
pieces of "mosque" or "stadium") start with meaning borrowed from
real English words that share those pieces. Symbols with no source
word keep a small random init. Coverage is measured and reported,
not assumed.
"""

import gzip
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GLOVE_URL = ("https://github.com/piskvorky/gensim-data/releases/"
             "download/glove-wiki-gigaword-100/"
             "glove-wiki-gigaword-100.gz")
CACHE_DIR = ROOT / "experiments" / "generalised" / "glove"
CACHE_FILE = CACHE_DIR / "glove-wiki-gigaword-100.gz"
MAX_GLOVE_WORDS = 60000


def download_glove():
    if CACHE_FILE.exists():
        return CACHE_FILE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading GloVe 100d from {GLOVE_URL} ...", flush=True)
    urllib.request.urlretrieve(GLOVE_URL, CACHE_FILE)
    print(f"Downloaded {CACHE_FILE.stat().st_size / 1e6:.0f} MB",
          flush=True)
    return CACHE_FILE


def load_glove(dim=100, max_words=MAX_GLOVE_WORDS):
    """Return {word: vector} for the most frequent max_words words.
    The file is frequency-ordered, so the head is the useful part."""
    path = download_glove()
    vectors = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue
            vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
            if len(vectors) >= max_words:
                break
    return vectors


def pretrained_init_matrix(tokenizer, dim=64, seed=42):
    """Build the (bpe_vocab_size, dim) initial embedding matrix.

    GloVe vectors are 100-dimensional; they are PCA-projected to the
    model's embedding dimension (64) using the loaded vocabulary
    itself, so Level 3 differs from Level 2 only in initialisation.

    Returns (matrix, info) where info documents source, dimension
    and measured coverage for the results file.
    """
    glove = load_glove(dim=100)
    print(f"Loaded {len(glove)} GloVe vectors (dim=100)", flush=True)
    if dim != 100:
        words = list(glove)
        matrix_all = np.stack([glove[w] for w in words])
        centred = matrix_all - matrix_all.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        projected = centred @ vt[:dim].T
        glove = {w: projected[i].astype(np.float32)
                 for i, w in enumerate(words)}
        print(f"PCA-projected GloVe 100d -> {dim}d", flush=True)

    sums = {sym: np.zeros(dim, dtype=np.float64)
            for sym in tokenizer.vocab}
    counts = {sym: 0 for sym in tokenizer.vocab}
    for word, vector in glove.items():
        if not word.isalpha():
            continue
        for sym in set(tokenizer.encode_word(word)):
            if sym in sums:
                sums[sym] += vector
                counts[sym] += 1

    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.05,
                        size=(len(tokenizer.vocab), dim)).astype(np.float32)
    covered = 0
    for sym, idx in tokenizer.vocab.items():
        if sym == "<pad>":
            matrix[idx] = 0.0
        elif counts[sym] > 0:
            matrix[idx] = (sums[sym] / counts[sym]).astype(np.float32)
            covered += 1
    # Rescale to the same overall std as Level 2's random init
    # (RandomNormal stddev=0.1). Raw GloVe vectors are several times
    # larger; unscaled, epoch-1 loss was 15.6 and training spent
    # epochs just shrinking embeddings instead of learning.
    covered_rows = matrix[[tokenizer.vocab[s] for s in tokenizer.vocab
                           if s != "<pad>" and counts[s] > 0]]
    scale = 0.1 / float(covered_rows.std())
    matrix = (matrix * scale).astype(np.float32)
    matrix[tokenizer.vocab["<pad>"]] = 0.0

    info = {
        "source": "GloVe wiki-gigaword (Wikipedia 2014 + Gigaword 5)",
        "init_rescale_to_std": 0.1,
        "url": GLOVE_URL,
        "dimension": dim,
        "glove_dimension": 100,
        "projection": "PCA 100d -> model dim" if dim != 100 else "none",
        "glove_words_used": len(glove),
        "bpe_symbols": len(tokenizer.vocab),
        "symbols_initialised_from_pretrained": covered,
        "coverage": covered / max(1, len(tokenizer.vocab) - 1),
    }
    return matrix, info
