"""Level 2 model: subword memory network with a copy (pointer) head.

Two changes from the Lab 4 model, both aimed at unseen words:

  1. Subword input. Every word is encoded as BPE pieces (see bpe.py)
     and the word vector is the mean of its piece embeddings. Awais,
     Maaz and Abbas get different vectors; a never-seen word like
     "mosque" still gets a real encoding from its pieces. There is
     no <unk> anywhere.

  2. Copy output. Instead of a softmax over fixed answer classes,
     the model scores every word position in the story and points
     at one. The answer is that word, copied from the facts. A place
     the model has never seen in training, like "stadium", becomes
     sayable the moment it appears in a story.

The reasoning core is deliberately the same as Lab 4: 3 memory hops
with residual + LayerNorm and positional encodings (imported from
src.proposed_model, not edited). Only the input encoding and the
output head are new.
"""

import numpy as np
import tensorflow as tf
from keras.saving import register_keras_serializable
from tensorflow import keras
from tensorflow.keras import layers

from src.generalised.entities import tokenize
from src.proposed_model import (
    AddSentencePosition,
    MemoryHop,
    WordPositionalSum,
)

MAX_SENTENCES = 50
MAX_SENTENCE_LEN = 12
MAX_PIECES = 4
EMBEDDING_DIM = 64


@register_keras_serializable(package="mann_generalised")
class SubwordWordSum(layers.Layer):
    """Mean of subword embeddings per word.

    Input (..., P, D) piece embeddings + (..., P) piece ids.
    Output (..., D). Pad pieces (id 0) contribute nothing; a word
    with no pieces maps to the zero vector.
    """

    def call(self, inputs):
        emb, ids = inputs
        mask = tf.cast(tf.not_equal(ids, 0), emb.dtype)[..., None]
        total = tf.reduce_sum(emb * mask, axis=-2)
        count = tf.maximum(tf.reduce_sum(mask, axis=-2), 1.0)
        return total / count

    def compute_output_shape(self, input_shapes):
        return input_shapes[0][:-2] + input_shapes[0][-1:]


@register_keras_serializable(package="mann_generalised")
class WordPresent(layers.Layer):
    """1 where a word has at least one subword piece, else 0.
    Input (batch, 50, 12, P) piece ids, output (batch, 50, 12)."""

    def call(self, ids):
        return tf.cast(tf.reduce_any(tf.not_equal(ids, 0), axis=-1),
                       tf.int32)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1]


@register_keras_serializable(package="mann_generalised")
class SentencePresent(layers.Layer):
    """1.0 where a sentence has at least one word, else 0.0.
    Input (batch, 50, 12) word-present flags, output (batch, 50)."""

    def call(self, word_present):
        return tf.cast(
            tf.reduce_any(tf.not_equal(word_present, 0), axis=-1),
            tf.float32)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1]


@register_keras_serializable(package="mann_generalised")
class CopyHead(layers.Layer):
    """Pointer over story word positions.

    Inputs: [u (batch, D), keys (batch, 50, 12, D),
             word_present (batch, 50, 12)]
    Output: logits (batch, 50*12), pad positions masked to -1e9.
    A learned temperature scales the dot products; fixed
    1/sqrt(dim) scaling starved the softmax of gradient here
    (measured: loss stuck at 2.29), because u is LayerNorm output
    and keys project mean-subword embeddings, so raw scores are
    already small.
    """

    def build(self, input_shapes):
        self.temperature = self.add_weight(
            name="copy_temperature", shape=(),
            initializer=keras.initializers.Constant(8.0),
            trainable=True)
        super().build(input_shapes)

    def call(self, inputs):
        u, keys, word_present = inputs
        scores = tf.reduce_sum(keys * u[:, None, None, :], axis=-1)
        scores = scores * self.temperature
        mask = tf.cast(word_present, scores.dtype)
        scores = scores + (1.0 - mask) * (-1e9)
        return tf.reshape(scores, [tf.shape(scores)[0], -1])

    def compute_output_shape(self, input_shapes):
        return (input_shapes[0][0], MAX_SENTENCES * MAX_SENTENCE_LEN)


def build_copy_network(bpe_vocab_size, embedding_dim=EMBEDDING_DIM,
                       num_hops=3, dropout_rate=0.1,
                       embedding_initializer=None,
                       name="level2_copy_memory_network"):
    """The Level 2/3 model (uncompiled). Level 3 passes a pretrained
    embedding_initializer; everything else is identical."""
    mem_in = keras.Input(
        shape=(MAX_SENTENCES, MAX_SENTENCE_LEN, MAX_PIECES),
        dtype="int32", name="mem_sub_ids")
    q_in = keras.Input(
        shape=(MAX_SENTENCE_LEN, MAX_PIECES),
        dtype="int32", name="question_sub_ids")

    # Separate A / C / question subword embeddings, exactly like the
    # Lab 4 model. A shared embedding + linear projections was tried
    # first and barely learned (val loss stuck ~1.46); separate
    # embeddings overfit a test batch to 94.5% answer accuracy in
    # 40 steps vs 66.4% shared. Level 3 initialises all three from
    # the same pretrained matrix.
    init = (embedding_initializer
            or keras.initializers.RandomNormal(stddev=0.1))
    emb_a = layers.Embedding(bpe_vocab_size, embedding_dim,
                             name="memory_input_embedding",
                             embeddings_initializer=init)
    emb_c = layers.Embedding(bpe_vocab_size, embedding_dim,
                             name="memory_output_embedding",
                             embeddings_initializer=init)
    emb_q = layers.Embedding(bpe_vocab_size, embedding_dim,
                             name="question_embedding",
                             embeddings_initializer=init)
    word_sum = SubwordWordSum(name="subword_word_sum")
    mem_a_words = word_sum([emb_a(mem_in), mem_in])   # (B,50,12,D)
    mem_c_words = word_sum([emb_c(mem_in), mem_in])   # (B,50,12,D)
    q_words = word_sum([emb_q(q_in), q_in])          # (B,12,D)

    word_present = WordPresent(name="word_present")(mem_in)
    q_present = WordPresent(name="question_word_present")(q_in)
    sentence_mask = SentencePresent(name="sentence_mask")(word_present)

    positional = WordPositionalSum(MAX_SENTENCE_LEN,
                                   name="word_positional_sum")
    memory_a = positional([mem_a_words, word_present])
    memory_c = positional([mem_c_words, word_present])
    u = positional([q_words, q_present])

    add_position = AddSentencePosition(
        MAX_SENTENCES, embedding_dim, name="sentence_position")
    memory_a = add_position(memory_a)
    memory_c = add_position(memory_c)

    for hop in range(1, num_hops + 1):
        u = MemoryHop(use_layernorm=True, name=f"hop_{hop}")(
            [u, memory_a, memory_c, sentence_mask])
    u = layers.Dropout(dropout_rate)(u)

    logits = CopyHead(name="copy_logits")(
        [u, mem_c_words, word_present])
    return keras.Model([mem_in, q_in], logits, name=name)


def answer_mask_loss(answer_mask, logits):
    """Copy loss with credit for any occurrence of the answer word.

    The story often mentions the answer place several times; forcing
    the pointer onto one arbitrary occurrence wastes gradient and
    caps position accuracy below answer accuracy. This loss is
    -log(total softmax probability on positions whose word equals
    the answer), which optimises exactly what evaluation measures.
    """
    log_probs = tf.nn.log_softmax(logits, axis=-1)
    # logsumexp over answer positions only
    masked = log_probs + (1.0 - answer_mask) * (-1e9)
    return -tf.reduce_logsumexp(masked, axis=-1)


# ------------------------------------------------------------- encoding
def windowed_story_tokens(sample):
    """Tokenised story sentences inside the 50-sentence memory window."""
    return [tokenize(sent)[:MAX_SENTENCE_LEN]
            for sent in sample["story"][-MAX_SENTENCES:]]


def answer_position(sample):
    """Flat word position (sentence * 12 + word) of the answer word in
    the windowed story, preferring a supporting sentence. -1 if the
    answer word does not occur in the window."""
    sentences = windowed_story_tokens(sample)
    offset = max(0, len(sample["story"]) - MAX_SENTENCES)
    supporting = [s - 1 - offset for s in sample.get("supporting", [])
                  if 0 <= s - 1 - offset < len(sentences)]
    for idx in reversed(supporting):
        if sample["answer"] in sentences[idx]:
            return idx * MAX_SENTENCE_LEN + sentences[idx].index(
                sample["answer"])
    found = -1
    for i, tokens in enumerate(sentences):
        if sample["answer"] in tokens:
            found = i * MAX_SENTENCE_LEN + tokens.index(sample["answer"])
    return found


class CopyBatchEncoder:
    """Encodes samples into subword-id batches on the fly.

    Pre-tokenises stories once and caches BPE ids per word, so batch
    encoding during training is just array filling.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._word_ids = {}

    def word_ids(self, word):
        if word not in self._word_ids:
            self._word_ids[word] = self.tokenizer.encode_word_ids(
                word, max_pieces=MAX_PIECES)
        return self._word_ids[word]

    def encode(self, samples):
        n = len(samples)
        mem = np.zeros((n, MAX_SENTENCES, MAX_SENTENCE_LEN, MAX_PIECES),
                       dtype=np.int32)
        question = np.zeros((n, MAX_SENTENCE_LEN, MAX_PIECES),
                            dtype=np.int32)
        labels = np.full(n, -1, dtype=np.int32)
        answer_mask = np.zeros(
            (n, MAX_SENTENCES * MAX_SENTENCE_LEN), dtype=np.float32)
        for i, sample in enumerate(samples):
            for j, tokens in enumerate(windowed_story_tokens(sample)):
                for k, token in enumerate(tokens):
                    ids = self.word_ids(token)
                    mem[i, j, k, :len(ids)] = ids
                    if token == sample["answer"]:
                        answer_mask[i, j * MAX_SENTENCE_LEN + k] = 1.0
            for k, token in enumerate(
                    tokenize(sample["question"])[:MAX_SENTENCE_LEN]):
                ids = self.word_ids(token)
                question[i, k, :len(ids)] = ids
            labels[i] = answer_position(sample)
        return mem, question, labels, answer_mask

    def decode_prediction(self, sample, flat_position):
        sentences = windowed_story_tokens(sample)
        sent_idx = flat_position // MAX_SENTENCE_LEN
        word_idx = flat_position % MAX_SENTENCE_LEN
        if sent_idx < len(sentences) and word_idx < len(sentences[sent_idx]):
            return sentences[sent_idx][word_idx]
        return ""
