"""Module 4 (model): the proposed multi-hop external memory network.

Lab 4, built exactly to docs/lab4_design_brief.md (locked by Abdul on
2026-12-05). End-to-End Memory Network style (Sukhbaatar et al., 2015)
with the brief's two deliberate enhancements:

  1. Multi-hop attention with residual update and LayerNorm:
     u = LayerNorm(u + o) at every hop, so Tasks 2 and 3 can chain facts
     across 3 hops without the question vector drifting or collapsing.
  2. Positional encoding at two levels: the MemN2N word-position encoding
     inside each sentence embedding, and a learned sentence-position
     embedding added to every memory sentence vector, so the ORDER of the
     facts in the story is visible to the attention.

Inputs are the locked Lab 3 pipeline views, unchanged:
    mem_ids      (50, 12)  story as separate memory sentences
    question_ids (12,)     the question
Output: softmax over the 6 answer classes.

Keras 3 safety (the Lab 3 Transformer lesson, applied): no Lambda layers
anywhere, and every positional embedding lives inside a registered custom
layer whose sublayers are built in build(), so its weights are tracked,
trained and saved, and a saved checkpoint reloads with a plain
keras.models.load_model call (after importing this module, which is what
registers the custom layers).
"""

import numpy as np
import tensorflow as tf
from keras.saving import register_keras_serializable
from tensorflow import keras
from tensorflow.keras import layers

MAX_SENTENCES = 50
MAX_SENTENCE_LEN = 12
EMBEDDING_DIM = 64


@register_keras_serializable(package="mann_proposed")
class WordPositionalSum(layers.Layer):
    """Bag-of-words sentence embedding with MemN2N word-position encoding.

    Inputs: [embeddings (..., L, D), token ids (..., L)].
    Output: (..., D), the sum over word positions of PE(j) * emb(word_j),
    with pad tokens (id 0) contributing exactly zero. PE is the fixed
    MemN2N encoding PE(j, k) = (1 - j/L) - (k/D) * (1 - 2j/L), held as a
    non-trainable weight created in build(), so it is part of the graph,
    saved with the model, and identical after reload.
    """

    def __init__(self, sentence_len=MAX_SENTENCE_LEN, **kwargs):
        super().__init__(**kwargs)
        self.sentence_len = sentence_len

    def build(self, input_shapes):
        dim = input_shapes[0][-1]
        j = np.arange(1, self.sentence_len + 1, dtype=np.float32)[:, None]
        k = np.arange(1, dim + 1, dtype=np.float32)[None, :]
        pe = (1.0 - j / self.sentence_len) - (k / dim) * (
            1.0 - 2.0 * j / self.sentence_len
        )
        self.pe = self.add_weight(
            name="word_position_encoding",
            shape=(self.sentence_len, dim),
            initializer="zeros",
            trainable=False,
        )
        self.pe.assign(pe.astype(np.float32))
        super().build(input_shapes)

    def call(self, inputs):
        emb, ids = inputs
        word_mask = tf.cast(tf.not_equal(ids, 0), emb.dtype)[..., None]
        return tf.reduce_sum(emb * self.pe * word_mask, axis=-2)

    def compute_output_shape(self, input_shapes):
        emb_shape = input_shapes[0]
        return emb_shape[:-2] + emb_shape[-1:]

    def get_config(self):
        config = super().get_config()
        config.update({"sentence_len": self.sentence_len})
        return config


@register_keras_serializable(package="mann_proposed")
class SentenceMask(layers.Layer):
    """Float mask of the real memory sentences: 1.0 where a sentence has at
    least one non-pad token, else 0.0. Input (batch, 50, 12) token ids,
    output (batch, 50). No weights."""

    def call(self, ids):
        return tf.cast(tf.reduce_any(tf.not_equal(ids, 0), axis=-1), tf.float32)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1]


@register_keras_serializable(package="mann_proposed")
class AddSentencePosition(layers.Layer):
    """Adds a learned embedding of each sentence's position in the story
    (enhancement 2: fact order). The positional Embedding is a sublayer
    built in build(), the exact pattern that fixed the Lab 3 Transformer
    defect: a positional embedding applied to a constant range tensor from
    outside the layer would sit outside the graph, untrained and unsaved.
    """

    def __init__(self, max_sentences=MAX_SENTENCES,
                 embedding_dim=EMBEDDING_DIM, **kwargs):
        super().__init__(**kwargs)
        self.max_sentences = max_sentences
        self.embedding_dim = embedding_dim
        self.pos_embedding = layers.Embedding(
            max_sentences, embedding_dim, name="sentence_pos_embedding"
        )

    def build(self, input_shape):
        self.pos_embedding.build((None,))
        super().build(input_shape)

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[1], delta=1)
        return x + self.pos_embedding(positions)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update(
            {"max_sentences": self.max_sentences,
             "embedding_dim": self.embedding_dim}
        )
        return config


@register_keras_serializable(package="mann_proposed")
class MemoryHop(layers.Layer):
    """One hop of attention over the external memory.

    p = softmax(u . A) over the real sentences only (padding slots are
    masked to -1e9 before the softmax), o = sum_i p_i * C_i, and the
    update is u = LayerNorm(u + o). With use_layernorm=False the update is
    the plain u = u + o of ablation variant C. attend() is a separate
    method so src/inference.py can recover the final hop's attention
    weights, the model's supporting-fact explanation, from a loaded
    checkpoint without any extra output head.
    """

    def __init__(self, use_layernorm=True, **kwargs):
        super().__init__(**kwargs)
        self.use_layernorm = use_layernorm
        self.ln = layers.LayerNormalization() if use_layernorm else None

    def build(self, input_shapes):
        if self.ln is not None:
            self.ln.build(input_shapes[0])
        super().build(input_shapes)

    def attend(self, u, memory_a, memory_c, sentence_mask):
        scores = tf.reduce_sum(memory_a * u[:, None, :], axis=-1)
        scores = scores + (1.0 - sentence_mask) * (-1e9)
        p = tf.nn.softmax(scores, axis=-1)
        o = tf.reduce_sum(memory_c * p[..., None], axis=1)
        u_new = self.ln(u + o) if self.ln is not None else u + o
        return u_new, p

    def call(self, inputs):
        u, memory_a, memory_c, sentence_mask = inputs
        u_new, _ = self.attend(u, memory_a, memory_c, sentence_mask)
        return u_new

    def compute_output_shape(self, input_shapes):
        return input_shapes[0]

    def get_config(self):
        config = super().get_config()
        config.update({"use_layernorm": self.use_layernorm})
        return config


def build_memory_network(vocab_size, num_classes, embedding_dim=EMBEDDING_DIM,
                         max_sentences=MAX_SENTENCES,
                         max_sentence_len=MAX_SENTENCE_LEN, num_hops=3,
                         use_layernorm=True, dropout_rate=0.3,
                         name="proposed_memory_network"):
    """The proposed model (uncompiled). Variant B is num_hops=1, variant C
    is use_layernorm=False; everything else is shared with the full model.
    """
    mem_in = keras.Input(
        shape=(max_sentences, max_sentence_len), dtype="int32", name="mem_ids"
    )
    q_in = keras.Input(
        shape=(max_sentence_len,), dtype="int32", name="question_ids"
    )
    sentence_mask = SentenceMask(name="sentence_mask")(mem_in)

    emb_a = layers.Embedding(vocab_size, embedding_dim,
                             name="memory_input_embedding")
    emb_c = layers.Embedding(vocab_size, embedding_dim,
                             name="memory_output_embedding")
    emb_q = layers.Embedding(vocab_size, embedding_dim,
                             name="question_embedding")
    word_sum = WordPositionalSum(max_sentence_len, name="word_positional_sum")

    memory_a = word_sum([emb_a(mem_in), mem_in])
    memory_c = word_sum([emb_c(mem_in), mem_in])
    u = word_sum([emb_q(q_in), q_in])

    add_position = AddSentencePosition(
        max_sentences, embedding_dim, name="sentence_position"
    )
    memory_a = add_position(memory_a)
    memory_c = add_position(memory_c)

    for hop in range(1, num_hops + 1):
        u = MemoryHop(use_layernorm=use_layernorm, name=f"hop_{hop}")(
            [u, memory_a, memory_c, sentence_mask]
        )
    u = layers.Dropout(dropout_rate)(u)
    outputs = layers.Dense(num_classes, activation="softmax", name="answer")(u)
    return keras.Model([mem_in, q_in], outputs, name=name)


def _run_hops(model, mem_ids, question_ids):
    """Walk every hop of a built or loaded proposed model through its own
    layers and collect each hop's attention weights, in hop order."""
    mem = np.asarray(mem_ids)
    q = np.asarray(question_ids)
    mask = model.get_layer("sentence_mask")(mem)
    word_sum = model.get_layer("word_positional_sum")
    memory_a = word_sum(
        [model.get_layer("memory_input_embedding")(mem), mem]
    )
    memory_c = word_sum(
        [model.get_layer("memory_output_embedding")(mem), mem]
    )
    u = word_sum([model.get_layer("question_embedding")(q), q])
    add_position = model.get_layer("sentence_position")
    memory_a = add_position(memory_a)
    memory_c = add_position(memory_c)
    attentions = []
    hop = 1
    while True:
        try:
            layer = model.get_layer(f"hop_{hop}")
        except ValueError:
            break
        u, p = layer.attend(u, memory_a, memory_c, mask)
        attentions.append(np.asarray(p))
        hop += 1
    return attentions


def final_hop_attention(model, mem_ids, question_ids):
    """Final hop attention weights (batch, 50) from a built or loaded
    proposed model, recomputed through the model's own layers. Used by the
    evaluation and inference code for the supporting-fact explanation.
    """
    return _run_hops(model, mem_ids, question_ids)[-1]


def hop_attentions(model, mem_ids, question_ids):
    """Attention weights of EVERY hop, shape (num_hops, batch, 50), in hop
    order. The Week 3 web app uses this to animate how the model's focus
    moves across the memory from hop 1 to the final hop.
    """
    return np.stack(_run_hops(model, mem_ids, question_ids), axis=0)
