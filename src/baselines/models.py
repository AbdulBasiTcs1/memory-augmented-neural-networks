"""Module 2: the 4 Lab 3 baseline architectures.

All four take the SAME input: the story flattened into one token sequence
with the question appended, padded to max_seq_len, and predict one answer
class. That shared, memory-less design is deliberate. It is exactly the
bottleneck the Lab 4 memory augmented model is built to remove: a baseline
must squeeze the whole story into one fixed vector, so the exact supporting
fact is easily lost, especially on Tasks 2 and 3.

Builders return an uncompiled Keras model with a shared signature:
    build_*(vocab_size, num_classes, max_seq_len=360, embedding_dim=64)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _inputs(vocab_size, max_seq_len, embedding_dim):
    inputs = keras.Input(shape=(max_seq_len,), dtype="int32", name="seq_ids")
    x = layers.Embedding(
        vocab_size, embedding_dim, mask_zero=True, name="embedding"
    )(inputs)
    return inputs, x


def build_textcnn(vocab_size, num_classes, max_seq_len=360, embedding_dim=64):
    """Baseline 1: TextCNN. Parallel 1D convolutions (kernel 3, 4, 5)."""
    inputs, x = _inputs(vocab_size, max_seq_len, embedding_dim)
    maskless = layers.Embedding(
        vocab_size, embedding_dim, name="embedding_nomask"
    )(inputs)
    branches = []
    for kernel in (3, 4, 5):
        conv = layers.Conv1D(128, kernel, activation="relu")(maskless)
        branches.append(layers.GlobalMaxPooling1D()(conv))
    x = layers.Concatenate()(branches)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_textcnn")


def build_lstm(vocab_size, num_classes, max_seq_len=360, embedding_dim=64):
    """Baseline 2: single LSTM over the flattened story and question."""
    inputs, x = _inputs(vocab_size, max_seq_len, embedding_dim)
    x = layers.LSTM(128)(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_lstm")


def build_bilstm(vocab_size, num_classes, max_seq_len=360, embedding_dim=64):
    """Baseline 3: bidirectional LSTM, mean of both directions' states."""
    inputs, x = _inputs(vocab_size, max_seq_len, embedding_dim)
    x = layers.Bidirectional(layers.LSTM(128))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_bilstm")


def build_transformer(vocab_size, num_classes, max_seq_len=360, embedding_dim=64):
    """Baseline 4: small Transformer encoder with learned positions."""
    inputs = keras.Input(shape=(max_seq_len,), dtype="int32", name="seq_ids")
    positions = tf.range(start=0, limit=max_seq_len, delta=1)
    tok = layers.Embedding(vocab_size, embedding_dim, name="token_embedding")(inputs)
    pos = layers.Embedding(max_seq_len, embedding_dim, name="pos_embedding")(positions)
    x = tok + pos
    block = layers.MultiHeadAttention(num_heads=4, key_dim=embedding_dim // 4)(x, x)
    x = layers.LayerNormalization()(x + block)
    ff = layers.Dense(256, activation="relu")(x)
    ff = layers.Dense(embedding_dim)(ff)
    x = layers.LayerNormalization()(x + ff)
    mask = layers.Lambda(lambda t: tf.not_equal(t, 0))(inputs)
    x = layers.GlobalAveragePooling1D()(
        layers.Lambda(lambda args: args[0] * tf.cast(args[1][..., None], "float32"))([x, mask])
    )
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_transformer")


BUILDERS = {
    "textcnn": build_textcnn,
    "lstm": build_lstm,
    "bilstm": build_bilstm,
    "transformer": build_transformer,
}
