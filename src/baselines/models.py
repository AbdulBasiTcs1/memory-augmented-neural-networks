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
from keras.saving import register_keras_serializable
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


@register_keras_serializable(package="mann_baselines")
class IdMask(layers.Layer):
    """Boolean mask of non-pad positions: output = (ids != 0).

    Replaces a Lambda layer, whose output shape Keras 3 cannot infer on
    reload, which made the saved Transformer checkpoint unloadable. The
    operation is identical; the layer has no weights.
    """

    def call(self, inputs):
        return tf.not_equal(inputs, 0)

    def compute_output_shape(self, input_shape):
        return input_shape


@register_keras_serializable(package="mann_baselines")
class MaskedMean(layers.Layer):
    """Mean over time of x after zeroing pad positions, divided by the full
    sequence length. Identical math to the Lambda + GlobalAveragePooling1D
    pair it replaces; the layer has no weights."""

    def call(self, inputs):
        x, mask = inputs
        m = tf.cast(mask[..., None], x.dtype)
        seq_len = tf.cast(tf.shape(x)[1], x.dtype)
        return tf.reduce_sum(x * m, axis=1) / seq_len

    def compute_output_shape(self, input_shapes):
        return (input_shapes[0][0], input_shapes[0][2])


@register_keras_serializable(package="mann_baselines")
class AddPositionalEmbedding(layers.Layer):
    """Adds a learned positional embedding to a token embedding sequence.

    The positional Embedding must live inside this layer: applying an
    Embedding layer to a constant tf.range tensor (the obvious way to
    write it) leaves the layer outside the model graph in Keras 3, so
    its weights are never trained and never saved, and a reloaded
    checkpoint silently uses different random positions. As a sublayer
    here, the weights are tracked, trained and saved like any other.
    """

    def __init__(self, max_len, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.pos_embedding = layers.Embedding(
            max_len, embedding_dim, name="pos_embedding"
        )

    def build(self, input_shape):
        # Build the sublayer now: without this, deserialization finds
        # pos_embedding unbuilt and refuses to assign its saved weights.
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
            {"max_len": self.max_len, "embedding_dim": self.embedding_dim}
        )
        return config


def build_transformer(vocab_size, num_classes, max_seq_len=360, embedding_dim=64):
    """Baseline 4: small Transformer encoder with learned positions."""
    inputs = keras.Input(shape=(max_seq_len,), dtype="int32", name="seq_ids")
    tok = layers.Embedding(vocab_size, embedding_dim, name="token_embedding")(inputs)
    x = AddPositionalEmbedding(
        max_seq_len, embedding_dim, name="add_positional_embedding"
    )(tok)
    block = layers.MultiHeadAttention(num_heads=4, key_dim=embedding_dim // 4)(x, x)
    x = layers.LayerNormalization()(x + block)
    ff = layers.Dense(256, activation="relu")(x)
    ff = layers.Dense(embedding_dim)(ff)
    x = layers.LayerNormalization()(x + ff)
    mask = IdMask(name="id_mask")(inputs)
    x = MaskedMean(name="masked_mean")([x, mask])
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_transformer")


BUILDERS = {
    "textcnn": build_textcnn,
    "lstm": build_lstm,
    "bilstm": build_bilstm,
    "transformer": build_transformer,
}
