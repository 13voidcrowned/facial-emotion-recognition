"""Keras neural network architectures and legacy checkpoint recovery helpers."""

from __future__ import annotations

from pathlib import Path

import h5py

from fer.config import EMOTION_LABELS, ensure_writable_keras_home


def _import_tf():
    ensure_writable_keras_home()
    import tensorflow as tf

    return tf


def build_emotion_cnn(
    input_shape: tuple[int, int, int] = (48, 48, 1),
    num_classes: int = len(EMOTION_LABELS),
    dropout_rate: float = 0.5,
):
    """Build the 3-block Conv-BN-MaxPool CNN trained on grayscale facial crops."""
    tf = _import_tf()
    layers = tf.keras.layers
    models = tf.keras.models

    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Conv2D(256, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="fer_emotion_cnn",
    )


def build_mobilenetv2_classifier(
    input_shape: tuple[int, int, int] = (96, 96, 3),
    num_classes: int = len(EMOTION_LABELS),
    weights: str | None = "imagenet",
    dropout_rate: float = 0.5,
    trainable_backbone_layers: int = 0,
):
    """Build a Keras 3 compatible MobileNetV2 emotion classifier without TFOpLambda."""
    tf = _import_tf()
    layers = tf.keras.layers
    models = tf.keras.models

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    set_mobilenetv2_trainable_layers(base_model, trainable_backbone_layers)

    inputs = layers.Input(shape=input_shape, name="input_2")
    # MobileNetV2 expects pixel values scaled to [-1, 1] from [0, 255].
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = layers.Dense(256, activation="relu", name="dense")(x)
    x = layers.BatchNormalization(name="batch_normalization")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="dense_1")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="fer_mobilenetv2")


def set_mobilenetv2_trainable_layers(base_model, trainable_backbone_layers: int) -> None:
    """Unfreeze the top ``trainable_backbone_layers`` while keeping BatchNorm layers frozen."""
    if trainable_backbone_layers <= 0:
        base_model.trainable = False
        return

    tf = _import_tf()
    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - trainable_backbone_layers)
    for idx, layer in enumerate(base_model.layers):
        if idx < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def _extract_sublayer_weights(sub_group: h5py.Group, layer_weights: list) -> list:
    keys = list(sub_group.keys())
    extracted = []
    for weight_var in layer_weights:
        base_name = weight_var.name.split("/")[-1].split(":")[0]
        matches = [key for key in keys if key.split(":")[0] == base_name]
        if not matches and base_name == "kernel":
            matches = [key for key in keys if "depthwise_kernel" in key]
        if not matches:
            raise KeyError(f"Could not locate HDF5 weight '{base_name}' among {keys}")
        extracted.append(sub_group[matches[0]][()])
    return extracted


def recover_mobilenetv2_from_legacy_h5(
    h5_path: str | Path,
    num_classes: int = len(EMOTION_LABELS),
):
    """Recover a Keras 2 MobileNetV2 ``.h5`` model containing ``TFOpLambda`` into Keras 3.

    Legacy ``tf.keras.applications.mobilenet_v2.preprocess_input`` serialized ``TFOpLambda``
    layers that Keras 3 rejects on ``load_model``. This helper rebuilds the identical graph with
    ``layers.Rescaling`` and transfers all backbone and head weights from the HDF5 groups.
    """
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"Legacy MobileNetV2 file not found: {path}")

    model = build_mobilenetv2_classifier(
        input_shape=(96, 96, 3),
        num_classes=num_classes,
        weights=None,
    )
    base_model = next(layer for layer in model.layers if layer.name.startswith("mobilenetv2_"))

    with h5py.File(path, "r") as handle:
        if "model_weights" not in handle:
            raise ValueError(f"Missing 'model_weights' group in {path}")
        weights_root = handle["model_weights"]

        for head_layer_name in ("dense", "batch_normalization", "dense_1"):
            group = weights_root[head_layer_name]
            weight_names = [
                w.decode() if isinstance(w, bytes) else w for w in group.attrs["weight_names"]
            ]
            model.get_layer(head_layer_name).set_weights([group[w][()] for w in weight_names])

        backbone_group = weights_root[base_model.name]
        for sublayer in base_model.layers:
            if sublayer.name in backbone_group and sublayer.weights:
                sub_group = backbone_group[sublayer.name]
                sublayer.set_weights(_extract_sublayer_weights(sub_group, sublayer.weights))

    return model
