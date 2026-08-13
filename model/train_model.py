"""
Train a MobileNetV2 transfer-learning classifier for waste images.

Expected data layout (ImageFolder-style):

    data/dataset/
        plastic/*.jpg
        organic/*.jpg
        recyclable/*.jpg
        hazardous/*.jpg

Usage:
    python model/train_model.py --data_dir data/dataset --epochs 15

Public datasets that fit this layout with minor relabeling:
    - TrashNet (glass/paper/cardboard/plastic/metal/trash)
    - TACO (Trash Annotations in Context)
Map their categories into the 4 target classes before training
(e.g. glass/metal/paper/cardboard -> recyclable; food waste -> organic;
batteries/chemicals/e-waste -> hazardous).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (224, 224)
CLASSES = ["plastic", "organic", "recyclable", "hazardous"]


def build_model(num_classes: int) -> tf.keras.Model:
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False  # freeze for initial training; unfreeze to fine-tune

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--fine_tune_epochs", type=int, default=5)
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).parent / "artifacts" / "waste_classifier.keras"),
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(
            f"Data dir {data_dir} not found. Populate it with "
            f"data/dataset/<class_name>/*.jpg for each of {CLASSES}."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_names=CLASSES,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_names=CLASSES,
    )

    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    model = build_model(num_classes=len(CLASSES))
    print(model.summary())

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]

    print("\n=== Phase 1: training classification head (base frozen) ===")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print("\n=== Phase 2: fine-tuning top layers of MobileNetV2 ===")
        # Find the MobileNetV2 base by type rather than a hardcoded layer
        # index — the index can shift between TensorFlow/Keras versions and
        # was causing an AttributeError here.
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break
        if base_model is None:
            raise RuntimeError(
                "Could not locate the MobileNetV2 base layer for fine-tuning. "
                "Model layers were: " + ", ".join(l.name for l in model.layers)
            )
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=callbacks
        )
    except Exception as e:
        print(f"\nFine-tuning phase failed with: {e}")
        print("Saving the phase-1 (frozen-base) model instead so this run isn't wasted.")

    model.save(out_path)
    print(f"\nSaved trained model to {out_path}")


if __name__ == "__main__":
    main()
