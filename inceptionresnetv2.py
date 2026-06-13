"""
Knee Osteoarthritis Classification
Model: InceptionResNetV2
Activation Function Schemes: AFS-1, AFS-2, AFS-3
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
IMG_SIZE    = (299, 299)   # InceptionResNetV2 native input size
BATCH_SIZE  = 32
EPOCHS      = 50
NUM_CLASSES = 5
LR          = 1e-4

TRAIN_DIR = "data/train"
VAL_DIR   = "data/val"
TEST_DIR  = "data/test"

AFS = {
    "AFS1": ["elu",   "swish", "relu"],
    "AFS2": ["swish", "relu",  "elu"],
    "AFS3": ["relu",  "elu",   "swish"],
}

# ─────────────────────────────────────────────
#  DATA GENERATORS
# ─────────────────────────────────────────────
def get_generators():
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=True,
    )
    val_gen = val_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False,
    )
    test_gen = val_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False,
    )
    return train_gen, val_gen, test_gen


# ─────────────────────────────────────────────
#  MODEL BUILDER
# ─────────────────────────────────────────────
def build_model(afs_name):
    act1, act2, act3 = AFS[afs_name]

    base = InceptionResNetV2(weights="imagenet", include_top=False,
                             input_tensor=Input(shape=(*IMG_SIZE, 3)))
    base.trainable = False

    x = Flatten()(base.output)
    x = Dense(1024, activation=act1)(x)
    x = Dense(512,  activation=act2)(x)
    x = Dense(256,  activation=act3)(x)
    out = Dense(NUM_CLASSES, activation="sigmoid")(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────
def train(afs_name, train_gen, val_gen):
    print(f"\n{'='*50}")
    print(f"  InceptionResNetV2 | {afs_name}  ({' → '.join(AFS[afs_name])} → sigmoid)")
    print(f"{'='*50}")

    model = build_model(afs_name)
    save_path = f"saved_models/InceptionResNetV2_{afs_name}.h5"
    os.makedirs("saved_models", exist_ok=True)

    callbacks = [
        ModelCheckpoint(save_path, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=4, min_lr=1e-7, verbose=1),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    return model, history


# ─────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────
def evaluate(model, test_gen, afs_name):
    test_gen.reset()
    preds = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes
    labels = list(test_gen.class_indices.keys())

    print(f"\n── InceptionResNetV2 {afs_name} | Classification Report ──")
    print(classification_report(y_true, y_pred, target_names=labels))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


# ─────────────────────────────────────────────
#  PLOT
# ─────────────────────────────────────────────
def plot_history(history, afs_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train")
        ax.plot(history.history[metric[1]], label="Val")
        ax.set_title(f"InceptionResNetV2 {afs_name} – {title}")
        ax.set_xlabel("Epoch")
        ax.legend()
    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig(f"results/InceptionResNetV2_{afs_name}.png", dpi=150)
    plt.close()
    print(f"Plot saved → results/InceptionResNetV2_{afs_name}.png")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    train_gen, val_gen, test_gen = get_generators()

    for afs_name in AFS:
        model, history = train(afs_name, train_gen, val_gen)
        evaluate(model, test_gen, afs_name)
        plot_history(history, afs_name)
