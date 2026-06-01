import os, sys
os.environ["PYTHONIOENCODING"] = "utf-8"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

"""
train_cnn.py
============
Trains a CNN from scratch on CIFAR-10 for 20 epochs.
Saves model weights, training history, and evaluation metrics.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ─── Config ───────────────────────────────────────────────────────────────────
EPOCHS      = 20
BATCH_SIZE  = 64
IMG_SIZE    = 32
NUM_CLASSES = 10
SAVE_DIR    = "models"
PLOT_DIR    = "plots"

CLASSES = ["airplane","automobile","bird","cat","deer",
           "dog","frog","horse","ship","truck"]

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ─── Data ─────────────────────────────────────────────────────────────────────
print("[INFO] Loading CIFAR-10 ...")
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Normalise to [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

# One-hot labels
y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASSES)
y_test_oh  = keras.utils.to_categorical(y_test,  NUM_CLASSES)

print(f"   Train: {x_train.shape}   Test: {x_test.shape}")

# ─── Model ────────────────────────────────────────────────────────────────────
def build_cnn(input_shape=(32, 32, 3), num_classes=10):
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="custom_cnn")
    return model


model = build_cnn()
model.summary()

# ─── Compile & Callbacks ──────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy",
                                      factor=0.5, patience=3,
                                      min_lr=1e-6, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_accuracy",
                                  patience=8, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(
        os.path.join(SAVE_DIR, "cnn_best.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1),
]

# ─── Data Augmentation ────────────────────────────────────────────────────────
datagen = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
)
datagen.fit(x_train)

# ─── Train ────────────────────────────────────────────────────────────────────
print("\n[START] Training CNN from scratch ...\n")
history = model.fit(
    datagen.flow(x_train, y_train_oh, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(x_test, y_test_oh),
    callbacks=callbacks,
    verbose=1,
)

# ─── Evaluate ─────────────────────────────────────────────────────────────────
print("\n[EVAL] Evaluating ...")
loss, acc = model.evaluate(x_test, y_test_oh, verbose=0)
print(f"   Test Accuracy : {acc*100:.2f}%")
print(f"   Test Loss     : {loss:.4f}")

y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
y_true = y_test.flatten()

report = classification_report(y_true, y_pred, target_names=CLASSES)
print("\nClassification Report:\n", report)

# ─── Save metrics ─────────────────────────────────────────────────────────────
metrics = {
    "cnn_test_accuracy": float(acc),
    "cnn_test_loss":     float(loss),
    "history": {
        "accuracy":     [float(v) for v in history.history["accuracy"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
        "loss":         [float(v) for v in history.history["loss"]],
        "val_loss":     [float(v) for v in history.history["val_loss"]],
    }
}
with open(os.path.join(SAVE_DIR, "cnn_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# ─── Plots ────────────────────────────────────────────────────────────────────
epochs_range = range(1, len(history.history["accuracy"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0d1117")

for ax in axes:
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

axes[0].plot(epochs_range, history.history["accuracy"],     color="#58a6ff", lw=2, label="Train")
axes[0].plot(epochs_range, history.history["val_accuracy"], color="#3fb950", lw=2, label="Validation", linestyle="--")
axes[0].set_title("CNN – Accuracy",  fontsize=13, fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
axes[0].legend(facecolor="#21262d", labelcolor="white")
axes[0].grid(True, color="#30363d", alpha=0.6)

axes[1].plot(epochs_range, history.history["loss"],     color="#f85149", lw=2, label="Train")
axes[1].plot(epochs_range, history.history["val_loss"], color="#d29922", lw=2, label="Validation", linestyle="--")
axes[1].set_title("CNN – Loss",  fontsize=13, fontweight="bold")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
axes[1].legend(facecolor="#21262d", labelcolor="white")
axes[1].grid(True, color="#30363d", alpha=0.6)

plt.suptitle("Custom CNN — Training Curves (CIFAR-10)",
             fontsize=15, fontweight="bold", color="white", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "cnn_training_curves.png"),
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print(f"\n[OK] Training curves saved -> {PLOT_DIR}/cnn_training_curves.png")

# ─── Confusion matrix ─────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
fig2, ax2 = plt.subplots(figsize=(10, 8))
fig2.patch.set_facecolor("#0d1117")
ax2.set_facecolor("#161b22")

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=ax2, linewidths=0.5, linecolor="#30363d",
            annot_kws={"size": 9})

ax2.set_title("CNN — Confusion Matrix", color="white",
              fontsize=14, fontweight="bold")
ax2.set_xlabel("Predicted", color="white")
ax2.set_ylabel("Actual",    color="white")
ax2.tick_params(colors="white")
plt.setp(ax2.get_xticklabels(), color="white", rotation=45, ha="right")
plt.setp(ax2.get_yticklabels(), color="white", rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "cnn_confusion_matrix.png"),
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print(f"[OK] Confusion matrix saved -> {PLOT_DIR}/cnn_confusion_matrix.png")

# Also save the model in SavedModel format for Streamlit
model.save(os.path.join(SAVE_DIR, "cnn_model.keras"))
print(f"\n[OK] Model saved -> {SAVE_DIR}/cnn_model.keras")
print(f"\n[DONE] CNN Training Complete!  Test Accuracy = {acc*100:.2f}%")
