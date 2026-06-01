import os, sys
os.environ["PYTHONIOENCODING"] = "utf-8"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

"""
train_mobilenet.py
==================
Fine-tunes MobileNetV2 (pre-trained on ImageNet) on CIFAR-10.
Images are upscaled to 96×96 so MobileNetV2 receives sensible input.
Saves model, metrics, and comparison plots.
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
EPOCHS_HEAD  = 10     # train only the custom head
EPOCHS_FINE  = 10     # fine-tune last few blocks of MobileNetV2
BATCH_SIZE   = 32
IMG_SIZE     = 96     # MobileNetV2 min = 32, but 96 works well for CIFAR
NUM_CLASSES  = 10
SAVE_DIR     = "models"
PLOT_DIR     = "plots"

CLASSES = ["airplane","automobile","bird","cat","deer",
           "dog","frog","horse","ship","truck"]

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ─── Data ─────────────────────────────────────────────────────────────────────
print("[INFO] Loading & upscaling CIFAR-10 ...")
(x_train_raw, y_train), (x_test_raw, y_test) = keras.datasets.cifar10.load_data()

# Upscale 32→96 using tf.image.resize (vectorised)
def preprocess(images, size=IMG_SIZE):
    imgs = tf.cast(images, tf.float32)
    imgs = tf.image.resize(imgs, [size, size])
    imgs = keras.applications.mobilenet_v2.preprocess_input(imgs)  # scale to [-1,1]
    return imgs.numpy()

# Process in chunks to avoid OOM
def preprocess_chunks(images, size=IMG_SIZE, chunk=2000):
    out = []
    for i in range(0, len(images), chunk):
        out.append(preprocess(images[i:i+chunk], size))
        print(f"   processed {min(i+chunk, len(images))}/{len(images)} ...")
    return np.concatenate(out, axis=0)

x_train = preprocess_chunks(x_train_raw)
x_test  = preprocess_chunks(x_test_raw)

y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASSES)
y_test_oh  = keras.utils.to_categorical(y_test,  NUM_CLASSES)

print(f"   Train shape: {x_train.shape}  Test shape: {x_test.shape}")

# ─── Build Model ──────────────────────────────────────────────────────────────
def build_mobilenet_model(img_size=96, num_classes=10):
    base = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False   # freeze base initially

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="mobilenetv2_transfer")
    return model, base


model, base_model = build_mobilenet_model(IMG_SIZE, NUM_CLASSES)
model.summary()

# ─── Phase 1 : Train only the head ────────────────────────────────────────────
print("\n[START] Phase 1: Training custom head (base frozen) ...\n")
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# Augmentation (using tf.keras layers — compatible with any TF version)
augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
], name="augmentation")

@tf.function
def augment_batch(images, labels):
    return augmentation(images, training=True), labels

train_ds = (
    tf.data.Dataset.from_tensor_slices((x_train, y_train_oh))
    .shuffle(10000)
    .batch(BATCH_SIZE)
    .map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    tf.data.Dataset.from_tensor_slices((x_test, y_test_oh))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

callbacks_phase1 = [
    keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5,
                                      patience=3, min_lr=1e-6, verbose=1),
    keras.callbacks.ModelCheckpoint(
        os.path.join(SAVE_DIR, "mobilenet_best.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1),
]

history1 = model.fit(
    train_ds,
    epochs=EPOCHS_HEAD,
    validation_data=val_ds,
    callbacks=callbacks_phase1,
    verbose=1,
)

# ─── Phase 2 : Fine-tune last 30 layers ───────────────────────────────────────
print("\n[TUNE] Phase 2: Fine-tuning last 30 layers of MobileNetV2 ...\n")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),   # very small LR for fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_phase2 = [
    keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5,
                                      patience=3, min_lr=1e-7, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6,
                                  restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(
        os.path.join(SAVE_DIR, "mobilenet_best.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1),
]

history2 = model.fit(
    train_ds,
    epochs=EPOCHS_FINE,
    validation_data=val_ds,
    callbacks=callbacks_phase2,
    verbose=1,
)

# ─── Merge histories ──────────────────────────────────────────────────────────
def merge_hist(h1, h2, key):
    return h1.history[key] + h2.history[key]

all_acc     = merge_hist(history1, history2, "accuracy")
all_val_acc = merge_hist(history1, history2, "val_accuracy")
all_loss    = merge_hist(history1, history2, "loss")
all_val_loss= merge_hist(history1, history2, "val_loss")

# ─── Evaluate ─────────────────────────────────────────────────────────────────
print("\n[EVAL] Evaluating ...")
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"   Test Accuracy : {acc*100:.2f}%")
print(f"   Test Loss     : {loss:.4f}")

y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
y_true = y_test.flatten()

report = classification_report(y_true, y_pred, target_names=CLASSES)
print("\nClassification Report:\n", report)

# ─── Save metrics ─────────────────────────────────────────────────────────────
# Load existing CNN metrics if present to append
metrics_path = os.path.join(SAVE_DIR, "mobilenet_metrics.json")
metrics = {
    "mobilenet_test_accuracy": float(acc),
    "mobilenet_test_loss":     float(loss),
    "history": {
        "accuracy":     [float(v) for v in all_acc],
        "val_accuracy": [float(v) for v in all_val_acc],
        "loss":         [float(v) for v in all_loss],
        "val_loss":     [float(v) for v in all_val_loss],
    }
}
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

# ─── Training curves ──────────────────────────────────────────────────────────
epochs_range = range(1, len(all_acc) + 1)
phase_split  = EPOCHS_HEAD + 0.5   # vertical line between phases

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

axes[0].plot(epochs_range, all_acc,     color="#58a6ff", lw=2, label="Train")
axes[0].plot(epochs_range, all_val_acc, color="#3fb950", lw=2, label="Validation", linestyle="--")
axes[0].axvline(phase_split, color="#f8d33a", lw=1.5, linestyle=":", label="Fine-tune starts")
axes[0].set_title("MobileNetV2 – Accuracy",  fontsize=13, fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
axes[0].legend(facecolor="#21262d", labelcolor="white")
axes[0].grid(True, color="#30363d", alpha=0.6)

axes[1].plot(epochs_range, all_loss,     color="#f85149", lw=2, label="Train")
axes[1].plot(epochs_range, all_val_loss, color="#d29922", lw=2, label="Validation", linestyle="--")
axes[1].axvline(phase_split, color="#f8d33a", lw=1.5, linestyle=":", label="Fine-tune starts")
axes[1].set_title("MobileNetV2 – Loss",  fontsize=13, fontweight="bold")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
axes[1].legend(facecolor="#21262d", labelcolor="white")
axes[1].grid(True, color="#30363d", alpha=0.6)

plt.suptitle("MobileNetV2 Transfer Learning — Training Curves (CIFAR-10)",
             fontsize=15, fontweight="bold", color="white", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "mobilenet_training_curves.png"),
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print(f"\n[OK] Training curves saved -> {PLOT_DIR}/mobilenet_training_curves.png")

# ─── Confusion matrix ─────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
fig2, ax2 = plt.subplots(figsize=(10, 8))
fig2.patch.set_facecolor("#0d1117")
ax2.set_facecolor("#161b22")

sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=ax2, linewidths=0.5, linecolor="#30363d",
            annot_kws={"size": 9})

ax2.set_title("MobileNetV2 — Confusion Matrix", color="white",
              fontsize=14, fontweight="bold")
ax2.set_xlabel("Predicted", color="white")
ax2.set_ylabel("Actual",    color="white")
ax2.tick_params(colors="white")
plt.setp(ax2.get_xticklabels(), color="white", rotation=45, ha="right")
plt.setp(ax2.get_yticklabels(), color="white", rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "mobilenet_confusion_matrix.png"),
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print(f"[OK] Confusion matrix saved -> {PLOT_DIR}/mobilenet_confusion_matrix.png")

# ─── Save final model ─────────────────────────────────────────────────────────
model.save(os.path.join(SAVE_DIR, "mobilenet_model.keras"))
print(f"\n[OK] Model saved -> {SAVE_DIR}/mobilenet_model.keras")
print(f"\n[DONE] MobileNetV2 Training Complete!  Test Accuracy = {acc*100:.2f}%")
