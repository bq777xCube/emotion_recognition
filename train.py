# =========================================================
# BiLSTM + Global Avg/Max Pooling (NO Masking) — stable
# Reads:  outputs_dataset_mfcc120/   (X_train.npy, y_train.npy, X_test.npy, y_test.npy)
# Saves:  outputs_train_mfcc_pool_<timestamp>/ and models/emotion_bilstm_pool_<timestamp>.keras
# Run :   python train_best.py
# =========================================================
import os, json, random, time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# -------------------------
# Repro (as much as MPS allows)
# -------------------------
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism(True)
except Exception:
    pass  # MPS may ignore

# -------------------------
# Paths
# -------------------------
DATA_DIR = "outputs_dataset_mfcc120"
STAMP = time.strftime("%Y%m%d-%H%M%S")
OUT_DIR = f"outputs_train_mfcc_pool_{STAMP}"
MODEL_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------
# Load dataset (already z-scored; fixed T=200, F=120)
# -------------------------
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))  # (N,200,120)
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_test  = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))

with open(os.path.join(DATA_DIR, "label_map.json"), "r") as f:
    LABELS = json.load(f)["labels"]

NUM_CLASSES = len(LABELS)
T, F = X_train.shape[1], X_train.shape[2]
input_shape = (T, F)

# -------------------------
# Train/Val split (stratified) + class weights
# -------------------------
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=SEED, stratify=y_train
)

classes = np.arange(NUM_CLASSES)
cw_vals = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
CLASS_WEIGHTS = {int(c): float(w) for c, w in zip(classes, cw_vals)}

# -------------------------
# tf.data pipelines (no on-the-fly aug to match your 0.52 run)
# -------------------------
BATCH = 32
def make_ds(X, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds = make_ds(X_tr, y_tr, shuffle=True)
val_ds   = make_ds(X_val, y_val, shuffle=False)
test_ds  = make_ds(X_test, y_test, shuffle=False)

# -------------------------
# Model: BiLSTM → GlobalAvgPool1D || GlobalMaxPool1D → Dense
# (NO Masking; this is the config that gave you ~0.52)
# -------------------------
def make_model(input_shape=(200,120), num_classes=8):
    inp = layers.Input(shape=input_shape)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Dropout(0.3)(x)

    avg = layers.GlobalAveragePooling1D()(x)
    mx  = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg, mx])  # (B, 256)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model

model = make_model(input_shape, NUM_CLASSES)

# Save summary
with open(os.path.join(OUT_DIR, "model_summary.txt"), "w") as f:
    model.summary(print_fn=lambda s: f.write(s + "\n"))

# -------------------------
# Callbacks (save with timestamp to avoid overwriting a good model)
# -------------------------
ckpt = os.path.join(MODEL_DIR, f"emotion_bilstm_pool_{STAMP}.keras")
cbs = [
    callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True, verbose=1),
    callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
]

# -------------------------
# Train (this matched your best run settings)
# -------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=60,
    class_weight=CLASS_WEIGHTS,
    callbacks=cbs,
    verbose=2
)

# -------------------------
# Plot curves
# -------------------------
def plot_history(h):
    H = h.history
    plt.figure(figsize=(7,4)); plt.plot(H["accuracy"]); plt.plot(H["val_accuracy"])
    plt.legend(["train","val"]); plt.title("Accuracy"); plt.xlabel("Epoch"); plt.ylabel("Acc")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "history_accuracy.png")); plt.close()

    plt.figure(figsize=(7,4)); plt.plot(H["loss"]); plt.plot(H["val_loss"])
    plt.legend(["train","val"]); plt.title("Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "history_loss.png")); plt.close()

plot_history(history)

# -------------------------
# Test
# -------------------------
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
y_prob = model.predict(test_ds, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)

cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
fig = plt.figure(figsize=(7,6))
plt.imshow(cm, cmap="Blues"); plt.title("Confusion Matrix (Test)")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.xticks(np.arange(NUM_CLASSES), LABELS, rotation=45, ha="right")
plt.yticks(np.arange(NUM_CLASSES), LABELS)
for (i,j), v in np.ndenumerate(cm):
    plt.text(j, i, str(v), ha="center", va="center")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png")); plt.close(fig)

rep = classification_report(y_true, y_pred, target_names=LABELS, digits=4)
with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f: f.write(rep)
with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
    json.dump({"test_loss": float(test_loss), "test_accuracy": float(test_acc)}, f, indent=2)

print("\n✅ BiLSTM+Pooling (NO Masking) complete.")
print(f"Test accuracy: {test_acc:.4f}")
print("Artifacts:", OUT_DIR)
print("Model   :", ckpt)
