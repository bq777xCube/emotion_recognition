# =========================================================
# inference.py — RAVDESS Emotion Inference
# Usage:
#   python inference.py --audio path/to.wav \
#       --model models/emotion_bilstm_pool_YYYYMMDD-HHMMSS.keras \
#       --data_dir outputs_dataset_mfcc120
# =========================================================
import os, json, argparse
import numpy as np
import librosa
import tensorflow as tf

SR       = 22050
N_FFT    = 1024
HOP      = 512
N_MFCC   = 40
TARGET_T = 200    # frames
FEATS    = 120    # 40 MFCC + Δ + ΔΔ

def load_label_map(data_dir):
    with open(os.path.join(data_dir, "label_map.json"), "r") as f:
        d = json.load(f)
    labels = d["labels"]
    return labels

def load_norm_stats(data_dir):
    # From dataset build (train-only stats)
    mu  = np.load(os.path.join(data_dir, "mean.npy"))  # may be (1,1,120) or (1,120)
    std = np.load(os.path.join(data_dir, "std.npy"))
    mu  = np.squeeze(mu)   # -> (120,)
    std = np.squeeze(std)
    return mu, std

def extract_features_120(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)  # (40,T)
    d1   = librosa.feature.delta(mfcc, order=1)
    d2   = librosa.feature.delta(mfcc, order=2)
    X = np.vstack([mfcc, d1, d2]).T  # (T,120)
    T = X.shape[0]
    if T < TARGET_T:
        X = np.pad(X, ((0, TARGET_T - T), (0, 0)), mode="constant")
    elif T > TARGET_T:
        s = (T - TARGET_T) // 2
        X = X[s:s+TARGET_T, :]
    return X.astype(np.float32)

def preprocess(path, mu, std):
    X = extract_features_120(path)           # (200,120)
    # z-score with train stats
    X = (X - mu[None, :]) / (std[None, :] + 1e-6)
    return X[None, ...]                      # (1,200,120)

def predict(audio_path, model_path, data_dir, topk=3):
    labels = load_label_map(data_dir)
    mu, std = load_norm_stats(data_dir)
    model = tf.keras.models.load_model(model_path)

    X = preprocess(audio_path, mu, std)
    probs = model.predict(X, verbose=0)[0]   # (8,)
    idx = int(np.argmax(probs))
    topk_idx = np.argsort(probs)[::-1][:topk]

    return {
        "pred_label": labels[idx],
        "pred_id": idx,
        "probs": {labels[i]: float(probs[i]) for i in topk_idx},
        "all_probs": {labels[i]: float(probs[i]) for i in range(len(labels))}
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Path to WAV file")
    ap.add_argument("--model", required=True, help="Keras model path (*.keras)")
    ap.add_argument("--data_dir", default="outputs_dataset_mfcc120")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    out = predict(args.audio, args.model, args.data_dir, args.topk)
    print("\n🎯 Prediction:", out["pred_label"])
    print("Top-k:")
    for k, v in out["probs"].items():
        print(f"  {k:10s}  {v:.3f}")
