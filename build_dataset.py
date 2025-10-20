# =========================================================
# Build MFCC+Δ+ΔΔ dataset (120-dim) for RAVDESS — Mask-safe
# Saves: outputs_dataset_mfcc120/
# Run :  python build_dataset.py
# =========================================================
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

DATA_DIR = "data"                 # contains Actor_01 ... Actor_24
OUT_DIR  = "outputs_dataset_mfcc120"
os.makedirs(OUT_DIR, exist_ok=True)

# Feature params
SR         = 22050
N_FFT      = 1024
HOP        = 512
N_MFCC     = 40
TARGET_T   = 200                  # fixed frames for all clips

EMOTIONS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
LABEL_OF = {e:i for i,e in enumerate(EMOTIONS)}
EMO_MAP  = {"01":"neutral","02":"calm","03":"happy","04":"sad","05":"angry","06":"fearful","07":"disgust","08":"surprised"}

def parse_file(p: Path):
    parts = p.name.split("-")
    if len(parts) < 7: return None
    emo = EMO_MAP.get(parts[2], None)
    if emo is None: return None
    try:
        actor = int(parts[-1].split(".")[0])
    except ValueError:
        return None
    return {"path": str(p), "emotion": emo, "label": LABEL_OF[emo], "actor": actor}

def collect_df():
    files = list(Path(DATA_DIR).rglob("*.wav"))
    rows = []
    for p in files:
        r = parse_file(p)
        if r: rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("❌ No WAV files found under ./data. Put RAVDESS there.")
    return df

def raw_features_120(path: str):
    """Return (X_raw, valid_T) where X_raw is (T,120) before pad/crop."""
    y, sr = librosa.load(path, sr=SR, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)  # (40,T)
    d1   = librosa.feature.delta(mfcc, order=1)
    d2   = librosa.feature.delta(mfcc, order=2)
    X = np.vstack([mfcc, d1, d2]).T  # (T,120)
    return X.astype(np.float32), X.shape[0]

def pad_or_center(X: np.ndarray, tgt: int):
    """Center-crop or right-pad to length tgt; return (X_fixed, valid_len)."""
    T = X.shape[0]
    if T < tgt:
        X_fixed = np.pad(X, ((0, tgt - T), (0, 0)), mode="constant")  # right-pad zeros
        return X_fixed, T
    elif T > tgt:
        s = (T - tgt) // 2
        X_fixed = X[s:s+tgt, :]
        return X_fixed, tgt
    else:
        return X, T

def main():
    df = collect_df()
    # Speaker-independent split
    train_df = df[df.actor <= 18].reset_index(drop=True)
    test_df  = df[df.actor >= 19].reset_index(drop=True)

    # -------- Pass 1: gather train valid frames for mean/std (exclude padding)
    train_feats = []
    train_valid_lengths = []

    print("Pass 1/2: scanning train features for statistics...")
    for _, r in tqdm(train_df.iterrows(), total=len(train_df), desc="Train scan"):
        X_raw, _ = raw_features_120(r["path"])
        X_fix, valid_T = pad_or_center(X_raw, TARGET_T)
        train_feats.append(X_fix)
        train_valid_lengths.append(valid_T)

    X_train_raw = np.stack(train_feats, axis=0)                   # (N,200,120)
    lens_train  = np.array(train_valid_lengths, dtype=np.int32)   # (N,)

    # Compute mean/std on VALID FRAMES ONLY
    mask = np.arange(TARGET_T)[None, :] < lens_train[:, None]     # (N,200)
    # Expand mask to features
    mask3 = mask[..., None]                                       # (N,200,1)
    valid_vals = X_train_raw[mask3.repeat(X_train_raw.shape[-1], axis=2)].reshape(-1, X_train_raw.shape[-1])
    mu  = valid_vals.mean(axis=0, keepdims=True)                  # (1,120)
    std = valid_vals.std(axis=0, keepdims=True) + 1e-6            # (1,120)

    # -------- Pass 2: build normalized splits, zero the padded tail post-normalization
    def build_split(meta_df: pd.DataFrame, tag: str):
        X_list, y_list, len_list = [], [], []
        for _, r in tqdm(meta_df.iterrows(), total=len(meta_df), desc=f"Build {tag}"):
            X_raw, _ = raw_features_120(r["path"])
            X_fix, valid_T = pad_or_center(X_raw, TARGET_T)
            # normalize only valid frames
            X_norm = X_fix.copy()
            X_norm[:valid_T, :] = (X_norm[:valid_T, :] - mu) / std
            # restore padded tail to EXACT zeros for mask safety
            if valid_T < TARGET_T:
                X_norm[valid_T:, :] = 0.0
            X_list.append(X_norm.astype(np.float32))
            y_list.append(int(r["label"]))
            len_list.append(valid_T)

        X = np.stack(X_list, axis=0)
        y = np.array(y_list, dtype=np.int64)
        L = np.array(len_list, dtype=np.int32)
        np.save(os.path.join(OUT_DIR, f"X_{tag}.npy"), X)
        np.save(os.path.join(OUT_DIR, f"y_{tag}.npy"), y)
        np.save(os.path.join(OUT_DIR, f"len_{tag}.npy"), L)
        meta_df.to_csv(os.path.join(OUT_DIR, f"meta_{tag}.csv"), index=False)
        return X, y, L

    print("Pass 2/2: writing normalized datasets...")
    Xtr, ytr, Ltr = build_split(train_df, "train")
    Xte, yte, Lte = build_split(test_df,  "test")

    # Save stats and labels
    np.save(os.path.join(OUT_DIR, "mean.npy"), mu[None, ...])   # shape (1,1,120) compatible
    np.save(os.path.join(OUT_DIR, "std.npy"),  std[None, ...])
    with open(os.path.join(OUT_DIR, "label_map.json"), "w") as f:
        json.dump({"labels": EMOTIONS, "label_of": LABEL_OF}, f, indent=2)

    with open(os.path.join(OUT_DIR, "dataset_summary.json"), "w") as f:
        json.dump({
            "X_train": list(Xtr.shape), "X_test": list(Xte.shape),
            "sr": SR, "n_mfcc": N_MFCC, "plus_deltas": True, "target_T": TARGET_T
        }, f, indent=2)

    print("✅ Saved to", OUT_DIR, "| Shapes:", Xtr.shape, Xte.shape)
    print("   (Mask-safe: padded tail is exact zeros.)")

if __name__ == "__main__":
    main()
