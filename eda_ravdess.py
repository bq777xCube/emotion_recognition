# ==============================================
# 🎧 Emotion Recognition from Audio — EDA Stage
# Dataset: RAVDESS (data/Actor_01 ... Actor_24)
# Run: python eda_ravdess.py
# ==============================================

import os
from pathlib import Path

# Use non-GUI backend so figures are only saved
import matplotlib
matplotlib.use("Agg")

import warnings
warnings.filterwarnings("ignore")

import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# 1) PATHS & STYLING
# -------------------------
DATA_DIR = "data"           # <-- folder with Actor_##
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 120})

# -------------------------
# 2) Scan files
# -------------------------
files = list(Path(DATA_DIR).rglob("*.wav"))
print(f"Total audio files found: {len(files)}")
print("Example path:", files[0] if files else "⚠️ No WAV files found — check DATA_DIR")

if len(files) == 0:
    with open(os.path.join(OUTPUT_DIR, "README.txt"), "w") as f:
        f.write("No .wav files found. Check DATA_DIR path in eda_ravdess.py\n")
    raise SystemExit("❌ No .wav files found. Fix DATA_DIR and rerun.")

# -------------------------
# 3) Parse metadata
# RAVDESS filename: 03-01-06-01-02-01-12.wav
# [modality]-[vocal_channel]-[emotion]-[intensity]-[statement]-[repetition]-[actor]
# -------------------------
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

rows = []
for p in files:
    name = p.name
    parts = name.split("-")
    if len(parts) < 7:
        continue
    emo_code = parts[2]
    emotion = emotion_map.get(emo_code, "unknown")
    try:
        actor = int(parts[-1].split(".")[0])
    except ValueError:
        continue
    gender = "male" if actor % 2 == 0 else "female"
    rows.append((str(p), emotion, gender, actor))

df = pd.DataFrame(rows, columns=["path", "emotion", "gender", "actor"])
print(df.head())

if df.empty:
    raise SystemExit("❌ Parsed 0 valid samples. Check filename format / dataset integrity.")

# Save the full file list for traceability
df.to_csv(os.path.join(OUTPUT_DIR, "all_files.csv"), index=False)

# -------------------------
# 4) Basic stats (prints)
# -------------------------
print("\nUnique emotions:", df["emotion"].unique())
print("Actors:", df["actor"].nunique())
print("Gender balance:\n", df["gender"].value_counts())

# -------------------------
# 5) Emotion distribution
# -------------------------
plt.figure(figsize=(8, 4))
order = df["emotion"].value_counts().index
sns.countplot(x="emotion", data=df, order=order, palette="Set2")
plt.title("Emotion Class Distribution")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "emotion_distribution.png"))
plt.close()

# -------------------------
# 6) Gender distribution
# -------------------------
plt.figure(figsize=(5, 3))
sns.countplot(x="gender", data=df, palette="coolwarm")
plt.title("Gender Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "gender_distribution.png"))
plt.close()

# -------------------------
# 7) Durations (sampled histogram)
# -------------------------
durations = []
sample_n = min(60, len(df))  # auto-adjust
for fpath in df["path"].sample(sample_n, random_state=42):
    # sr=None keeps original header rate; mono for consistency
    y, sr = librosa.load(fpath, sr=None, mono=True)
    durations.append(len(y) / sr)

plt.figure(figsize=(7, 4))
plt.hist(durations, bins=10, edgecolor="black")
plt.title(f"Distribution of Audio Durations (sampled {sample_n})")
plt.xlabel("Duration (seconds)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "duration_distribution.png"))
plt.close()

avg_dur = float(np.mean(durations))
min_dur = float(np.min(durations))
max_dur = float(np.max(durations))
print(f"Average duration: {avg_dur:.2f} sec")
print(f"Min duration: {min_dur:.2f}, Max duration: {max_dur:.2f}")

# -------------------------
# 8) Waveform & Spectrogram example
# -------------------------
example = df.sample(1, random_state=10).iloc[0]
y, sr = librosa.load(example["path"], sr=None, mono=True)
print(f"\nExample file: {example['path']}")
print(f"Emotion: {example['emotion']} | Gender: {example['gender']}")

# Waveform
plt.figure(figsize=(10, 3))
librosa.display.waveshow(y, sr=sr)
plt.title(f"Waveform — {example['emotion']} ({example['gender']})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "waveform_example.png"))
plt.close()

# Mel-spectrogram
S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
S_DB = librosa.power_to_db(S, ref=np.max)

plt.figure(figsize=(10, 4))
librosa.display.specshow(S_DB, sr=sr, x_axis="time", y_axis="mel", fmax=8000, cmap="magma")
plt.colorbar(format="%+2.0f dB")
plt.title("Mel-Spectrogram Example")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "mel_spectrogram.png"))
plt.close()

# MFCCs
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
plt.figure(figsize=(10, 4))
librosa.display.specshow(mfccs, x_axis="time", sr=sr, cmap="coolwarm")
plt.colorbar()
plt.title("MFCC Coefficients (13)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "mfcc_visualization.png"))
plt.close()

# -------------------------
# 9) Extra visuals & tables for the pitch
# -------------------------

# 9a) Emotion × Gender heatmap
heat = pd.crosstab(df["emotion"], df["gender"])
plt.figure(figsize=(6, 4))
sns.heatmap(heat, annot=True, fmt="d", cmap="YlGnBu")
plt.title("Emotion × Gender Frequency Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "emotion_gender_heatmap.png"))
plt.close()

# 9b) Duration stats by emotion (computes duration per file; okay for 1440 samples)
def safe_duration(pth: str) -> float:
    try:
        return float(librosa.get_duration(filename=pth))
    except Exception:
        return np.nan

dur_df = df.copy()
dur_df["duration_sec"] = dur_df["path"].apply(safe_duration)
dur_stats = dur_df.groupby("emotion")["duration_sec"].agg(["count", "mean", "std", "min", "max"]).round(3)
dur_stats.to_csv(os.path.join(OUTPUT_DIR, "duration_stats_by_emotion.csv"))

# -------------------------
# 10) Text summary for the report slide
# -------------------------
summary_txt = f"""RAVDESS Dataset — EDA Summary
---------------------------------
Total audio files: {len(df)}
Actors: {df['actor'].nunique()} (male ~ {int((df['gender']=='male').sum())}, female ~ {int((df['gender']=='female').sum())})
Average duration (sampled {sample_n}): {avg_dur:.2f}s  (min {min_dur:.2f}, max {max_dur:.2f})
Emotions: {', '.join(sorted(df['emotion'].unique()))}
Notes:
- Emotion classes are roughly balanced; neutral is smaller.
- Clip lengths are consistent (~3–4s): perfect for fixed-size spectrograms (128×128).
- Clear time–frequency patterns visible on Mel-spectrograms; MFCCs are structured.
Next:
- Split by actor (speaker-independent) for train/test.
- Build Mel-spectrogram/MFCC tensors for CNN/MLP.
"""

with open(os.path.join(OUTPUT_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary_txt)

print("\n✅ EDA complete — all artifacts saved in 'outputs/'")
print("   - emotion_distribution.png")
print("   - gender_distribution.png")
print("   - duration_distribution.png")
print("   - waveform_example.png")
print("   - mel_spectrogram.png")
print("   - mfcc_visualization.png")
print("   - emotion_gender_heatmap.png")
print("   - duration_stats_by_emotion.csv")
print("   - all_files.csv")
print("   - eda_summary.txt")
