# =========================================================
# app_gradio.py — Local Web App (Gradio) for Emotion Recognition
# Run: python app_gradio.py
# It will open a local URL; use Upload or Microphone and get predictions.
# =========================================================
import os, json, tempfile
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")  # keep non-GUI backend
import matplotlib.pyplot as plt
import tensorflow as tf
import gradio as gr

# -------------------------
# Config: update if you change model/artifacts
# -------------------------
DATA_DIR   = "outputs_dataset_mfcc120"
MODEL_PATH = "models/emotion_bilstm_pool_20251019-170242.keras"

SR       = 22050
N_FFT    = 1024
HOP      = 512
N_MFCC   = 40
TARGET_T = 200     # frames for center-crop/pad
FEATS    = 120     # 40 MFCC + Δ + ΔΔ

# -------------------------
# Load artifacts (labels, normalization, model)
# -------------------------
with open(os.path.join(DATA_DIR, "label_map.json"), "r") as f:
    LABELS = json.load(f)["labels"]

MU  = np.squeeze(np.load(os.path.join(DATA_DIR, "mean.npy")))  # (120,)
STD = np.squeeze(np.load(os.path.join(DATA_DIR, "std.npy")))   # (120,)

MODEL = tf.keras.models.load_model(MODEL_PATH)

# -------------------------
# Feature extraction to match training
# -------------------------
def extract_features_120_from_array(y, sr):
    """Given waveform array y (mono) and sr, produce (T,120) then crop/pad to (200,120)."""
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
    return X.astype(np.float32)  # (200,120)

def preprocess_from_wavpath(wav_path):
    y, sr = librosa.load(wav_path, sr=SR, mono=True)
    X = extract_features_120_from_array(y, sr)  # (200,120)
    X = (X - MU[None, :]) / (STD[None, :] + 1e-6)
    return X, y, sr

def predict_from_wavpath(wav_path):
    X, y, sr = preprocess_from_wavpath(wav_path)
    probs = MODEL.predict(X[None, ...], verbose=0)[0]  # (8,)
    idx = int(np.argmax(probs))
    return idx, probs, y, sr

# -------------------------
# Visualization helpers (waveform & mel-spec)
# -------------------------
def fig_waveform(y, sr, title="Waveform"):
    fig = plt.figure(figsize=(7,2.2))
    plt.plot(np.arange(len(y))/sr, y, linewidth=0.8)
    plt.title(title); plt.xlabel("Time (s)"); plt.ylabel("Amp")
    plt.tight_layout()
    return fig

def fig_melspec(y, sr, title="Mel-Spectrogram"):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=128, fmax=8000)
    S_DB = librosa.power_to_db(S, ref=np.max)
    fig = plt.figure(figsize=(7,2.8))
    librosa.display.specshow(S_DB, sr=sr, x_axis="time", y_axis="mel", fmax=8000, cmap="magma")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    return fig

# -------------------------
# Gradio interface logic
# -------------------------
def infer(audio):
    """
    `audio` can be:
      - filepath string (uploads)
      - (sr, numpy array) tuple (microphone)
    Returns:
      - label string
      - bar chart data (list of dicts)
      - waveform figure
      - mel-spectrogram figure
    """
    # Normalize input to a real wav path on disk
    wav_path = None
    cleanup = []

    try:
        if isinstance(audio, str):
            # already a filepath (upload)
            wav_path = audio

        elif isinstance(audio, tuple) and len(audio) == 2:
            # microphone gives (sr, data)
            sr, data = audio
            # Write temporary wav using soundfile
            import soundfile as sf
            fd, tmp = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            sf.write(tmp, data, sr)
            wav_path = tmp
            cleanup.append(tmp)

        else:
            return "Invalid audio input", [], None, None

        idx, probs, y, sr = predict_from_wavpath(wav_path)
        pred = LABELS[idx]

        # Bar plot data
        bar_rows = [{"emotion": LABELS[i], "probability": float(probs[i])} for i in range(len(LABELS))]
        bar_rows.sort(key=lambda d: d["probability"], reverse=True)

        # Figures
        fw = fig_waveform(y, sr, title=f"Waveform — Pred: {pred}")
        fm = fig_melspec(y, sr, title="Mel-Spectrogram")

        return pred, bar_rows, fw, fm
    finally:
        for p in cleanup:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

with gr.Blocks(title="Emotion Recognition (RAVDESS)") as demo:
    gr.Markdown(
        """
        # 🎧 Emotion Recognition from Audio
        **Model:** BiLSTM + Global Avg/Max Pooling (No Masking) · Features: 40 MFCC + Δ + ΔΔ (120-dim), T=200  
        Upload a `.wav` or record audio with your mic.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            aud = gr.Audio(sources=["upload","microphone"], type="filepath", label="Audio (upload or record)")
            btn = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=1):
            out_label = gr.Label(label="Predicted Emotion")
            out_plot  = gr.BarPlot(
                value=[],
                x="emotion", y="probability",
                title="Class Probabilities",
                x_title="Emotion", y_title="Probability",
                tooltip=["emotion","probability"],
                vertical=True, width=500, height=350
            )
    with gr.Row():
        wf = gr.Plot(label="Waveform")
    with gr.Row():
        ms = gr.Plot(label="Mel-Spectrogram")

    btn.click(fn=infer, inputs=aud, outputs=[out_label, out_plot, wf, ms])

if __name__ == "__main__":
    demo.launch()
