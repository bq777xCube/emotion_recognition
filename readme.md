## 📘 Overview

This project implements a **speech-based emotion recognition system** trained on the **RAVDESS dataset**, using a **Bidirectional LSTM (BiLSTM)** network with MFCC-based acoustic features.  
It demonstrates how temporal dependencies in voice signals can be leveraged to infer human emotions from short speech clips.

---

## 🧠 Model Architecture

| Component | Description |
|------------|--------------|
| **Input** | 40 MFCCs + Δ + ΔΔ (120-dim) over 200 frames |
| **Model** | BiLSTM (128 units) + Global Avg/Max Pooling |
| **Output** | 8 emotion classes (angry, calm, happy, sad, fearful, disgust, surprised, neutral) |
| **Optimizer** | Adam |
| **Loss** | Categorical Cross-Entropy |
| **Framework** | TensorFlow / Keras |

---

## 📊 Dataset

**RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**  
Contains 24 actors (12 male, 12 female) vocalizing two lexically matched statements across 8 emotions.

### Data Breakdown
- **Training samples:** 1,344  
- **Testing samples:** 336  
- **Emotions:** 8 balanced categories  
- **Average clip duration:** ~3.6 seconds

---

## 🔍 Exploratory Data Analysis (EDA)

Key findings from dataset visualization:

- 🎭 **Emotion Distribution:** Balanced across most classes  
- 🗣️ **Gender Split:** Even between male and female speakers  
- ⏱️ **Duration Range:** 3.2–4.8 seconds per clip  
- 🎵 **Feature Visualization:** MFCCs and Mel-Spectrograms clearly reflect emotional tone differences

---

## 📈 Training Results

| Metric | Value |
|--------|--------|
| **Test Accuracy** | ~50% |
| **Loss Curve** | Stable convergence after ~20 epochs |
| **Observation** | Slight overfitting; model generalizes moderately well for small dataset size |

### Confusion Matrix Highlights
- Strong performance on *angry*, *calm*, and *surprised*  
- Misclassifications primarily between *happy* and *fearful*

---

## 💡 Business Value

Emotion recognition has direct applications across:
- **Customer Support:** Adaptive sentiment-aware responses  
- **Marketing:** Emotion-driven content optimization  
- **Health Tech:** Stress or mood monitoring from speech  
- **Human–Computer Interaction:** Emotion-aware voice assistants  

---

## 🚀 Future Improvements

1. Integrate **attention mechanisms** for contextual weighting  
2. Experiment with **Wav2Vec2.0** or **YAMNet** embeddings  
3. Expand dataset diversity and apply **data augmentation**  
4. Deploy optimized model as **real-time microservice**

---

## 🌐 Live Demo

Try the model online:  
👉 **[Hugging Face Space – Emotion Audio Demo](https://huggingface.co/spaces/dadaqagan/emotion-audio-demo)**  

Upload or record a `.wav` file — the app predicts the emotion, visualizes the waveform, spectrogram, and confidence distribution.

---

## ⚙️ Local Setup

```bash
# Clone the repo
git clone https://github.com/bq777xCube/emotion_recognition.git
cd emotion_recognition

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run the web app locally
python app.py
