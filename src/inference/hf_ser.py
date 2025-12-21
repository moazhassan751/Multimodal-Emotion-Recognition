"""
Hugging Face Wav2Vec2 Speech Emotion Recognition (SER) on RAVDESS

Models:
  * finetuned: Your fine-tuned model (88.89% accuracy on RAVDESS 8 emotions) - RECOMMENDED
  * superb: superb/wav2vec2-base-superb-er (4 emotions mapped to 8)
  * audeering: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (AVD regression mapped to 8)

Usage (PowerShell):
  .\venv\Scripts\Activate.ps1
  $env:HF_DISABLE_TF='1'; $env:USE_TF='0'
  
  # Use fine-tuned model (recommended - 88.89% accuracy)
  python src\inference\hf_ser.py --model finetuned --audio path\to\audio.wav
  python src\inference\hf_ser.py --model finetuned --dir src\data\ravdess\audio_speech_actors_01-24 --out results.csv
  
  # Zero-shot models (lower accuracy)
  python src\inference\hf_ser.py --model superb --audio path\to\audio.wav
  python src\inference\hf_ser.py --model audeering --audio path\to\audio.wav
"""

import os
import csv
import argparse
import numpy as np
import librosa
from typing import Dict, List, Tuple

import torch
from transformers import (
    AutoProcessor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
)

RAVDESS_EMOTIONS = [
    "Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprised"
]
RAVDESS_LABEL2ID = {name: i for i, name in enumerate(RAVDESS_EMOTIONS)}

# Default path to fine-tuned model
FINETUNED_MODEL_PATH = "outputs/checkpoints/hf_wav2vec2_ravdess_final"


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / (np.sum(exp_x) + 1e-12)


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def infer_finetuned(model_path: str, wav_path: str) -> Tuple[str, float, Dict[str, float]]:
    """Inference using your fine-tuned 8-class model (88.89% accuracy)."""
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    speech = load_audio(wav_path, sr=16000)
    inputs = feature_extractor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    
    best_idx = int(np.argmax(probs))
    best_emo = RAVDESS_EMOTIONS[best_idx]
    confidence = float(probs[best_idx])
    scores = {RAVDESS_EMOTIONS[i]: float(probs[i]) for i in range(len(RAVDESS_EMOTIONS))}
    
    return best_emo, confidence, scores


def infer_superb(model_name: str, wav_path: str) -> Tuple[str, float, Dict[str, float]]:
    """Zero-shot using SUPERB 4-class model mapped to 8 classes."""
    processor = AutoProcessor.from_pretrained(model_name)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
    model.eval()

    speech = load_audio(wav_path, sr=16000)
    inputs = processor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    id2label = model.config.id2label
    # Map 4-class to 8-class
    superb_to_ravdess = {"angry": "Angry", "happy": "Happy", "neutral": "Neutral", "sad": "Sad"}
    ravdess_scores = np.zeros(len(RAVDESS_EMOTIONS), dtype=np.float32)
    
    for i in range(len(probs)):
        lbl = id2label[i].lower()
        if lbl in superb_to_ravdess:
            ravdess_scores[RAVDESS_LABEL2ID[superb_to_ravdess[lbl]]] += float(probs[i])

    best_idx = int(np.argmax(ravdess_scores))
    scores = {RAVDESS_EMOTIONS[i]: float(ravdess_scores[i]) for i in range(len(RAVDESS_EMOTIONS))}
    return RAVDESS_EMOTIONS[best_idx], float(ravdess_scores[best_idx]), scores


def infer_audeering(model_name: str, wav_path: str) -> Tuple[str, float, Dict[str, float]]:
    """Zero-shot using Audeering AVD regression mapped to 8 classes via circumplex."""
    processor = AutoProcessor.from_pretrained(model_name)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name, use_safetensors=True, torch_dtype=torch.float32
    )
    model.eval()

    speech = load_audio(wav_path, sr=16000)
    inputs = processor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        logits = model(**inputs).logits[0].detach().cpu().numpy()
        avd = logits[:3] if logits.shape[0] >= 3 else np.array([0.5, 0.5, 0.5])

    # Map AVD to emotions via circumplex
    arousal, dominance, valence = [float(np.clip(x, 0, 1)) for x in avd]
    centers = {
        "Neutral": (0.5, 0.5, 0.5), "Calm": (0.6, 0.3, 0.4), "Happy": (0.8, 0.6, 0.6),
        "Sad": (0.2, 0.3, 0.3), "Angry": (0.2, 0.8, 0.8), "Fearful": (0.2, 0.8, 0.3),
        "Disgust": (0.2, 0.5, 0.5), "Surprised": (0.7, 0.9, 0.6),
    }
    
    scores_raw = {}
    for emo, (v_c, a_c, d_c) in centers.items():
        dist2 = (valence - v_c)**2 + (arousal - a_c)**2 + 0.5*(dominance - d_c)**2
        scores_raw[emo] = -dist2

    vec = np.array([scores_raw[e] for e in RAVDESS_EMOTIONS], dtype=np.float32)
    probs = softmax(vec)
    best_idx = int(np.argmax(probs))
    scores = {RAVDESS_EMOTIONS[i]: float(probs[i]) for i in range(len(RAVDESS_EMOTIONS))}
    return RAVDESS_EMOTIONS[best_idx], float(probs[best_idx]), scores


def scan_dir(dir_path: str) -> List[str]:
    wavs = []
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.lower().endswith(".wav"):
                wavs.append(os.path.join(root, f))
    return wavs


def main():
    parser = argparse.ArgumentParser(description="Speech Emotion Recognition using Wav2Vec2")
    parser.add_argument("--model", type=str, choices=["finetuned", "superb", "audeering"], 
                        default="finetuned", help="Model to use (default: finetuned)")
    parser.add_argument("--model-path", type=str, default=FINETUNED_MODEL_PATH,
                        help="Path to fine-tuned model checkpoint")
    parser.add_argument("--audio", type=str, help="Path to a single .wav file")
    parser.add_argument("--dir", type=str, help="Directory to scan for .wav files")
    parser.add_argument("--out", type=str, help="Output CSV path")
    args = parser.parse_args()

    if not args.audio and not args.dir:
        raise SystemExit("Provide either --audio or --dir")

    files = [args.audio] if args.audio else scan_dir(args.dir)
    print(f"Processing {len(files)} file(s) with model: {args.model}")

    rows = []
    for i, path in enumerate(files):
        try:
            if args.model == "finetuned":
                emo, conf, scores = infer_finetuned(args.model_path, path)
            elif args.model == "superb":
                emo, conf, scores = infer_superb("superb/wav2vec2-base-superb-er", path)
            else:
                emo, conf, scores = infer_audeering("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", path)
            
            print(f"{os.path.basename(path)} -> {emo} ({conf*100:.1f}%)")
            rows.append({"file": path, "emotion": emo, "confidence": conf, **scores})
        except Exception as e:
            print(f"Error on {path}: {e}")

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(files)}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["file", "emotion", "confidence"] + RAVDESS_EMOTIONS
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
