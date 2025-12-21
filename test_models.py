"""
Test Script for Multimodal Emotion Recognition Models
======================================================
Tests both Facial (FER2013) and Speech (RAVDESS) emotion recognition models.

Usage:
    python test_models.py --test all          # Test both models
    python test_models.py --test facial       # Test facial model only
    python test_models.py --test speech       # Test speech model only
    python test_models.py --samples 10        # Number of samples to display
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

def print_header(title: str):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def print_section(title: str):
    """Print formatted section."""
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print('─' * 50)

# =============================================================================
# FACIAL EMOTION RECOGNITION TEST
# =============================================================================

def test_facial_model(num_samples: int = 10):
    """Test facial emotion recognition model on FER2013 dataset."""
    print_header("FACIAL EMOTION RECOGNITION TEST (FER2013)")
    
    try:
        import tensorflow as tf
        from tensorflow import keras
        import cv2
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return None
    
    # Emotion labels
    EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Find model
    model_paths = [
        'models/facial/facial_emotion_best.keras',
        'outputs/checkpoints/facial_emotion_best.keras',
        'outputs/checkpoints/facial_best_checkpoint.keras',
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        print("❌ Facial model not found!")
        return None
    
    print(f"✓ Loading model: {model_path}")
    model = keras.models.load_model(model_path)
    print(f"✓ Model loaded successfully")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    
    # Find test data
    test_dirs = [
        'src/data/test',
        'data/fer2013/test',
        'data/test',
    ]
    
    test_dir = None
    for d in test_dirs:
        if os.path.exists(d):
            test_dir = d
            break
    
    if not test_dir:
        print("❌ Test data directory not found!")
        print("  Looking for: src/data/test, data/fer2013/test, data/test")
        return None
    
    print(f"✓ Test data directory: {test_dir}")
    
    # Collect test images
    test_images = []
    test_labels = []
    
    for emotion_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = os.path.join(test_dir, emotion)
        if os.path.exists(emotion_dir):
            images = list(Path(emotion_dir).glob('*.jpg')) + list(Path(emotion_dir).glob('*.png'))
            for img_path in images[:50]:  # Max 50 per class
                test_images.append((str(img_path), emotion_idx))
    
    if not test_images:
        print("❌ No test images found!")
        return None
    
    print(f"✓ Found {len(test_images)} test images")
    
    # Shuffle and select samples
    np.random.shuffle(test_images)
    
    # Process all for accuracy calculation
    print_section("Processing Test Set")
    
    all_predictions = []
    all_labels = []
    correct = 0
    
    for img_path, true_label in test_images:
        # Load and preprocess image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        img = cv2.resize(img, (48, 48))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=(0, -1))
        
        # Predict
        pred = model.predict(img, verbose=0)
        pred_label = np.argmax(pred[0])
        confidence = pred[0][pred_label]
        
        all_predictions.append(pred_label)
        all_labels.append(true_label)
        
        if pred_label == true_label:
            correct += 1
    
    # Calculate metrics
    accuracy = correct / len(all_predictions) * 100
    
    print_section("Sample Predictions")
    print(f"{'Image':<40} {'True':<12} {'Predicted':<12} {'Conf':<8} {'Status'}")
    print("-" * 80)
    
    # Show sample predictions
    sample_indices = np.random.choice(len(test_images), min(num_samples, len(test_images)), replace=False)
    
    for idx in sample_indices:
        img_path, true_label = test_images[idx]
        
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        img = cv2.resize(img, (48, 48))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=(0, -1))
        
        pred = model.predict(img, verbose=0)
        pred_label = np.argmax(pred[0])
        confidence = pred[0][pred_label] * 100
        
        status = "✓" if pred_label == true_label else "✗"
        filename = os.path.basename(img_path)[:35]
        
        print(f"{filename:<40} {EMOTIONS[true_label]:<12} {EMOTIONS[pred_label]:<12} {confidence:>5.1f}%   {status}")
    
    # Print confusion matrix
    print_section("Results Summary")
    print(f"Total samples tested: {len(all_predictions)}")
    print(f"Correct predictions: {correct}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    
    # Per-class accuracy
    print_section("Per-Class Accuracy")
    print(f"{'Emotion':<12} {'Correct':<10} {'Total':<10} {'Accuracy'}")
    print("-" * 45)
    
    for emotion_idx, emotion in enumerate(EMOTIONS):
        class_mask = np.array(all_labels) == emotion_idx
        class_total = np.sum(class_mask)
        if class_total > 0:
            class_correct = np.sum((np.array(all_predictions) == emotion_idx) & class_mask)
            class_acc = class_correct / class_total * 100
            print(f"{emotion:<12} {class_correct:<10} {class_total:<10} {class_acc:.1f}%")
    
    return accuracy


# =============================================================================
# SPEECH EMOTION RECOGNITION TEST
# =============================================================================

def test_speech_model(num_samples: int = 10):
    """Test speech emotion recognition model on RAVDESS dataset."""
    print_header("SPEECH EMOTION RECOGNITION TEST (RAVDESS)")
    
    try:
        import torch
        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
        import librosa
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return None
    
    # RAVDESS emotion labels (0-indexed for model output)
    EMOTIONS = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']
    
    # Find Wav2Vec2 model
    model_paths = [
        'outputs/checkpoints/hf_wav2vec2_ravdess_final',
        'outputs/checkpoints/hf_wav2vec2_ravdess',
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        print("❌ Wav2Vec2 model not found!")
        print("  Looking for: outputs/checkpoints/hf_wav2vec2_ravdess_final")
        return None
    
    print(f"✓ Loading Wav2Vec2 model: {model_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
    
    # Load processor from base model (fine-tuned model may not have tokenizer files)
    try:
        processor = Wav2Vec2Processor.from_pretrained(model_path)
    except:
        print("  Loading processor from base model...")
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  Number of labels: {model.config.num_labels}")
    
    # Find RAVDESS audio files
    ravdess_dirs = [
        'src/data/ravdess',
        'data/ravdess',
        'data/RAVDESS',
    ]
    
    ravdess_dir = None
    for d in ravdess_dirs:
        if os.path.exists(d):
            ravdess_dir = d
            break
    
    if not ravdess_dir:
        print("❌ RAVDESS data directory not found!")
        return None
    
    print(f"✓ RAVDESS directory: {ravdess_dir}")
    
    # Collect audio files
    audio_files = list(Path(ravdess_dir).rglob('*.wav'))
    
    if not audio_files:
        print("❌ No audio files found!")
        return None
    
    print(f"✓ Found {len(audio_files)} audio files")
    
    # Parse RAVDESS filename to get emotion
    def get_ravdess_emotion(filename: str) -> int:
        """Extract emotion from RAVDESS filename (XX-XX-XX-XX-XX-XX-XX.wav)."""
        parts = Path(filename).stem.split('-')
        if len(parts) >= 3:
            emotion_code = int(parts[2])  # 3rd field is emotion (1-8)
            return emotion_code - 1  # Convert to 0-indexed
        return -1
    
    # Shuffle files
    np.random.shuffle(audio_files)
    
    print_section("Processing Test Set")
    
    all_predictions = []
    all_labels = []
    correct = 0
    sample_results = []
    
    for audio_path in audio_files:
        true_label = get_ravdess_emotion(str(audio_path))
        if true_label < 0:
            continue
        
        try:
            # Load audio
            waveform, sr = librosa.load(str(audio_path), sr=16000)
            
            # Process
            inputs = processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Predict
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                pred_label = torch.argmax(probs, dim=-1).item()
                confidence = probs[0][pred_label].item()
            
            all_predictions.append(pred_label)
            all_labels.append(true_label)
            
            if pred_label == true_label:
                correct += 1
            
            # Store for sample display
            sample_results.append({
                'filename': audio_path.name,
                'true_label': true_label,
                'pred_label': pred_label,
                'confidence': confidence * 100,
                'correct': pred_label == true_label
            })
            
        except Exception as e:
            continue
    
    if not all_predictions:
        print("❌ No predictions made!")
        return None
    
    # Calculate accuracy
    accuracy = correct / len(all_predictions) * 100
    
    print_section("Sample Predictions")
    print(f"{'Audio File':<35} {'True':<12} {'Predicted':<12} {'Conf':<8} {'Status'}")
    print("-" * 80)
    
    # Show sample predictions
    sample_indices = np.random.choice(len(sample_results), min(num_samples, len(sample_results)), replace=False)
    
    for idx in sample_indices:
        r = sample_results[idx]
        status = "✓" if r['correct'] else "✗"
        filename = r['filename'][:30]
        
        print(f"{filename:<35} {EMOTIONS[r['true_label']]:<12} {EMOTIONS[r['pred_label']]:<12} {r['confidence']:>5.1f}%   {status}")
    
    # Print results
    print_section("Results Summary")
    print(f"Total samples tested: {len(all_predictions)}")
    print(f"Correct predictions: {correct}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    
    # Per-class accuracy
    print_section("Per-Class Accuracy")
    print(f"{'Emotion':<12} {'Correct':<10} {'Total':<10} {'Accuracy'}")
    print("-" * 45)
    
    for emotion_idx, emotion in enumerate(EMOTIONS):
        class_mask = np.array(all_labels) == emotion_idx
        class_total = np.sum(class_mask)
        if class_total > 0:
            class_correct = np.sum((np.array(all_predictions) == emotion_idx) & class_mask)
            class_acc = class_correct / class_total * 100
            print(f"{emotion:<12} {class_correct:<10} {class_total:<10} {class_acc:.1f}%")
    
    return accuracy


# =============================================================================
# COMBINED TEST
# =============================================================================

def test_both_models(num_samples: int = 10):
    """Test both facial and speech models."""
    results = {}
    
    # Test facial model
    facial_acc = test_facial_model(num_samples)
    if facial_acc is not None:
        results['facial'] = facial_acc
    
    # Test speech model
    speech_acc = test_speech_model(num_samples)
    if speech_acc is not None:
        results['speech'] = speech_acc
    
    # Print combined results
    print_header("COMBINED RESULTS SUMMARY")
    
    if 'facial' in results:
        print(f"  Facial Emotion (FER2013):  {results['facial']:.2f}%")
    else:
        print(f"  Facial Emotion (FER2013):  Not tested")
    
    if 'speech' in results:
        print(f"  Speech Emotion (RAVDESS):  {results['speech']:.2f}%")
    else:
        print(f"  Speech Emotion (RAVDESS):  Not tested")
    
    if 'facial' in results and 'speech' in results:
        avg = (results['facial'] + results['speech']) / 2
        print(f"\n  Average Accuracy:          {avg:.2f}%")
    
    print("\n" + "=" * 70)
    
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Test Multimodal Emotion Recognition Models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test_models.py --test all          # Test both models
    python test_models.py --test facial       # Test facial model only
    python test_models.py --test speech       # Test speech model only
    python test_models.py --samples 20        # Show 20 sample predictions
        """
    )
    
    parser.add_argument(
        '--test', 
        choices=['all', 'facial', 'speech'],
        default='all',
        help='Which model(s) to test (default: all)'
    )
    
    parser.add_argument(
        '--samples',
        type=int,
        default=10,
        help='Number of sample predictions to display (default: 10)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("  MULTIMODAL EMOTION RECOGNITION - MODEL TESTING")
    print("=" * 70)
    print(f"  Test mode: {args.test}")
    print(f"  Sample predictions to display: {args.samples}")
    
    if args.test == 'all':
        test_both_models(args.samples)
    elif args.test == 'facial':
        test_facial_model(args.samples)
    elif args.test == 'speech':
        test_speech_model(args.samples)


if __name__ == '__main__':
    main()
