"""
Quick Model Testing Script
Tests both facial and speech models on small sample data
"""

import os
import sys
import numpy as np

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['HF_DISABLE_TF'] = '1'

print("=" * 60)
print("QUICK MODEL TEST - Multimodal Emotion Recognition")
print("=" * 60)

# ============================================================================
# TEST 1: FACIAL EMOTION MODEL
# ============================================================================
print("\n[1/2] TESTING FACIAL EMOTION MODEL")
print("-" * 40)

try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    
    # Load model
    model_path = "models/facial/facial_emotion_best.keras"
    if os.path.exists(model_path):
        facial_model = tf.keras.models.load_model(model_path, compile=False)
        print(f"✓ Loaded: {model_path}")
        
        # Create random test images (48x48 grayscale)
        test_images = np.random.rand(10, 48, 48, 1).astype(np.float32)
        
        # Predict
        predictions = facial_model.predict(test_images, verbose=0)
        
        emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        print(f"✓ Model works! Input shape: {test_images.shape}")
        print(f"✓ Output shape: {predictions.shape}")
        print(f"\nSample predictions on random data:")
        for i in range(3):
            pred_class = np.argmax(predictions[i])
            confidence = predictions[i][pred_class] * 100
            print(f"  Sample {i+1}: {emotions[pred_class]} ({confidence:.1f}%)")
        
        print(f"\n✓ FACIAL MODEL: WORKING")
    else:
        print(f"✗ Model not found: {model_path}")
        
except Exception as e:
    print(f"✗ Facial model error: {e}")

# ============================================================================
# TEST 2: SPEECH EMOTION MODEL (Wav2Vec2)
# ============================================================================
print("\n[2/2] TESTING SPEECH EMOTION MODEL (Wav2Vec2)")
print("-" * 40)

try:
    import torch
    from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
    
    model_path = "outputs/checkpoints/hf_wav2vec2_ravdess_final"
    
    if os.path.exists(model_path):
        # Load everything from local checkpoint (no internet needed)
        print("Loading Wav2Vec2 from local checkpoint...")
        processor = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=True)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        model.eval()
        print(f"✓ Loaded: {model_path}")
        
        # Create random audio (16kHz, 3 seconds)
        test_audio = np.random.randn(48000).astype(np.float32)  # 3 sec at 16kHz
        
        # Process and predict
        inputs = processor(test_audio, sampling_rate=16000, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        
        emotions = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']
        
        pred_class = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_class].item() * 100
        
        print(f"✓ Model works! Audio length: 3 seconds")
        print(f"✓ Output: 8 emotion classes")
        print(f"\nPrediction on random noise:")
        print(f"  {emotions[pred_class]} ({confidence:.1f}%)")
        
        print(f"\n✓ SPEECH MODEL (Wav2Vec2): WORKING")
        print(f"  Reported accuracy: 88.89%")
    else:
        print(f"✗ Model not found: {model_path}")
        
except Exception as e:
    print(f"✗ Speech model error: {e}")

# ============================================================================
# TEST 3: Quick test with real audio file if available
# ============================================================================
print("\n[BONUS] TESTING WITH REAL RAVDESS AUDIO")
print("-" * 40)

try:
    import librosa
    
    # Find a RAVDESS audio file
    ravdess_path = "src/data/ravdess"
    audio_file = None
    
    if os.path.exists(ravdess_path):
        for root, dirs, files in os.walk(ravdess_path):
            for f in files:
                if f.endswith('.wav'):
                    audio_file = os.path.join(root, f)
                    break
            if audio_file:
                break
    
    if audio_file:
        # Parse emotion from filename
        filename = os.path.basename(audio_file)
        parts = filename.split('-')
        if len(parts) >= 3:
            emotion_code = int(parts[2])
            emotions = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']
            true_emotion = emotions[emotion_code - 1]
        
        # Load audio
        audio, sr = librosa.load(audio_file, sr=16000)
        print(f"✓ Loaded: {filename}")
        print(f"  True emotion: {true_emotion}")
        
        # Predict
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        
        pred_class = torch.argmax(probs, dim=-1).item()
        pred_emotion = emotions[pred_class]
        confidence = probs[0][pred_class].item() * 100
        
        print(f"  Predicted: {pred_emotion} ({confidence:.1f}%)")
        
        if pred_emotion == true_emotion:
            print(f"  ✓ CORRECT!")
        else:
            print(f"  ✗ Incorrect (model predicted {pred_emotion})")
    else:
        print("No RAVDESS audio files found")
        
except Exception as e:
    print(f"Real audio test skipped: {e}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)
print("""
Models Available:
  - Facial CNN: ~69% accuracy on FER2013
  - Wav2Vec2:   88.89% accuracy on RAVDESS

To run real-time demo:
  $env:HF_DISABLE_TF='1'
  python realtime_demo.py
""")
