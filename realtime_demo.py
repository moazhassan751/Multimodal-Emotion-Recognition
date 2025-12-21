"""
Real-time Multimodal Emotion Recognition Demo
Uses webcam for facial emotion and microphone for speech emotion

Controls:
- Press 'q' to quit
- Press 'r' to record 3 seconds of audio for speech analysis
- Press 's' to toggle speech-only mode
- Press 'f' to toggle face-only mode
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import threading
import time
import os
import warnings
warnings.filterwarnings('ignore')

# Try to import audio libraries
try:
    import pyaudio
    AUDIO_AVAILABLE = True
except ImportError:
    print("PyAudio not installed. Speech recognition disabled.")
    print("Install with: pip install pyaudio")
    AUDIO_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    print("Librosa not installed. Speech recognition disabled.")
    print("Install with: pip install librosa")
    LIBROSA_AVAILABLE = False

# Try to import Wav2Vec2 for high-accuracy speech recognition (88.89%)
WAV2VEC2_AVAILABLE = False
wav2vec2_model = None
wav2vec2_extractor = None

def load_wav2vec2_model(model_path: str = "outputs/checkpoints/hf_wav2vec2_ravdess_final"):
    """Lazy load Wav2Vec2 model."""
    global WAV2VEC2_AVAILABLE, wav2vec2_model, wav2vec2_extractor
    if wav2vec2_model is not None:
        return True
    try:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
        wav2vec2_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
        wav2vec2_model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
        wav2vec2_model.eval()
        WAV2VEC2_AVAILABLE = True
        print(f"✓ Loaded Wav2Vec2 model (88.89% accuracy): {model_path}")
        return True
    except Exception as e:
        print(f"✗ Wav2Vec2 not available: {e}")
        WAV2VEC2_AVAILABLE = False
        return False

# Paths
FACIAL_MODEL_PATH = "models/facial/facial_emotion_best.keras"
SPEECH_MODEL_PATH = "outputs/checkpoints/speech_emotion_best.keras"
WAV2VEC2_MODEL_PATH = "outputs/checkpoints/hf_wav2vec2_ravdess_final"
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# Speech backend: "wav2vec2" (recommended, 88.89% acc) or "keras" (MFCC CNN-LSTM)
SPEECH_BACKEND = "wav2vec2"

# Emotion labels
FACIAL_EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
SPEECH_EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

# Colors for emotions (BGR)
EMOTION_COLORS = {
    'angry': (0, 0, 255),      # Red
    'disgust': (0, 128, 0),    # Green
    'fear': (128, 0, 128),     # Purple
    'happy': (0, 255, 255),    # Yellow
    'sad': (255, 0, 0),        # Blue
    'surprise': (0, 165, 255), # Orange
    'neutral': (128, 128, 128),# Gray
    'calm': (255, 200, 100),   # Light blue
    'fearful': (128, 0, 128),  # Purple
    'surprised': (0, 165, 255) # Orange
}


class RealtimeEmotionRecognizer:
    def __init__(self, speech_backend: str = SPEECH_BACKEND):
        self.facial_model = None
        self.speech_model = None
        self.face_cascade = None
        self.speech_backend = speech_backend  # "wav2vec2" or "keras"
        
        # State
        self.current_facial_emotion = "detecting..."
        self.current_speech_emotion = "press 'r' to record"
        self.facial_confidence = 0.0
        self.speech_confidence = 0.0
        self.fused_emotion = "waiting..."
        self.fused_confidence = 0.0
        
        # Audio recording state
        self.is_recording = False
        self.audio_data = []
        
        # Mode flags
        self.show_face = True
        self.show_speech = True
        
        # Audio parameters (16kHz for Wav2Vec2, 22050 for Keras MFCC)
        self.SAMPLE_RATE = 16000 if speech_backend == "wav2vec2" else 22050
        self.RECORD_SECONDS = 3
        self.CHUNK = 1024
        
    def load_models(self):
        """Load facial and speech models."""
        print("Loading models...")
        print(f"Speech backend: {self.speech_backend}")
        
        # Load facial model
        if os.path.exists(FACIAL_MODEL_PATH):
            self.facial_model = load_model(FACIAL_MODEL_PATH, compile=False)
            print(f"✓ Loaded facial model: {FACIAL_MODEL_PATH}")
        else:
            print(f"✗ Facial model not found: {FACIAL_MODEL_PATH}")
            return False
        
        # Load speech model based on backend
        if self.speech_backend == "wav2vec2":
            if os.path.exists(WAV2VEC2_MODEL_PATH) and AUDIO_AVAILABLE:
                load_wav2vec2_model(WAV2VEC2_MODEL_PATH)
            else:
                print("✗ Wav2Vec2 model not available, falling back to Keras")
                self.speech_backend = "keras"
        
        if self.speech_backend == "keras":
            if os.path.exists(SPEECH_MODEL_PATH) and AUDIO_AVAILABLE and LIBROSA_AVAILABLE:
                self.speech_model = load_model(SPEECH_MODEL_PATH, compile=False)
                print(f"✓ Loaded Keras speech model: {SPEECH_MODEL_PATH}")
            else:
                print("✗ Speech model not available (missing model or audio libraries)")
        
        # Load face cascade
        self.face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
        if self.face_cascade.empty():
            print("✗ Failed to load face cascade")
            return False
        print("✓ Loaded face cascade")
        
        return True
    
    def preprocess_face(self, face_img):
        """Preprocess face image for the model."""
        # Resize to 48x48
        face_resized = cv2.resize(face_img, (48, 48))
        
        # Convert to grayscale if needed
        if len(face_resized.shape) == 3:
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_resized
        
        # Normalize
        face_normalized = face_gray.astype('float32') / 255.0
        
        # Reshape for model
        face_input = face_normalized.reshape(1, 48, 48, 1)
        
        return face_input
    
    def predict_facial_emotion(self, face_img):
        """Predict emotion from face image."""
        if self.facial_model is None:
            return "no model", 0.0
        
        try:
            face_input = self.preprocess_face(face_img)
            predictions = self.facial_model.predict(face_input, verbose=0)[0]
            
            emotion_idx = np.argmax(predictions)
            confidence = predictions[emotion_idx]
            emotion = FACIAL_EMOTIONS[emotion_idx]
            
            return emotion, float(confidence)
        except Exception as e:
            print(f"Facial prediction error: {e}")
            return "error", 0.0
    
    def extract_speech_features(self, audio_signal, sr):
        """Extract MFCC features from audio."""
        try:
            # Extract MFCCs
            mfccs = librosa.feature.mfcc(y=audio_signal, sr=sr, n_mfcc=128)
            
            # Delta features
            delta_mfccs = librosa.feature.delta(mfccs)
            
            # Stack features
            features = np.stack([mfccs, delta_mfccs], axis=-1)
            
            # Pad or truncate to fixed size (130 time steps)
            target_length = 130
            if features.shape[1] < target_length:
                pad_width = target_length - features.shape[1]
                features = np.pad(features, ((0, 0), (0, pad_width), (0, 0)), mode='constant')
            else:
                features = features[:, :target_length, :]
            
            # Reshape for model: (1, 128, 130, 2)
            features = features.reshape(1, 128, 130, 2)
            
            return features
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def predict_speech_emotion(self, audio_signal, sr):
        """Predict emotion from audio signal using Wav2Vec2 or Keras."""
        if self.speech_backend == "wav2vec2":
            return self._predict_speech_wav2vec2(audio_signal, sr)
        else:
            return self._predict_speech_keras(audio_signal, sr)
    
    def _predict_speech_wav2vec2(self, audio_signal, sr):
        """Predict using Wav2Vec2 (88.89% accuracy)."""
        global wav2vec2_model, wav2vec2_extractor
        
        if wav2vec2_model is None:
            return "no model", 0.0
        
        try:
            import torch
            
            # Ensure float32
            if audio_signal.dtype != np.float32:
                audio_signal = audio_signal.astype(np.float32)
            
            # Resample to 16kHz if needed
            if sr != 16000:
                audio_signal = librosa.resample(audio_signal, orig_sr=sr, target_sr=16000)
            
            inputs = wav2vec2_extractor(audio_signal, sampling_rate=16000, return_tensors="pt", padding=True)
            
            with torch.no_grad():
                logits = wav2vec2_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            
            emotion_idx = int(np.argmax(probs))
            confidence = float(probs[emotion_idx])
            emotion = SPEECH_EMOTIONS[emotion_idx]
            
            return emotion, confidence
        except Exception as e:
            print(f"Wav2Vec2 prediction error: {e}")
            return "error", 0.0
    
    def _predict_speech_keras(self, audio_signal, sr):
        """Predict using Keras MFCC model."""
        if self.speech_model is None:
            return "no model", 0.0
        
        try:
            features = self.extract_speech_features(audio_signal, sr)
            if features is None:
                return "error", 0.0
            
            predictions = self.speech_model.predict(features, verbose=0)[0]
            
            emotion_idx = np.argmax(predictions)
            confidence = predictions[emotion_idx]
            emotion = SPEECH_EMOTIONS[emotion_idx]
            
            return emotion, float(confidence)
        except Exception as e:
            print(f"Speech prediction error: {e}")
            return "error", 0.0
    
    def record_audio(self):
        """Record audio from microphone."""
        if not AUDIO_AVAILABLE:
            self.current_speech_emotion = "PyAudio not installed"
            return
        
        self.is_recording = True
        self.current_speech_emotion = "Recording..."
        
        try:
            p = pyaudio.PyAudio()
            
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.SAMPLE_RATE,
                input=True,
                frames_per_buffer=self.CHUNK
            )
            
            print(f"Recording for {self.RECORD_SECONDS} seconds...")
            frames = []
            
            for i in range(0, int(self.SAMPLE_RATE / self.CHUNK * self.RECORD_SECONDS)):
                data = stream.read(self.CHUNK, exception_on_overflow=False)
                frames.append(np.frombuffer(data, dtype=np.float32))
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            # Convert to numpy array
            audio_signal = np.concatenate(frames)
            
            # Predict emotion
            self.current_speech_emotion = "Analyzing..."
            emotion, confidence = self.predict_speech_emotion(audio_signal, self.SAMPLE_RATE)
            
            self.current_speech_emotion = emotion
            self.speech_confidence = confidence
            
            # Update fused emotion
            self.update_fused_emotion()
            
            print(f"Speech emotion: {emotion} ({confidence*100:.1f}%)")
            
        except Exception as e:
            print(f"Recording error: {e}")
            self.current_speech_emotion = f"Error: {str(e)[:20]}"
        
        self.is_recording = False
    
    def update_fused_emotion(self):
        """Fuse facial and speech emotions."""
        # Map emotions to common set
        emotion_map = {
            'calm': 'neutral',
            'fearful': 'fear',
            'surprised': 'surprise'
        }
        
        facial = emotion_map.get(self.current_facial_emotion, self.current_facial_emotion)
        speech = emotion_map.get(self.current_speech_emotion, self.current_speech_emotion)
        
        # Weight speech higher if confidence is good
        if self.speech_confidence > 0.5 and self.facial_confidence > 0.5:
            # Use the one with higher confidence
            if self.speech_confidence > self.facial_confidence:
                self.fused_emotion = speech
                self.fused_confidence = self.speech_confidence
            else:
                self.fused_emotion = facial
                self.fused_confidence = self.facial_confidence
        elif self.facial_confidence > 0.3:
            self.fused_emotion = facial
            self.fused_confidence = self.facial_confidence
        else:
            self.fused_emotion = "uncertain"
            self.fused_confidence = 0.0
    
    def draw_info(self, frame):
        """Draw emotion information on frame."""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay for text background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Title
        cv2.putText(frame, "Multimodal Emotion Recognition", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Facial emotion
        facial_color = EMOTION_COLORS.get(self.current_facial_emotion, (255, 255, 255))
        cv2.putText(frame, f"Face: {self.current_facial_emotion} ({self.facial_confidence*100:.0f}%)", 
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, facial_color, 2)
        
        # Speech emotion
        speech_color = EMOTION_COLORS.get(self.current_speech_emotion, (255, 255, 255))
        cv2.putText(frame, f"Voice: {self.current_speech_emotion} ({self.speech_confidence*100:.0f}%)", 
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, speech_color, 2)
        
        # Fused emotion
        fused_color = EMOTION_COLORS.get(self.fused_emotion, (255, 255, 255))
        cv2.putText(frame, f"Fused: {self.fused_emotion} ({self.fused_confidence*100:.0f}%)", 
                    (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fused_color, 2)
        
        # Recording indicator
        if self.is_recording:
            cv2.circle(frame, (330, 35), 10, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (300, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Controls
        cv2.putText(frame, "Q:Quit  R:Record  S:Speech  F:Face", (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """Main loop for real-time recognition."""
        print("\n" + "="*50)
        print("REAL-TIME MULTIMODAL EMOTION RECOGNITION")
        print("="*50)
        
        if not self.load_models():
            print("Failed to load models. Exiting.")
            return
        
        # Open webcam with DirectShow backend (more reliable on Windows)
        print("\nOpening webcam...")
        cap = None
        
        # Try DirectShow first (Windows), then default
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    backend_name = "DirectShow" if backend == cv2.CAP_DSHOW else "Default"
                    print(f"✓ Webcam opened with {backend_name} backend")
                    break
            cap.release()
            cap = None
        
        if cap is None or not cap.isOpened():
            print("✗ Failed to open webcam. Please check camera connection.")
            return
        
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("\nStarting webcam...")
        print("Controls:")
        print("  Q - Quit")
        print("  R - Record audio (3 seconds)")
        print("  S - Toggle speech display")
        print("  F - Toggle face display")
        print("="*50 + "\n")
        
        frame_count = 0
        consecutive_failures = 0
        max_failures = 10
        
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    print(f"Too many frame capture failures ({consecutive_failures}). Exiting.")
                    break
                continue
            
            consecutive_failures = 0  # Reset on successful read
            
            # Flip horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces every 3 frames for performance
            if frame_count % 3 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )
                
                # Process largest face
                if len(faces) > 0:
                    # Get largest face
                    largest_face = max(faces, key=lambda f: f[2] * f[3])
                    x, y, w, h = largest_face
                    
                    # Extract face region
                    face_roi = frame[y:y+h, x:x+w]
                    
                    # Predict emotion
                    emotion, confidence = self.predict_facial_emotion(face_roi)
                    self.current_facial_emotion = emotion
                    self.facial_confidence = confidence
                    
                    # Update fused emotion
                    self.update_fused_emotion()
                    
                    # Draw rectangle around face
                    color = EMOTION_COLORS.get(emotion, (255, 255, 255))
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    # Draw emotion label above face
                    label = f"{emotion} {confidence*100:.0f}%"
                    cv2.putText(frame, label, (x, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw info panel
            frame = self.draw_info(frame)
            
            # Show frame
            cv2.imshow("Multimodal Emotion Recognition", frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r') and not self.is_recording:
                # Start recording in background thread
                if AUDIO_AVAILABLE and LIBROSA_AVAILABLE:
                    thread = threading.Thread(target=self.record_audio)
                    thread.start()
                else:
                    print("Audio libraries not available")
            elif key == ord('s'):
                self.show_speech = not self.show_speech
            elif key == ord('f'):
                self.show_face = not self.show_face
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()
        print("\nDemo ended.")


def main():
    recognizer = RealtimeEmotionRecognizer()
    recognizer.run()


if __name__ == "__main__":
    main()
