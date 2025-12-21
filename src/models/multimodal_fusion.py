"""
Multimodal Emotion Recognition - Fusion Model
Combines FER2013 (facial) and RAVDESS (speech) models

FER2013 Model: 69% accuracy (7 classes)
RAVDESS Model: 75% accuracy (8 classes)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Concatenate, 
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths to best models
FACIAL_MODEL_PATH = "models/facial/facial_emotion_best.keras"
SPEECH_MODEL_PATH = "outputs/checkpoints/speech_emotion_best.keras"

# Common emotions between FER2013 and RAVDESS
# FER2013: angry, disgust, fear, happy, sad, surprise, neutral (7 classes)
# RAVDESS: neutral, calm, happy, sad, angry, fearful, disgust, surprised (8 classes)
# Common: angry, disgust, fear, happy, sad, surprise, neutral (7 classes)

COMMON_EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(COMMON_EMOTIONS)

# Mapping from RAVDESS indices to common emotion indices
# RAVDESS order: 0=neutral, 1=calm, 2=happy, 3=sad, 4=angry, 5=fearful, 6=disgust, 7=surprised
# Common order: 0=angry, 1=disgust, 2=fear, 3=happy, 4=neutral, 5=sad, 6=surprise
RAVDESS_TO_COMMON = {
    0: 4,  # neutral -> neutral
    1: -1, # calm -> skip (not in FER2013)
    2: 3,  # happy -> happy
    3: 5,  # sad -> sad
    4: 0,  # angry -> angry
    5: 2,  # fearful -> fear
    6: 1,  # disgust -> disgust
    7: 6,  # surprised -> surprise
}

# FER2013 order matches common order already
FER2013_TO_COMMON = {i: i for i in range(7)}


class MultimodalFusionModel:
    """
    Late fusion model combining facial and speech emotion recognition.
    """
    
    def __init__(self, facial_model_path=None, speech_model_path=None):
        self.facial_model_path = facial_model_path or FACIAL_MODEL_PATH
        self.speech_model_path = speech_model_path or SPEECH_MODEL_PATH
        
        self.facial_model = None
        self.speech_model = None
        self.fusion_model = None
        
    def load_models(self):
        """Load pre-trained facial and speech models."""
        logger.info("Loading pre-trained models...")
        
        # Load facial model
        if os.path.exists(self.facial_model_path):
            self.facial_model = load_model(self.facial_model_path, compile=False)
            logger.info(f"✓ Loaded facial model: {self.facial_model_path}")
            logger.info(f"  Input shape: {self.facial_model.input_shape}")
            logger.info(f"  Output shape: {self.facial_model.output_shape}")
        else:
            raise FileNotFoundError(f"Facial model not found: {self.facial_model_path}")
        
        # Load speech model
        if os.path.exists(self.speech_model_path):
            self.speech_model = load_model(self.speech_model_path, compile=False)
            logger.info(f"✓ Loaded speech model: {self.speech_model_path}")
            logger.info(f"  Input shape: {self.speech_model.input_shape}")
            logger.info(f"  Output shape: {self.speech_model.output_shape}")
        else:
            raise FileNotFoundError(f"Speech model not found: {self.speech_model_path}")
    
    def build_fusion_model(self, fusion_type='concatenate', trainable_base=False):
        """
        Build fusion model combining facial and speech features.
        
        Args:
            fusion_type: 'concatenate', 'average', or 'attention'
            trainable_base: Whether to fine-tune base models
        """
        if self.facial_model is None or self.speech_model is None:
            self.load_models()
        
        # Freeze base models
        self.facial_model.trainable = trainable_base
        self.speech_model.trainable = trainable_base
        
        # Rename layers to avoid conflicts
        for layer in self.facial_model.layers:
            layer._name = 'facial_' + layer.name
        for layer in self.speech_model.layers:
            layer._name = 'speech_' + layer.name
        
        # Get feature layers (before final classification)
        # For facial model - get features before softmax
        facial_features = self._get_feature_layer(self.facial_model)
        speech_features = self._get_feature_layer(self.speech_model)
        
        logger.info(f"Facial features shape: {facial_features.shape}")
        logger.info(f"Speech features shape: {speech_features.shape}")
        
        # Define inputs
        facial_input = self.facial_model.input
        speech_input = self.speech_model.input
        
        if fusion_type == 'concatenate':
            # Concatenate features
            fused = Concatenate(name='fusion_concat')([facial_features, speech_features])
            
        elif fusion_type == 'average':
            # Project to same dimension and average
            proj_dim = 128
            facial_proj = Dense(proj_dim, activation='relu', name='facial_proj')(facial_features)
            speech_proj = Dense(proj_dim, activation='relu', name='speech_proj')(speech_features)
            fused = tf.keras.layers.Average(name='fusion_avg')([facial_proj, speech_proj])
            
        elif fusion_type == 'attention':
            # Attention-based fusion
            fused = self._attention_fusion(facial_features, speech_features)
        
        # Fusion classification head
        x = BatchNormalization(name='fusion_bn')(fused)
        x = Dropout(0.5, name='fusion_dropout1')(x)
        x = Dense(256, activation='relu', name='fusion_dense1',
                  kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
        x = BatchNormalization(name='fusion_bn2')(x)
        x = Dropout(0.3, name='fusion_dropout2')(x)
        x = Dense(128, activation='relu', name='fusion_dense2')(x)
        
        # Output layer - 7 common emotions
        output = Dense(NUM_CLASSES, activation='softmax', name='fusion_output')(x)
        
        # Create fusion model
        self.fusion_model = Model(
            inputs=[facial_input, speech_input],
            outputs=output,
            name='multimodal_fusion'
        )
        
        logger.info(f"\n✓ Built fusion model ({fusion_type})")
        self.fusion_model.summary(print_fn=logger.info)
        
        return self.fusion_model
    
    def _get_feature_layer(self, model):
        """Get features from the layer before final classification."""
        # Try to find a good feature layer
        for layer in reversed(model.layers):
            if 'dense' in layer.name.lower() and layer.output_shape[-1] > NUM_CLASSES:
                return layer.output
            if 'dropout' in layer.name.lower():
                continue
            if 'batch' in layer.name.lower():
                continue
        
        # If no suitable dense layer, use second to last layer
        return model.layers[-2].output
    
    def _attention_fusion(self, facial_feat, speech_feat):
        """Attention-based fusion of facial and speech features."""
        # Project to same dimension
        proj_dim = 128
        
        facial_proj = Dense(proj_dim, name='attn_facial_proj')(facial_feat)
        speech_proj = Dense(proj_dim, name='attn_speech_proj')(speech_feat)
        
        # Compute attention scores
        facial_attn = Dense(1, activation='sigmoid', name='facial_attention')(facial_proj)
        speech_attn = Dense(1, activation='sigmoid', name='speech_attention')(speech_proj)
        
        # Normalize attention
        total_attn = facial_attn + speech_attn + 1e-8
        facial_weight = facial_attn / total_attn
        speech_weight = speech_attn / total_attn
        
        # Weighted combination
        fused = facial_weight * facial_proj + speech_weight * speech_proj
        
        return fused
    
    def predict(self, facial_input, speech_input):
        """
        Predict emotion from both facial and speech inputs.
        
        Args:
            facial_input: Preprocessed facial image (48x48x1 for FER2013)
            speech_input: Preprocessed speech features (MFCCs)
            
        Returns:
            Predicted emotion and confidence scores
        """
        if self.fusion_model is None:
            raise ValueError("Fusion model not built. Call build_fusion_model() first.")
        
        # Ensure batch dimension
        if len(facial_input.shape) == 3:
            facial_input = np.expand_dims(facial_input, 0)
        if len(speech_input.shape) == 2:
            speech_input = np.expand_dims(speech_input, 0)
        
        # Predict
        predictions = self.fusion_model.predict([facial_input, speech_input], verbose=0)
        
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        emotion = COMMON_EMOTIONS[predicted_class]
        
        return {
            'emotion': emotion,
            'confidence': float(confidence),
            'all_scores': {COMMON_EMOTIONS[i]: float(predictions[0][i]) for i in range(NUM_CLASSES)}
        }
    
    def predict_weighted_average(self, facial_input, speech_input, 
                                  facial_weight=0.5, speech_weight=0.5):
        """
        Simple weighted average of individual model predictions.
        No fusion model needed - uses pre-trained models directly.
        
        Args:
            facial_input: Preprocessed facial image
            speech_input: Preprocessed speech features
            facial_weight: Weight for facial prediction (default 0.5)
            speech_weight: Weight for speech prediction (default 0.5)
        """
        if self.facial_model is None or self.speech_model is None:
            self.load_models()
        
        # Ensure batch dimension
        if len(facial_input.shape) == 3:
            facial_input = np.expand_dims(facial_input, 0)
        if len(speech_input.shape) == 2:
            speech_input = np.expand_dims(speech_input, 0)
        
        # Get individual predictions
        facial_pred = self.facial_model.predict(facial_input, verbose=0)[0]
        speech_pred = self.speech_model.predict(speech_input, verbose=0)[0]
        
        # Map RAVDESS predictions to common emotions
        speech_pred_mapped = np.zeros(NUM_CLASSES)
        for ravdess_idx, common_idx in RAVDESS_TO_COMMON.items():
            if common_idx >= 0 and ravdess_idx < len(speech_pred):
                speech_pred_mapped[common_idx] = speech_pred[ravdess_idx]
        
        # Normalize
        if speech_pred_mapped.sum() > 0:
            speech_pred_mapped /= speech_pred_mapped.sum()
        
        # Weighted average
        combined = facial_weight * facial_pred + speech_weight * speech_pred_mapped
        combined /= combined.sum()  # Normalize
        
        predicted_class = np.argmax(combined)
        confidence = combined[predicted_class]
        emotion = COMMON_EMOTIONS[predicted_class]
        
        return {
            'emotion': emotion,
            'confidence': float(confidence),
            'facial_emotion': COMMON_EMOTIONS[np.argmax(facial_pred)],
            'speech_emotion': COMMON_EMOTIONS[np.argmax(speech_pred_mapped)],
            'all_scores': {COMMON_EMOTIONS[i]: float(combined[i]) for i in range(NUM_CLASSES)}
        }
    
    def save(self, path):
        """Save the fusion model."""
        if self.fusion_model is not None:
            self.fusion_model.save(path)
            logger.info(f"✓ Saved fusion model to: {path}")
        else:
            logger.warning("No fusion model to save")
    
    def load(self, path):
        """Load a saved fusion model."""
        self.fusion_model = load_model(path, compile=False)
        logger.info(f"✓ Loaded fusion model from: {path}")


def create_fusion_model():
    """Quick function to create and return the fusion model."""
    fusion = MultimodalFusionModel()
    fusion.load_models()
    model = fusion.build_fusion_model(fusion_type='concatenate')
    return fusion, model


if __name__ == "__main__":
    # Demo
    logger.info("="*60)
    logger.info("MULTIMODAL FUSION MODEL")
    logger.info("="*60)
    
    fusion = MultimodalFusionModel()
    
    try:
        fusion.load_models()
        model = fusion.build_fusion_model(fusion_type='concatenate')
        
        # Save the fusion model
        save_path = "models/fusion/multimodal_fusion.keras"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fusion.save(save_path)
        
        logger.info("\n" + "="*60)
        logger.info("SUMMARY")
        logger.info("="*60)
        logger.info(f"Facial Model: 69% accuracy (FER2013)")
        logger.info(f"Speech Model: 75% accuracy (RAVDESS)")
        logger.info(f"Fusion Model: {save_path}")
        logger.info(f"Common Emotions: {COMMON_EMOTIONS}")
        logger.info("="*60)
        
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}")
        logger.info("Please ensure both models are trained and saved.")
