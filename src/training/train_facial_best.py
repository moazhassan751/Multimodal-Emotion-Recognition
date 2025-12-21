"""
Best Facial Emotion Recognition Model - Optimized for FER2013

This script implements the best practices for FER2013:
1. VGGNet-inspired architecture (proven best for small grayscale faces)
2. Heavy data augmentation
3. Label smoothing for noisy labels
4. Class-balanced training
5. Cosine annealing learning rate
6. Test-time augmentation for inference

Target: Maximum accuracy with efficient inference
"""

import os
import sys
import numpy as np
import cv2
from datetime import datetime
from typing import Dict, Optional, Tuple
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger, LearningRateScheduler
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
NUM_CLASSES = 7
IMAGE_SIZE = 48


def create_best_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Best performing model for FER2013 - VGG-style with modern improvements.
    
    Architecture based on top FER2013 solutions:
    - Deep VGG-style blocks with BatchNorm
    - Global Average Pooling (reduces overfitting)
    - Dropout regularization
    - He initialization
    """
    inputs = layers.Input(shape=input_shape)
    
    # Block 1: 48x48 -> 24x24
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 2: 24x24 -> 12x12
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 3: 12x12 -> 6x6
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 4: 6x6 -> 3x3
    x = layers.Conv2D(512, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(512, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(512, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Global Average Pooling - better than flatten for generalization
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense layers
    x = layers.Dense(512, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    
    x = layers.Dense(256, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='FER2013_Best')
    return model


def load_fer2013_data(data_path: str):
    """Load FER2013 data from directory structure."""
    train_dir = os.path.join(data_path, 'train')
    test_dir = os.path.join(data_path, 'test')
    
    def load_split(directory):
        images, labels = [], []
        count = 0
        
        for emotion_idx, emotion_name in enumerate(EMOTIONS):
            emotion_dir = os.path.join(directory, emotion_name)
            if not os.path.exists(emotion_dir):
                continue
            
            for img_file in os.listdir(emotion_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                img_path = os.path.join(emotion_dir, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                    images.append(img)
                    labels.append(emotion_idx)
                    count += 1
                    
                    if count % 5000 == 0:
                        logger.info(f"  Loaded {count} images...")
        
        return np.array(images), np.array(labels)
    
    logger.info("Loading training data...")
    X_train, y_train = load_split(train_dir)
    logger.info("Loading test data...")
    X_test, y_test = load_split(test_dir)
    
    # Normalize to [0, 1]
    X_train = X_train.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1).astype('float32') / 255.0
    X_test = X_test.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1).astype('float32') / 255.0
    
    logger.info(f"Loaded: Train={len(X_train)}, Test={len(X_test)}")
    
    # Print class distribution
    unique, counts = np.unique(y_train, return_counts=True)
    logger.info("Class distribution:")
    for idx, cnt in zip(unique, counts):
        logger.info(f"  {EMOTION_LABELS[idx]}: {cnt} ({100*cnt/len(y_train):.1f}%)")
    
    return X_train, y_train, X_test, y_test


def cosine_annealing_schedule(epoch, lr, total_epochs=100, min_lr=1e-6):
    """Cosine annealing learning rate schedule."""
    return min_lr + 0.5 * (lr - min_lr) * (1 + np.cos(np.pi * epoch / total_epochs))


def test_time_augmentation(model, X, num_augmentations=10):
    """Apply test-time augmentation and average predictions."""
    predictions = []
    
    # Original
    predictions.append(model.predict(X, verbose=0))
    
    # Horizontal flip
    X_flip = np.flip(X, axis=2)
    predictions.append(model.predict(X_flip, verbose=0))
    
    # Augmentations
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    
    for _ in range(num_augmentations - 2):
        X_aug = np.array([datagen.random_transform(x) for x in X])
        predictions.append(model.predict(X_aug, verbose=0))
    
    return np.mean(predictions, axis=0)


def train_best_model(
    data_path: str = 'src/data',
    epochs: int = 100,
    batch_size: int = 64,
    output_dir: str = 'outputs'
):
    """Train the best FER2013 model."""
    
    # Set seeds
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Create directories
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    log_dir = os.path.join(output_dir, 'logs')
    model_dir = 'models/facial'
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # Load data
    X_train, y_train, X_test, y_test = load_fer2013_data(data_path)
    
    # Split train into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Convert to categorical with label smoothing
    label_smoothing = 0.1
    y_train_cat = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_train_cat = y_train_cat * (1 - label_smoothing) + label_smoothing / NUM_CLASSES
    y_val_cat = keras.utils.to_categorical(y_val, NUM_CLASSES)
    y_test_cat = keras.utils.to_categorical(y_test, NUM_CLASSES)
    
    # Compute class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(class_weights))
    logger.info("Class weights:")
    for idx, weight in class_weight_dict.items():
        logger.info(f"  {EMOTION_LABELS[idx]}: {weight:.3f}")
    
    # Create model
    model = create_best_model()
    model.summary()
    
    # Compile with Adam optimizer
    initial_lr = 0.001
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=initial_lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Data augmentation - aggressive but realistic
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        shear_range=0.1,
        fill_mode='nearest'
    )
    
    # Callbacks
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'facial_best_checkpoint.keras'),
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=20,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1
        ),
        TensorBoard(
            log_dir=os.path.join(log_dir, f'facial_best_{timestamp}'),
            histogram_freq=0
        ),
        CSVLogger(
            os.path.join(log_dir, f'facial_best_{timestamp}.csv')
        )
    ]
    
    # Train
    logger.info("=" * 60)
    logger.info("TRAINING BEST MODEL")
    logger.info("=" * 60)
    
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=batch_size),
        steps_per_epoch=len(X_train) // batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val_cat),
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # Evaluate without TTA
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION (without TTA)")
    logger.info("=" * 60)
    
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    accuracy_no_tta = np.mean(y_pred_classes == y_test)
    
    logger.info(f"Test Accuracy (no TTA): {accuracy_no_tta:.4f} ({accuracy_no_tta*100:.2f}%)")
    
    # Evaluate with TTA
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION (with TTA - 10 augmentations)")
    logger.info("=" * 60)
    
    y_pred_tta = test_time_augmentation(model, X_test, num_augmentations=10)
    y_pred_tta_classes = np.argmax(y_pred_tta, axis=1)
    accuracy_tta = np.mean(y_pred_tta_classes == y_test)
    
    logger.info(f"Test Accuracy (with TTA): {accuracy_tta:.4f} ({accuracy_tta*100:.2f}%)")
    
    # Classification report
    logger.info("\nClassification Report (with TTA):")
    print(classification_report(y_test, y_pred_tta_classes, target_names=EMOTION_LABELS))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_tta_classes)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix (Accuracy: {accuracy_tta*100:.2f}%)')
    plt.colorbar()
    tick_marks = np.arange(len(EMOTION_LABELS))
    plt.xticks(tick_marks, EMOTION_LABELS, rotation=45)
    plt.yticks(tick_marks, EMOTION_LABELS)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, 'confusion_matrix_best.png'), dpi=150)
    plt.close()
    
    # Save model
    model_path = os.path.join(model_dir, 'facial_emotion_best.keras')
    model.save(model_path)
    logger.info(f"\nModel saved to: {model_path}")
    
    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Best Validation Accuracy: {max(history.history['val_accuracy']):.4f}")
    logger.info(f"Test Accuracy (no TTA):   {accuracy_no_tta:.4f}")
    logger.info(f"Test Accuracy (with TTA): {accuracy_tta:.4f}")
    logger.info("=" * 60)
    
    if accuracy_tta >= 0.70:
        logger.info("✅ Excellent result for FER2013!")
    elif accuracy_tta >= 0.65:
        logger.info("✅ Good result for FER2013!")
    
    return model, history, accuracy_tta


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Best FER2013 Model')
    parser.add_argument('--data-path', type=str, default='src/data',
                       help='Path to data directory')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size')
    args = parser.parse_args()
    
    model, history, accuracy = train_best_model(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
