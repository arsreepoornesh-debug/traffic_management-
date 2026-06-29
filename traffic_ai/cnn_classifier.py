"""
CNN Traffic Congestion Classifier
Classifies traffic congestion into Low / Medium / High using CNN
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Dict, Optional, Tuple
import os


class TrafficCNNClassifier:
    """
    CNN-based traffic congestion classifier.
    Classifies traffic into: Low, Medium, High congestion levels.
    """
    
    def __init__(self, model_path: Optional[str] = None, input_size: Tuple[int, int] = (224, 224)):
        """
        Initialize CNN classifier.
        
        Args:
            model_path: Path to saved model (if None, creates new model)
            input_size: Input image size (height, width)
        """
        self.input_size = input_size
        self.num_classes = 3  # Low, Medium, High
        self.class_names = ['Low', 'Medium', 'High']
        
        if model_path and os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            print(f"Loaded CNN model from {model_path}")
        else:
            self.model = self._build_model()
            print("Created new CNN model (untrained)")
        
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def _build_model(self) -> keras.Model:
        """
        Build CNN architecture for traffic classification.
        
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(*self.input_size, 3)),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for CNN input.
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            Preprocessed image (RGB, resized, normalized)
        """
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # Resize to model input size
        image_resized = cv2.resize(image_rgb, self.input_size)
        
        # Normalize to [0, 1]
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch
    
    def classify(self, image: np.ndarray) -> Dict:
        """
        Classify traffic congestion level from image.
        
        Args:
            image: Input image frame (BGR format)
            
        Returns:
            Dictionary with classification results:
                - congestion_level: 'Low', 'Medium', or 'High'
                - level_id: 0 (Low), 1 (Medium), 2 (High)
                - confidence: Confidence score
                - probabilities: Probability for each class
        """
        # Preprocess image
        processed_image = self.preprocess_image(image)
        
        # Predict
        predictions = self.model.predict(processed_image, verbose=0)
        
        # Get predicted class
        predicted_class_id = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_id])
        
        # Create probabilities dictionary
        probabilities = {
            self.class_names[i]: float(predictions[0][i])
            for i in range(self.num_classes)
        }
        
        return {
            'congestion_level': self.class_names[predicted_class_id],
            'level_id': int(predicted_class_id),
            'confidence': confidence,
            'probabilities': probabilities
        }
    
    def train(self, train_data, val_data, epochs: int = 50, 
              batch_size: int = 32, save_path: str = "data/models/cnn_traffic.h5"):
        """
        Train the CNN model.
        
        Args:
            train_data: Training data generator or dataset
            val_data: Validation data generator or dataset
            epochs: Number of training epochs
            batch_size: Batch size
            save_path: Path to save trained model
        """
        # Callbacks
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        history = self.model.fit(
            train_data,
            validation_data=val_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"Model trained and saved to {save_path}")
        return history
    
    def save_model(self, path: str):
        """Save model to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"Model saved to {path}")


if __name__ == "__main__":
    # Test the classifier
    classifier = TrafficCNNClassifier()
    print("CNN Classifier initialized successfully!")
    print("Usage: classifier.classify(image)")

