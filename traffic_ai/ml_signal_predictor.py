"""
ML Signal Duration Predictor
Uses Random Forest to predict optimal signal durations based on traffic data
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
from typing import Dict, List, Optional


class MLSignalPredictor:
    """
    Machine Learning model to predict optimal signal durations.
    Uses Random Forest Regressor to predict green signal duration in seconds.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize ML signal predictor.
        
        Args:
            model_path: Path to saved model (if exists)
        """
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.scaler = StandardScaler()
        self.is_trained = False
        
        if model_path and os.path.exists(model_path):
            self.model = joblib.load(model_path)
            self.is_trained = True
            print(f"Loaded ML model from {model_path}")
        else:
            print("Created new ML model (untrained)")
    
    def extract_features(self, vehicle_count: int, congestion_level: str, 
                        ambulance_detected: bool, density: float,
                        vehicle_types: Dict, junction_capacity: int = 50) -> np.ndarray:
        """
        Extract features for ML model.
        
        Args:
            vehicle_count: Total vehicle count
            congestion_level: 'Low', 'Medium', or 'High'
            ambulance_detected: Boolean flag for ambulance
            density: Vehicle density
            vehicle_types: Dictionary with vehicle type counts
            junction_capacity: Maximum capacity of junction
            
        Returns:
            Feature vector as numpy array
        """
        # Encode congestion level
        congestion_encoding = {'Low': 0, 'Medium': 1, 'High': 2}
        congestion_id = congestion_encoding.get(congestion_level, 1)
        
        # Calculate utilization
        utilization = vehicle_count / junction_capacity if junction_capacity > 0 else 0
        
        # Vehicle type ratios
        total_vehicles = max(vehicle_count, 1)  # Avoid division by zero
        car_ratio = vehicle_types.get('car', 0) / total_vehicles
        bus_ratio = vehicle_types.get('bus', 0) / total_vehicles
        truck_ratio = vehicle_types.get('truck', 0) / total_vehicles
        motorcycle_ratio = vehicle_types.get('motorcycle', 0) / total_vehicles
        
        # Feature vector
        features = np.array([
            vehicle_count,              # Feature 1: Total vehicles
            congestion_id,              # Feature 2: Congestion level (0-2)
            int(ambulance_detected),    # Feature 3: Ambulance flag
            density,                    # Feature 4: Vehicle density
            utilization,                # Feature 5: Junction utilization
            car_ratio,                  # Feature 6: Car ratio
            bus_ratio,                  # Feature 7: Bus ratio
            truck_ratio,                # Feature 8: Truck ratio
            motorcycle_ratio,           # Feature 9: Motorcycle ratio
            vehicle_count / 10.0,       # Feature 10: Normalized count
        ])
        
        return features
    
    def predict_signal_duration(self, vehicle_count: int, congestion_level: str,
                                ambulance_detected: bool, density: float,
                                vehicle_types: Dict, junction_capacity: int = 50,
                                min_duration: int = 10, max_duration: int = 90) -> Dict:
        """
        Predict optimal signal duration.
        
        Args:
            vehicle_count: Total vehicle count
            congestion_level: 'Low', 'Medium', or 'High'
            ambulance_detected: Boolean flag for ambulance
            density: Vehicle density
            vehicle_types: Dictionary with vehicle type counts
            junction_capacity: Maximum capacity
            min_duration: Minimum signal duration (seconds)
            max_duration: Maximum signal duration (seconds)
            
        Returns:
            Dictionary with prediction results
        """
        # Special case: Ambulance detected - maximum duration
        if ambulance_detected:
            return {
                'duration': max_duration,
                'reason': 'ambulance_priority',
                'confidence': 1.0
            }
        
        # Special case: Free-flow mode (both roads have low traffic)
        if vehicle_count < 10 and congestion_level == 'Low':
            return {
                'duration': 30,  # Moderate duration for free flow
                'reason': 'free_flow_mode',
                'confidence': 0.9
            }
        
        # Extract features
        features = self.extract_features(
            vehicle_count, congestion_level, ambulance_detected,
            density, vehicle_types, junction_capacity
        )
        
        # Scale features if model is trained
        if self.is_trained:
            features_scaled = self.scaler.transform(features.reshape(1, -1))
        else:
            features_scaled = features.reshape(1, -1)
        
        # Predict duration
        if self.is_trained:
            predicted_duration = self.model.predict(features_scaled)[0]
        else:
            # Fallback rule-based prediction
            predicted_duration = self._rule_based_prediction(
                vehicle_count, congestion_level, utilization=features[4]
            )
        
        # Clamp to valid range
        predicted_duration = max(min_duration, min(max_duration, int(predicted_duration)))
        
        return {
            'duration': predicted_duration,
            'reason': 'ml_prediction' if self.is_trained else 'rule_based',
            'confidence': 0.85 if self.is_trained else 0.7
        }
    
    def _rule_based_prediction(self, vehicle_count: int, congestion_level: str,
                               utilization: float) -> float:
        """
        Rule-based fallback prediction when model is not trained.
        
        Args:
            vehicle_count: Vehicle count
            congestion_level: Congestion level
            utilization: Junction utilization
            
        Returns:
            Predicted duration
        """
        base_duration = 20
        
        # Adjust based on congestion
        if congestion_level == 'High':
            base_duration += 30
        elif congestion_level == 'Medium':
            base_duration += 15
        # Low congestion: base duration
        
        # Adjust based on vehicle count
        if vehicle_count > 40:
            base_duration += 20
        elif vehicle_count > 20:
            base_duration += 10
        
        # Adjust based on utilization
        if utilization > 0.8:
            base_duration += 15
        elif utilization > 0.5:
            base_duration += 10
        
        return min(base_duration, 90)
    
    def train(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
              save_path: str = "data/models/ml_signal_predictor.pkl"):
        """
        Train the ML model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target durations (n_samples,)
            test_size: Proportion of test set
            save_path: Path to save trained model
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        print("Training Random Forest model...")
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        
        train_mae = mean_absolute_error(y_train, train_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        print(f"Training MAE: {train_mae:.2f} seconds, R²: {train_r2:.4f}")
        print(f"Test MAE: {test_mae:.2f} seconds, R²: {test_r2:.4f}")
        
        # Save model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.model, save_path)
        print(f"Model saved to {save_path}")
    
    def generate_synthetic_data(self, n_samples: int = 1000) -> tuple:
        """
        Generate synthetic training data for demonstration.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Tuple of (features, targets)
        """
        np.random.seed(42)
        
        features_list = []
        targets = []
        
        for _ in range(n_samples):
            # Generate random features
            vehicle_count = np.random.randint(0, 60)
            congestion_id = np.random.randint(0, 3)
            congestion_level = ['Low', 'Medium', 'High'][congestion_id]
            ambulance = np.random.choice([True, False], p=[0.05, 0.95])
            density = np.random.uniform(0, 1)
            utilization = vehicle_count / 50.0
            
            vehicle_types = {
                'car': np.random.randint(0, vehicle_count + 1),
                'bus': np.random.randint(0, max(1, vehicle_count // 5)),
                'truck': np.random.randint(0, max(1, vehicle_count // 10)),
                'motorcycle': np.random.randint(0, max(1, vehicle_count // 3))
            }
            
            # Extract features
            features = self.extract_features(
                vehicle_count, congestion_level, ambulance,
                density, vehicle_types, 50
            )
            features_list.append(features)
            
            # Generate target duration (ground truth)
            if ambulance:
                target = 90  # Maximum for ambulance
            elif vehicle_count < 10 and congestion_id == 0:
                target = 30  # Free flow
            else:
                base = 20
                base += congestion_id * 15
                base += min(vehicle_count // 2, 30)
                base += int(utilization > 0.7) * 15
                target = min(base, 90)
            
            targets.append(target)
        
        return np.array(features_list), np.array(targets)
    
    def save_model(self, path: str):
        """Save model to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")


if __name__ == "__main__":
    # Test the predictor
    predictor = MLSignalPredictor()
    
    # Generate and train on synthetic data
    print("Generating synthetic training data...")
    X, y = predictor.generate_synthetic_data(n_samples=500)
    predictor.train(X, y)
    
    # Test prediction
    test_result = predictor.predict_signal_duration(
        vehicle_count=35,
        congestion_level='High',
        ambulance_detected=False,
        density=0.7,
        vehicle_types={'car': 20, 'bus': 5, 'truck': 3, 'motorcycle': 7}
    )
    print(f"\nTest Prediction: {test_result}")

