"""
Main Controller for Hybrid AI Traffic Congestion Management System
Integrates YOLO, CNN, ML, and GNN components for Chennai city traffic management
"""

import cv2
import numpy as np
import time
import threading
from typing import Dict, List, Optional
import json
from datetime import datetime
import sys
import os
import yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from yolo_detector import YOLODetector
from cnn_classifier import TrafficCNNClassifier
from ml_signal_predictor import MLSignalPredictor
from gnn_optimizer import CityTrafficOptimizer


class TrafficController:
    """
    Main controller that integrates all AI components.
    Manages traffic signals for multiple junctions in Chennai.
    """
    
    def __init__(self, update_interval: int = 10, junction_capacity: int = 50, config_path: str = "config.yaml"):
        """
        Initialize traffic controller.
        
        Args:
            update_interval: Update interval in seconds
            junction_capacity: Maximum vehicles per junction
            config_path: Path to configuration file
        """
        # Initialize components
        print("Initializing AI components...")
        self.yolo_detector = YOLODetector()
        self.cnn_classifier = TrafficCNNClassifier()
        self.ml_predictor = MLSignalPredictor()
        self.gnn_optimizer = CityTrafficOptimizer()
        
        # Configuration
        self.update_interval = update_interval
        self.junction_capacity = junction_capacity
        self.config_path = config_path
        
        # Load video sources from config
        self._load_config()
        
        # Chennai junctions
        self.junctions = {
            'Guindy': {
                'signal_a': {'state': 'green', 'duration': 30, 'remaining': 30},
                'signal_b': {'state': 'red', 'duration': 30, 'remaining': 30},
                'video_source': self.video_sources.get('Guindy', 0)
            },
            'Velachery': {
                'signal_a': {'state': 'red', 'duration': 30, 'remaining': 30},
                'signal_b': {'state': 'green', 'duration': 30, 'remaining': 30},
                'video_source': self.video_sources.get('Velachery', 0)
            },
            'Adyar': {
                'signal_a': {'state': 'red', 'duration': 30, 'remaining': 30},
                'signal_b': {'state': 'green', 'duration': 30, 'remaining': 30},
                'video_source': self.video_sources.get('Adyar', 0)
            },
            'Thiruvanmiyur': {
                'signal_a': {'state': 'green', 'duration': 30, 'remaining': 30},
                'signal_b': {'state': 'red', 'duration': 30, 'remaining': 30},
                'video_source': self.video_sources.get('Thiruvanmiyur', 0)
            },
            'Tharamani': {
                'signal_a': {'state': 'red', 'duration': 30, 'remaining': 30},
                'signal_b': {'state': 'green', 'duration': 30, 'remaining': 30},
                'video_source': self.video_sources.get('Tharamani', 0)
            },
            'Saidapet': {
                'signal_a': {'state': 'green', 'duration': 30, 'remaining': 30},
                'signal_b': {'state': 'red', 'duration': 30, 'remaining': 30},
                'video_source': self.video_sources.get('Saidapet', 0)
            }
        }
        
        # Current traffic data
        self.traffic_data = {}
        
        # Control flags
        self.running = False
        self.update_thread = None
        
        print("Traffic Controller initialized successfully!")
    
    def _load_config(self):
        """Load video sources from config file."""
        self.video_sources = {}
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    config = yaml.safe_load(f)
                    junctions_config = config.get('junctions', {})
                    for junction_name, junction_data in junctions_config.items():
                        video_source = junction_data.get('video_source', 0)
                        # Convert string "0" to integer 0 for webcam
                        if isinstance(video_source, str) and video_source.isdigit():
                            video_source = int(video_source)
                        self.video_sources[junction_name] = video_source
                print(f"Loaded video sources from {self.config_path}")
            else:
                print(f"Config file not found: {self.config_path}, using defaults")
                self.video_sources = {'Guindy': 0, 'Velachery': 0, 'Adyar': 0, 'Thiruvanmiyur': 0, 'Tharamani': 0, 'Saidapet': 0}
        except Exception as e:
            print(f"Error loading config: {e}, using defaults")
            self.video_sources = {'Guindy': 0, 'Velachery': 0, 'Adyar': 0, 'Thiruvanmiyur': 0, 'Tharamani': 0, 'Saidapet': 0}
    
    def process_junction(self, junction_name: str, frame: Optional[np.ndarray] = None) -> Dict:
        """
        Process traffic data for a single junction.
        
        Args:
            junction_name: Name of junction
            frame: Video frame or image (if None, reads from video/image source)
            
        Returns:
            Dictionary with processing results
        """
        if frame is None:
            # Get frame from real video source
            frame = self._get_frame_from_source(junction_name)
            if frame is None:
                # Fallback to simulation if video source unavailable
                print(f"Warning: Could not read from {junction_name} video source, using simulation")
                frame = self._simulate_frame()
        
        # Step 1: YOLO Detection
        yolo_result = self.yolo_detector.detect_frame(frame)
        
        # Step 2: CNN Classification
        cnn_result = self.cnn_classifier.classify(frame)
        
        # Step 3: ML Signal Prediction
        ml_result = self.ml_predictor.predict_signal_duration(
            vehicle_count=yolo_result['total_vehicles'],
            congestion_level=cnn_result['congestion_level'],
            ambulance_detected=yolo_result['ambulance_detected'],
            density=yolo_result['density'],
            vehicle_types=yolo_result['vehicle_count_by_type'],
            junction_capacity=self.junction_capacity
        )
        
        # Step 4: Update GNN optimizer
        signal_state = 'green' if self.junctions[junction_name]['signal_a']['state'] == 'green' else 'red'
        self.gnn_optimizer.update_junction_data(
            junction_name=junction_name,
            vehicle_count=yolo_result['total_vehicles'],
            congestion_level=cnn_result['congestion_level'],
            ambulance_detected=yolo_result['ambulance_detected'],
            signal_state=signal_state,
            current_duration=ml_result['duration']
        )
        
        # Store results
        result = {
            'junction': junction_name,
            'timestamp': datetime.now().isoformat(),
            'yolo': yolo_result,
            'cnn': cnn_result,
            'ml': ml_result,
            'signal_recommendation': self._determine_signal_state(
                junction_name, yolo_result, cnn_result, ml_result
            )
        }
        
        self.traffic_data[junction_name] = result
        return result
    
    def _determine_signal_state(self, junction_name: str, yolo_result: Dict,
                                cnn_result: Dict, ml_result: Dict) -> Dict:
        """
        Determine optimal signal state based on all AI components.
        
        Args:
            junction_name: Junction name
            yolo_result: YOLO detection results
            cnn_result: CNN classification results
            ml_result: ML prediction results
            
        Returns:
            Signal state recommendation
        """
        junction = self.junctions[junction_name]
        signal_a = junction['signal_a']
        signal_b = junction['signal_b']
        
        # Priority 1: Ambulance detected
        if yolo_result['ambulance_detected']:
            # Keep current green signal until ambulance passes
            if signal_a['state'] == 'green':
                return {
                    'signal_a': 'green',
                    'signal_b': 'red',
                    'duration': 90,  # Maximum duration
                    'reason': 'ambulance_priority',
                    'override': True
                }
            else:
                # Switch to green for ambulance
                return {
                    'signal_a': 'green',
                    'signal_b': 'red',
                    'duration': 90,
                    'reason': 'ambulance_priority_switch',
                    'override': True
                }
        
        # Priority 2: Free-flow mode (both roads have low traffic)
        vehicle_count_a = yolo_result['total_vehicles']
        # For signal B, we'd need a separate video source/detection
        # For now, estimate based on signal A (in production, use separate camera for signal B)
        vehicle_count_b = max(0, vehicle_count_a - np.random.randint(-5, 10))
        
        if vehicle_count_a < 10 and vehicle_count_b < 10 and cnn_result['congestion_level'] == 'Low':
            return {
                'signal_a': 'green',
                'signal_b': 'green',
                'duration': 30,
                'reason': 'free_flow_mode',
                'override': False
            }
        
        # Priority 3: Normal ML-based prediction
        # Check if current signal has reached capacity
        if signal_a['state'] == 'green' and vehicle_count_a >= self.junction_capacity:
            # Switch to signal B
            return {
                'signal_a': 'red',
                'signal_b': 'green',
                'duration': ml_result['duration'],
                'reason': 'capacity_reached',
                'override': False
            }
        
        # Use ML prediction for current signal
        if signal_a['state'] == 'green':
            return {
                'signal_a': 'green',
                'signal_b': 'red',
                'duration': ml_result['duration'],
                'reason': ml_result['reason'],
                'override': False
            }
        else:
            return {
                'signal_a': 'red',
                'signal_b': 'green',
                'duration': ml_result['duration'],
                'reason': ml_result['reason'],
                'override': False
            }
    
    def update_signals(self):
        """Update signal states based on AI recommendations."""
        for junction_name in self.junctions:
            if junction_name in self.traffic_data:
                recommendation = self.traffic_data[junction_name]['signal_recommendation']
                
                # Update signal states
                self.junctions[junction_name]['signal_a']['state'] = recommendation['signal_a']
                self.junctions[junction_name]['signal_a']['duration'] = recommendation['duration']
                self.junctions[junction_name]['signal_a']['remaining'] = recommendation['duration']
                
                self.junctions[junction_name]['signal_b']['state'] = recommendation['signal_b']
                self.junctions[junction_name]['signal_b']['duration'] = recommendation['duration']
                self.junctions[junction_name]['signal_b']['remaining'] = recommendation['duration']
    
    def run_update_cycle(self):
        """Run one update cycle for all junctions."""
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Running update cycle...")
        
        # Process each junction
        for junction_name in self.junctions:
            try:
                result = self.process_junction(junction_name)
                print(f"  ✓ {junction_name}: {result['yolo']['total_vehicles']} vehicles, "
                      f"{result['cnn']['congestion_level']} congestion, "
                      f"Signal duration: {result['ml']['duration']}s")
            except Exception as e:
                print(f"  ✗ Error processing {junction_name}: {e}")
        
        # Update signals
        self.update_signals()
        
        # Get GNN city-wide optimization
        gnn_results = self.gnn_optimizer.optimize_city_traffic()
        
        # Apply GNN recommendations
        for rec in gnn_results['recommendations']:
            if rec['action'] == 'maintain_green' and rec['priority'] == 'high':
                junction = rec['junction']
                if junction in self.junctions:
                    self.junctions[junction]['signal_a']['state'] = 'green'
                    self.junctions[junction]['signal_b']['state'] = 'red'
                    self.junctions[junction]['signal_a']['duration'] = 90
                    print(f"  🚑 Ambulance priority: {junction} - maintaining green")
        
        return gnn_results
    
    def start(self):
        """Start the traffic control system."""
        self.running = True
        
        def update_loop():
            while self.running:
                self.run_update_cycle()
                time.sleep(self.update_interval)
        
        self.update_thread = threading.Thread(target=update_loop, daemon=True)
        self.update_thread.start()
        print(f"Traffic control system started (update interval: {self.update_interval}s)")
    
    def stop(self):
        """Stop the traffic control system."""
        self.running = False
        if self.update_thread:
            self.update_thread.join(timeout=2)
        print("Traffic control system stopped")
    
    def get_status(self) -> Dict:
        """Get current status of all junctions."""
        status = {
            'timestamp': datetime.now().isoformat(),
            'junctions': {}
        }
        
        for junction_name in self.junctions:
            junction = self.junctions[junction_name]
            traffic = self.traffic_data.get(junction_name, {})
            
            status['junctions'][junction_name] = {
                'signal_a': {
                    'state': junction['signal_a']['state'],
                    'duration': junction['signal_a']['duration'],
                    'remaining': junction['signal_a']['remaining']
                },
                'signal_b': {
                    'state': junction['signal_b']['state'],
                    'duration': junction['signal_b']['duration'],
                    'remaining': junction['signal_b']['remaining']
                },
                'traffic': {
                    'vehicle_count': traffic.get('yolo', {}).get('total_vehicles', 0),
                    'congestion_level': traffic.get('cnn', {}).get('congestion_level', 'Medium'),
                    'ambulance_detected': traffic.get('yolo', {}).get('ambulance_detected', False)
                } if junction_name in self.traffic_data else {}
            }
        
        # Get GNN optimization results
        gnn_results = self.gnn_optimizer.optimize_city_traffic()
        status['gnn_optimization'] = gnn_results
        
        return status
    
    def _get_frame_from_source(self, junction_name: str) -> Optional[np.ndarray]:
        """
        Get frame from video source or image file (camera, RTSP, HTTP, video file, or image file).
        
        Supports:
        - Images: .jpg, .jpeg, .png, .bmp, .gif, .tiff, .webp
        - Videos: .mp4, .avi, .mov, .mkv
        - Webcam: 0, 1, 2, etc.
        - RTSP streams: rtsp://...
        - HTTP streams: http://...
        
        Args:
            junction_name: Name of junction
            
        Returns:
            Video frame or image, or None if unavailable
        """
        if junction_name not in self.junctions:
            return None
        
        video_source = self.junctions[junction_name]['video_source']
        
        try:
            # Check if source is an image file
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp']
            is_image = False
            
            if isinstance(video_source, str):
                # Check if it's a file path (not a URL)
                if not (video_source.startswith('rtsp://') or 
                       video_source.startswith('http://') or 
                       video_source.startswith('https://')):
                    # Check file extension
                    file_ext = os.path.splitext(video_source.lower())[1]
                    if file_ext in image_extensions:
                        is_image = True
            
            # Handle image files
            if is_image:
                # Check if file exists
                if not os.path.exists(video_source):
                    # Try relative path from traffic_ai directory
                    base_path = os.path.dirname(os.path.abspath(__file__))
                    full_path = os.path.join(base_path, video_source)
                    if os.path.exists(full_path):
                        video_source = full_path
                    else:
                        print(f"Image file not found: {video_source}")
                        return None
                
                # Read image
                frame = cv2.imread(video_source)
                if frame is not None:
                    return frame
                else:
                    print(f"Could not read image: {video_source}")
                    return None
            
            # Handle video sources (webcam, video files, RTSP, HTTP)
            else:
                # Open video source
                cap = cv2.VideoCapture(video_source)
                
                if not cap.isOpened():
                    # If integer (webcam) failed, return None
                    if isinstance(video_source, int):
                        return None
                    
                    # If string path, try relative path
                    if isinstance(video_source, str) and not (
                        video_source.startswith('rtsp://') or 
                        video_source.startswith('http://') or 
                        video_source.startswith('https://')
                    ):
                        base_path = os.path.dirname(os.path.abspath(__file__))
                        full_path = os.path.join(base_path, video_source)
                        if os.path.exists(full_path):
                            cap = cv2.VideoCapture(full_path)
                            if not cap.isOpened():
                                return None
                        else:
                            return None
                
                # Set timeout for network streams
                if isinstance(video_source, str) and ('rtsp://' in video_source or 'http://' in video_source):
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)  # 5 second timeout
                
                # Read frame
                ret, frame = cap.read()
                cap.release()
                
                if ret and frame is not None:
                    return frame
                else:
                    return None
                    
        except Exception as e:
            print(f"Error reading from {junction_name} source ({video_source}): {e}")
            return None
    
    def _simulate_frame(self) -> np.ndarray:
        """Generate simulated frame for testing (fallback when video source unavailable)."""
        # Create a simple test image
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (50, 50, 50)  # Dark gray background
        
        # Add some "vehicles" (colored rectangles)
        num_vehicles = np.random.randint(5, 40)
        for _ in range(num_vehicles):
            x = np.random.randint(0, 600)
            y = np.random.randint(0, 440)
            w = np.random.randint(30, 80)
            h = np.random.randint(20, 40)
            color = (np.random.randint(100, 255), np.random.randint(100, 255), np.random.randint(100, 255))
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, -1)
        
        return frame


if __name__ == "__main__":
    # Test the controller
    controller = TrafficController(update_interval=10)
    
    # Process a junction
    print("\nTesting junction processing...")
    result = controller.process_junction('Guindy')
    print(f"\nResult: {json.dumps(result, indent=2, default=str)}")
    
    # Get status
    status = controller.get_status()
    print(f"\nStatus: {json.dumps(status, indent=2, default=str)}")

