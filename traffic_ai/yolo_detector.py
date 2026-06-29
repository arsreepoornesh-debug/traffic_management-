"""
YOLO Vehicle and Ambulance Detector
Detects vehicles and emergency vehicles (ambulances) using YOLOv8
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import Dict, List, Tuple, Optional
import time


class YOLODetector:
    """
    YOLO-based detector for vehicles and ambulances.
    Detects all vehicles and specifically identifies ambulances.
    """
    
    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.25):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to YOLO model weights
            confidence: Detection confidence threshold
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        
        # Vehicle classes in COCO dataset
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        self.class_names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        
        # Ambulance detection keywords (for custom model or post-processing)
        self.ambulance_keywords = ["ambulance", "emergency"]
        
    def detect_frame(self, frame: np.ndarray) -> Dict:
        """
        Detect vehicles and ambulances in a single frame.
        
        Args:
            frame: Input image frame (BGR format)
            
        Returns:
            Dictionary containing:
                - total_vehicles: Total vehicle count
                - ambulance_detected: Boolean flag
                - vehicle_count_by_type: Count by vehicle type
                - detections: List of all detections
                - density: Vehicle density estimate
        """
        results = self.model(frame, conf=self.confidence, classes=self.vehicle_classes)
        
        detections = []
        vehicle_count = 0
        ambulance_detected = False
        vehicle_count_by_type = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = self.class_names.get(class_id, "vehicle")
                
                # Check for ambulance (bus or truck with specific characteristics)
                # In production, use a custom trained model for ambulance detection
                is_ambulance = self._check_ambulance(frame, [int(x1), int(y1), int(x2), int(y2)], class_id)
                if is_ambulance:
                    ambulance_detected = True
                    class_name = "ambulance"
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': class_name,
                    'is_ambulance': is_ambulance
                })
                
                vehicle_count += 1
                if class_name in vehicle_count_by_type:
                    vehicle_count_by_type[class_name] += 1
        
        # Calculate density (vehicles per 1000 pixels)
        frame_area = frame.shape[0] * frame.shape[1]
        density = (vehicle_count / frame_area) * 1000 if frame_area > 0 else 0
        
        return {
            'total_vehicles': vehicle_count,
            'ambulance_detected': ambulance_detected,
            'vehicle_count_by_type': vehicle_count_by_type,
            'detections': detections,
            'density': density,
            'frame_shape': frame.shape,
            'timestamp': time.time()
        }
    
    def _check_ambulance(self, frame: np.ndarray, bbox: List[int], class_id: int) -> bool:
        """
        Check if detected vehicle is an ambulance.
        This is a simplified check - in production, use a custom trained model.
        
        Args:
            frame: Image frame
            bbox: Bounding box [x1, y1, x2, y2]
            class_id: Vehicle class ID
            
        Returns:
            True if ambulance detected, False otherwise
        """
        # Simplified ambulance detection:
        # 1. Check if it's a bus or truck (ambulances are often classified as these)
        # 2. Check for white/red color patterns (ambulance colors)
        # 3. Check size (ambulances are typically larger)
        
        if class_id not in [5, 7]:  # Not bus or truck
            return False
        
        x1, y1, x2, y2 = bbox
        vehicle_roi = frame[y1:y2, x1:x2]
        
        if vehicle_roi.size == 0:
            return False
        
        # Check for white and red colors (ambulance characteristics)
        hsv = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2HSV)
        
        # White color range
        white_lower = np.array([0, 0, 200])
        white_upper = np.array([180, 30, 255])
        white_mask = cv2.inRange(hsv, white_lower, white_upper)
        white_ratio = np.sum(white_mask > 0) / (vehicle_roi.shape[0] * vehicle_roi.shape[1])
        
        # Red color range
        red_lower1 = np.array([0, 100, 100])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 100, 100])
        red_upper2 = np.array([180, 255, 255])
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = red_mask1 + red_mask2
        red_ratio = np.sum(red_mask > 0) / (vehicle_roi.shape[0] * vehicle_roi.shape[1])
        
        # If significant white or red, likely ambulance
        # In production, replace with trained classifier
        is_ambulance = (white_ratio > 0.3) or (red_ratio > 0.2)
        
        return is_ambulance
    
    def detect_video_stream(self, video_source: int = 0) -> Dict:
        """
        Process video stream (webcam or video file).
        
        Args:
            video_source: Video source (0 for webcam, or path to video file)
            
        Returns:
            Detection results for current frame
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_source}")
        
        ret, frame = cap.read()
        if not ret:
            return None
        
        result = self.detect_frame(frame)
        cap.release()
        
        return result
    
    def draw_detections(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.
        
        Args:
            frame: Input frame
            result: Detection results
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        for det in result['detections']:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            class_name = det['class_name']
            is_ambulance = det.get('is_ambulance', False)
            
            # Color: Red for ambulance, Green for other vehicles
            color = (0, 0, 255) if is_ambulance else (0, 255, 0)
            thickness = 3 if is_ambulance else 2
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f"{class_name.upper()} {conf:.2f}"
            if is_ambulance:
                label = "🚑 AMBULANCE " + label
            
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Add statistics
        stats_text = f"Vehicles: {result['total_vehicles']} | Ambulance: {'YES' if result['ambulance_detected'] else 'NO'}"
        cv2.putText(annotated_frame, stats_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame


if __name__ == "__main__":
    # Test the detector
    detector = YOLODetector()
    print("YOLO Detector initialized successfully!")
    print("Usage: detector.detect_frame(frame)")

