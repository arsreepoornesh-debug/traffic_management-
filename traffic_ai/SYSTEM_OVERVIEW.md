# System Overview - Chennai Traffic Management

## 🎯 Complete System Architecture

This document provides a comprehensive overview of the Hybrid AI Traffic Congestion Management System.

---

## 📦 Components

### 1. YOLO Detector (`yolo_detector.py`)

**Purpose**: Detect vehicles and ambulances in real-time

**Key Features**:
- Detects cars, trucks, buses, motorcycles
- Special ambulance detection using color analysis
- Vehicle counting and density calculation
- Real-time bounding box visualization

**Input**: Video frame (numpy array)
**Output**: 
```python
{
    'total_vehicles': 25,
    'ambulance_detected': True/False,
    'vehicle_count_by_type': {...},
    'density': 0.023,
    'detections': [...]
}
```

**Usage**:
```python
from yolo_detector import YOLODetector
detector = YOLODetector()
result = detector.detect_frame(frame)
```

---

### 2. CNN Classifier (`cnn_classifier.py`)

**Purpose**: Classify traffic congestion levels

**Key Features**:
- 3-class classification: Low, Medium, High
- Custom CNN architecture (4 conv layers)
- Confidence scores and probabilities
- Image preprocessing pipeline

**Input**: Image frame (224x224x3)
**Output**:
```python
{
    'congestion_level': 'High',
    'level_id': 2,
    'confidence': 0.87,
    'probabilities': {'Low': 0.05, 'Medium': 0.08, 'High': 0.87}
}
```

**Usage**:
```python
from cnn_classifier import TrafficCNNClassifier
classifier = TrafficCNNClassifier()
result = classifier.classify(image)
```

---

### 3. ML Signal Predictor (`ml_signal_predictor.py`)

**Purpose**: Predict optimal signal durations using Random Forest

**Key Features**:
- 10 feature extraction from traffic data
- Random Forest regression model
- Ambulance priority handling
- Free-flow mode detection
- Rule-based fallback

**Input**: Vehicle count, congestion level, ambulance flag, etc.
**Output**:
```python
{
    'duration': 45,  # seconds
    'reason': 'ml_prediction',
    'confidence': 0.85
}
```

**Usage**:
```python
from ml_signal_predictor import MLSignalPredictor
predictor = MLSignalPredictor()
result = predictor.predict_signal_duration(
    vehicle_count=35,
    congestion_level='High',
    ambulance_detected=False,
    density=0.7,
    vehicle_types={...}
)
```

---

### 4. GNN Optimizer (`gnn_optimizer.py`)

**Purpose**: City-wide traffic coordination using Graph Neural Networks

**Key Features**:
- Models junctions as graph nodes
- Roads as graph edges
- GCN (Graph Convolutional Network) architecture
- City-wide flow prediction
- Coordination recommendations

**Input**: Junction traffic data
**Output**:
```python
{
    'junction_predictions': {...},
    'recommendations': [...],
    'network_status': {...}
}
```

**Usage**:
```python
from gnn_optimizer import CityTrafficOptimizer
optimizer = CityTrafficOptimizer()
optimizer.update_junction_data('Guindy', 35, 'High', False, 'green', 45)
results = optimizer.optimize_city_traffic()
```

---

### 5. Main Controller (`main_controller.py`)

**Purpose**: Integrate all components and manage traffic signals

**Key Features**:
- Coordinates all AI components
- Manages 4 Chennai junctions
- Signal state management
- Update cycle (every 10 seconds)
- Ambulance priority logic
- Free-flow mode activation

**Workflow**:
1. Process each junction (YOLO → CNN → ML)
2. Update GNN optimizer
3. Get city-wide recommendations
4. Update signal states
5. Apply special rules (ambulance, free-flow)

**Usage**:
```python
from main_controller import TrafficController
controller = TrafficController(update_interval=10)
controller.start()  # Runs in background
status = controller.get_status()
```

---

### 6. Dashboard (`dashboard_app.py`)

**Purpose**: Real-time visualization and monitoring

**Key Features**:
- Streamlit web interface
- Real-time status updates
- Congestion heatmap
- Signal timeline
- GNN recommendations
- Auto-refresh

**Usage**:
```bash
streamlit run dashboard_app.py
```

---

## 🔄 Complete System Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    Video Feed (Junction A & B)              │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  YOLO DETECTOR                                               │
│  • Detect vehicles (cars, trucks, buses, motorcycles)        │
│  • Detect ambulances (color-based + class detection)        │
│  • Count vehicles                                            │
│  • Calculate density                                        │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  CNN CLASSIFIER                                              │
│  • Classify congestion: Low / Medium / High                  │
│  • Extract spatial features                                  │
│  • Provide confidence scores                                 │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  ML SIGNAL PREDICTOR                                         │
│  • Extract 10 features from YOLO + CNN results              │
│  • Predict optimal signal duration (Random Forest)           │
│  • Handle ambulance priority                                 │
│  • Detect free-flow conditions                               │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  GNN OPTIMIZER                                               │
│  • Update junction data in graph                             │
│  • Predict network-wide flows                                │
│  • Generate coordination recommendations                     │
│  • Analyze network status                                    │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  MAIN CONTROLLER                                             │
│  • Determine signal states                                   │
│  • Apply ambulance priority                                  │
│  • Activate free-flow mode                                   │
│  • Update all junction signals                               │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  DASHBOARD                                                   │
│  • Display real-time status                                  │
│  • Show congestion heatmap                                    │
│  • Visualize signal timeline                                 │
│  • Display GNN recommendations                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎯 Special Features

### 1. Ambulance Priority

**Logic**:
- If ambulance detected → Keep current green signal
- Extend duration to maximum (90 seconds)
- Override all other rules
- Continue until ambulance exits

**Implementation**:
```python
if yolo_result['ambulance_detected']:
    return {
        'signal_a': 'green',
        'signal_b': 'red',
        'duration': 90,
        'reason': 'ambulance_priority',
        'override': True
    }
```

### 2. Free-Flow Mode

**Logic**:
- If both roads have <10 vehicles AND Low congestion
- Both signals turn green
- Moderate duration (30 seconds)

**Implementation**:
```python
if vehicle_count_a < 10 and vehicle_count_b < 10 and congestion == 'Low':
    return {
        'signal_a': 'green',
        'signal_b': 'green',
        'duration': 30,
        'reason': 'free_flow_mode'
    }
```

### 3. Capacity-Based Switching

**Logic**:
- If signal reaches capacity (50 vehicles)
- Automatically switch to other signal
- Prevent overflow

**Implementation**:
```python
if signal_a['state'] == 'green' and vehicle_count >= junction_capacity:
    return {
        'signal_a': 'red',
        'signal_b': 'green',
        'duration': ml_result['duration'],
        'reason': 'capacity_reached'
    }
```

---

## 📊 Data Flow

### Junction Data Structure

```python
{
    'Guindy': {
        'signal_a': {
            'state': 'green',
            'duration': 45,
            'remaining': 30
        },
        'signal_b': {
            'state': 'red',
            'duration': 45,
            'remaining': 15
        },
        'traffic': {
            'vehicle_count': 35,
            'congestion_level': 'High',
            'ambulance_detected': False
        }
    },
    ...
}
```

### GNN Graph Structure

```
Nodes (Junctions):
- Guindy (0)
- Velachery (1)
- Teynampet (2)
- Adyar (3)

Edges (Roads):
- Guindy ↔ Velachery (5.2 km)
- Guindy ↔ Teynampet (8.5 km)
- Velachery ↔ Adyar (6.8 km)
- Teynampet ↔ Adyar (4.3 km)
```

---

## ⚙️ Configuration

All settings in `config.yaml`:

- **YOLO**: Model, confidence, device
- **CNN**: Input size, model path
- **ML**: Model parameters
- **GNN**: Architecture, training settings
- **Traffic Control**: Update interval, capacities
- **Junctions**: Video sources, coordinates

---

## 🚀 Running the System

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run dashboard
streamlit run dashboard_app.py
```

### Programmatic Usage

```python
from main_controller import TrafficController

# Initialize
controller = TrafficController(update_interval=10)

# Start system
controller.start()

# Get status
status = controller.get_status()

# Stop system
controller.stop()
```

---

## 📈 Performance

- **YOLO**: ~30 FPS on GPU, ~5 FPS on CPU
- **CNN**: ~10-20 FPS
- **ML**: Instant (<1ms)
- **GNN**: ~100ms per update
- **Total Update Cycle**: ~1-2 seconds

---

## 🔧 Customization

### Add New Junction

1. Update `config.yaml`:
```yaml
junctions:
  NewJunction:
    video_source: 0
    coordinates: [lat, lon]
```

2. Update `main_controller.py`:
```python
self.junctions['NewJunction'] = {...}
```

3. Update `gnn_optimizer.py`:
```python
self.junctions['NewJunction'] = len(self.junctions)
```

### Modify Signal Logic

Edit `main_controller.py` → `_determine_signal_state()` method.

### Change Update Interval

Edit `config.yaml`:
```yaml
traffic_control:
  update_interval: 15  # seconds
```

---

## 📝 Notes

- System works with simulated data if video unavailable
- First run downloads YOLO weights (~50MB)
- Models are untrained by default (use rule-based fallback)
- Train models with your data for better accuracy

---

**System is ready for Chennai traffic management! 🚦**

