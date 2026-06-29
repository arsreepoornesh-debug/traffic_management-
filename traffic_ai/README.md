# Hybrid AI Traffic Congestion Management System for Chennai

A comprehensive AI-powered traffic management system combining YOLO, CNN, Machine Learning, and Graph Neural Networks (GNN) for real-time traffic analysis and signal optimization across Chennai city.

## 🎯 Project Overview

This system manages traffic signals at multiple junctions in Chennai (Guindy, Velachery, Teynampet, Adyar) using:

1. **YOLO** - Detects vehicles and ambulances in real-time
2. **CNN** - Classifies traffic congestion (Low/Medium/High)
3. **ML (Random Forest)** - Predicts optimal signal durations
4. **GNN** - Coordinates multiple junctions city-wide

## 🚀 Features

- ✅ Real-time vehicle and ambulance detection
- ✅ Traffic congestion classification
- ✅ ML-based signal duration prediction
- ✅ City-wide junction coordination via GNN
- ✅ Emergency vehicle priority (uninterrupted green)
- ✅ Free-flow mode for low traffic
- ✅ Real-time Streamlit dashboard
- ✅ Automatic updates every 10 seconds

## 📁 Project Structure

```
traffic_ai/
├── yolo_detector.py          # Vehicle and ambulance detection
├── cnn_classifier.py          # Traffic congestion classification
├── ml_signal_predictor.py    # Signal duration prediction
├── gnn_optimizer.py           # City-wide traffic optimization
├── main_controller.py         # Main integration controller
├── dashboard_app.py           # Streamlit dashboard
├── config.yaml               # Configuration file
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── data/
    ├── sample_videos/        # Sample video files
    ├── models/               # Trained models
    └── traffic_graph.json    # City graph structure
```

## 🔧 Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended, but CPU works)
- 8GB+ RAM
- 5GB+ free disk space

### Step 1: Clone/Navigate to Project

```bash
cd traffic_ai
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: First installation may take 15-20 minutes as it downloads:
- PyTorch (~2GB)
- TensorFlow (~1GB)
- YOLOv8 weights (~50MB)
- Other dependencies

### Step 4: Verify Installation

```bash
python -c "from yolo_detector import YOLODetector; print('Installation successful!')"
```

## 🎮 How to Run

### Option 1: Run Dashboard (Recommended)

```bash
streamlit run dashboard_app.py
```

This will:
- Start the traffic control system
- Open a web browser with the dashboard
- Display real-time traffic status
- Show signal states, vehicle counts, and congestion levels

### Option 2: Run Controller Only

```bash
python main_controller.py
```

This runs the controller in console mode (useful for testing).

### Option 3: Test Individual Components

```python
# Test YOLO
from yolo_detector import YOLODetector
detector = YOLODetector()
result = detector.detect_frame(frame)

# Test CNN
from cnn_classifier import TrafficCNNClassifier
classifier = TrafficCNNClassifier()
result = classifier.classify(image)

# Test ML
from ml_signal_predictor import MLSignalPredictor
predictor = MLSignalPredictor()
result = predictor.predict_signal_duration(35, 'High', False, 0.7, {...})

# Test GNN
from gnn_optimizer import CityTrafficOptimizer
optimizer = CityTrafficOptimizer()
results = optimizer.optimize_city_traffic()
```

## 📊 System Workflow

```
1. Video Feed (Junction A & B)
    ↓
2. YOLO Detection
    ├─→ Vehicle Count
    └─→ Ambulance Detection
    ↓
3. CNN Classification
    └─→ Congestion Level (Low/Medium/High)
    ↓
4. ML Prediction
    └─→ Optimal Signal Duration
    ↓
5. GNN Optimization
    └─→ City-Wide Coordination
    ↓
6. Signal Control
    ├─→ Update Signal States
    ├─→ Apply Ambulance Priority
    └─→ Activate Free-Flow Mode
    ↓
7. Dashboard Visualization
    └─→ Real-time Status Display
```

## ⚙️ Configuration

Edit `config.yaml` to customize:

- **YOLO settings**: Model size, confidence threshold
- **CNN settings**: Input size, model parameters
- **ML settings**: Random Forest parameters
- **GNN settings**: Network architecture
- **Traffic control**: Update interval, junction capacity
- **Junctions**: Video sources, coordinates

## 🎯 Key Features Explained

### 1. Ambulance Priority

When an ambulance is detected:
- Current green signal stays green
- Duration extended to maximum (90 seconds)
- All other rules overridden
- Continues until ambulance exits detection zone

### 2. Free-Flow Mode

When both roads have <10 vehicles and Low congestion:
- Both signals turn green
- Moderate duration (30 seconds)
- Allows smooth traffic flow

### 3. Capacity-Based Switching

When a signal reaches capacity (50 vehicles):
- Automatically switches to other signal
- Prevents overflow

### 4. GNN City-Wide Coordination

- Models all junctions as graph nodes
- Predicts optimal flows across network
- Provides recommendations for coordination
- Balances traffic across city

## 📈 Dashboard Features

The Streamlit dashboard displays:

1. **Junction Status Cards**
   - Vehicle counts
   - Congestion levels
   - Signal states (Green/Red)
   - Remaining time

2. **Congestion Heatmap**
   - Visual representation of traffic across junctions
   - Color-coded by congestion level

3. **Signal Timeline**
   - Historical signal state changes
   - Time-series visualization

4. **GNN Recommendations**
   - City-wide optimization suggestions
   - Network statistics
   - Active recommendations

## 🔬 Training Models

### Train CNN Classifier

```python
from cnn_classifier import TrafficCNNClassifier
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Prepare data generators
train_datagen = ImageDataGenerator(...)
val_datagen = ImageDataGenerator(...)

classifier = TrafficCNNClassifier()
classifier.train(train_datagen, val_datagen, epochs=50)
```

### Train ML Predictor

```python
from ml_signal_predictor import MLSignalPredictor

predictor = MLSignalPredictor()

# Generate synthetic data (or use real data)
X, y = predictor.generate_synthetic_data(n_samples=1000)

# Train
predictor.train(X, y)
```

### Train GNN Optimizer

```python
from gnn_optimizer import CityTrafficOptimizer

optimizer = CityTrafficOptimizer()

# Prepare graph data and targets
graphs = [...]
targets = [...]

optimizer.train(graphs, targets, epochs=100)
```

## 🐛 Troubleshooting

### Issue: CUDA Out of Memory

**Solution**:
- Use CPU: Set `device: "cpu"` in config.yaml
- Use smaller YOLO model: `yolov8n.pt`
- Reduce batch sizes

### Issue: Module Not Found

**Solution**:
```bash
pip install -r requirements.txt
```

### Issue: Video Source Not Working

**Solution**:
- Check video file path in config.yaml
- For webcam, use `video_source: 0`
- Ensure video format is supported (mp4, avi)

### Issue: Dashboard Not Loading

**Solution**:
- Check if port 8501 is available
- Try: `streamlit run dashboard_app.py --server.port 8502`
- Ensure all dependencies are installed

## 📝 Notes

- **First Run**: YOLO weights will be downloaded automatically (~50MB)
- **Simulation Mode**: System works with simulated data if video sources unavailable
- **Update Interval**: Default is 10 seconds (configurable)
- **Junction Capacity**: Default is 50 vehicles (configurable)

## 🎓 Chennai Junctions

The system manages these junctions:

1. **Guindy** - Coordinates: [12.9716, 80.2206]
2. **Velachery** - Coordinates: [12.9700, 80.2195]
3. **Teynampet** - Coordinates: [12.9680, 80.2210]
4. **Adyar** - Coordinates: [12.9750, 80.2220]

## 📄 License

MIT License

## 🤝 Contributing

Feel free to extend the system with additional features!

## 📧 Support

For issues or questions, refer to the code comments or create an issue.

---

**Built with ❤️ for Chennai Traffic Management**

