# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
cd traffic_ai
pip install -r requirements.txt
```

### Step 2: Run the Dashboard

**Windows:**
```bash
run_dashboard.bat
```

**Linux/Mac:**
```bash
chmod +x run_dashboard.sh
./run_dashboard.sh
```

**Or directly:**
```bash
streamlit run dashboard_app.py
```

### Step 3: View Dashboard

The dashboard will automatically open in your browser at:
```
http://localhost:8501
```

## 📋 What You'll See

1. **Junction Status** - Real-time status for 4 Chennai junctions
2. **Congestion Heatmap** - Visual traffic congestion across city
3. **Signal Timeline** - Historical signal state changes
4. **GNN Recommendations** - City-wide optimization suggestions

## ⚙️ Configuration

Edit `config.yaml` to customize:
- Update intervals
- Junction capacities
- Video sources
- Model parameters

## 🎯 Key Features

- **Ambulance Detection**: Automatically prioritizes emergency vehicles
- **Free-Flow Mode**: Activates when traffic is low
- **ML Prediction**: Optimizes signal durations using AI
- **City-Wide Coordination**: GNN optimizes across all junctions

## 🐛 Troubleshooting

**Issue**: Module not found
```bash
pip install -r requirements.txt
```

**Issue**: Dashboard won't start
```bash
streamlit run dashboard_app.py --server.port 8502
```

**Issue**: CUDA errors
- Edit `config.yaml`: Set `device: "cpu"` in yolo section

## 📖 Full Documentation

See `README.md` for complete documentation.

---

**Ready to manage Chennai traffic! 🚦**

