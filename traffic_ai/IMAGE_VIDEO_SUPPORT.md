# Image and Video Support Guide

## ✅ System Now Supports Both Images and Videos!

The system automatically detects and processes both **image files** and **video files** without any code changes needed.

## 📁 Supported Formats

### Images
- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.gif`
- `.tiff`
- `.webp`

### Videos
- `.mp4` (recommended)
- `.avi`
- `.mov`
- `.mkv`
- `.flv`

### Other Sources
- **Webcam**: `0`, `1`, `2`, etc.
- **RTSP Streams**: `rtsp://...`
- **HTTP Streams**: `http://...`

## 🎯 How to Use

### Step 1: Place Your Files

Put images and videos in:
```
traffic_ai/data/sample_videos/
```

### Step 2: Update `config.yaml`

Edit the `video_source` for each junction:

#### Using Images:
```yaml
junctions:
  Guindy:
    video_source: "data/sample_videos/guindy_traffic.jpg"  # Image file
    coordinates: [12.9716, 80.2206]
```

#### Using Videos:
```yaml
junctions:
  Velachery:
    video_source: "data/sample_videos/velachery_traffic.mp4"  # Video file
    coordinates: [12.9700, 80.2195]
```

#### Using Both:
```yaml
junctions:
  Guindy:
    video_source: "data/sample_videos/guindy.jpg"  # Image
    coordinates: [12.9716, 80.2206]
  
  Velachery:
    video_source: "data/sample_videos/velachery.mp4"  # Video
    coordinates: [12.9700, 80.2195]
  
  Teynampet:
    video_source: 0  # Webcam
    coordinates: [12.9680, 80.2210]
  
  Adyar:
    video_source: "rtsp://192.168.1.100:554/stream"  # RTSP stream
    coordinates: [12.9750, 80.2220]
```

## 🔍 How It Works

The system **automatically detects** the file type:

1. **Checks file extension** - If it's `.jpg`, `.png`, etc. → treats as image
2. **Reads image** using `cv2.imread()` for images
3. **Reads video** using `cv2.VideoCapture()` for videos
4. **Processes frame** with YOLO, CNN, ML, and GNN

## 📝 Examples

### Example 1: All Images
```yaml
junctions:
  Guindy:
    video_source: "data/sample_videos/guindy.jpg"
  Velachery:
    video_source: "data/sample_videos/velachery.png"
  Teynampet:
    video_source: "data/sample_videos/teynampet.jpg"
  Adyar:
    video_source: "data/sample_videos/adyar.png"
```

### Example 2: All Videos
```yaml
junctions:
  Guindy:
    video_source: "data/sample_videos/guindy.mp4"
  Velachery:
    video_source: "data/sample_videos/velachery.avi"
  Teynampet:
    video_source: "data/sample_videos/teynampet.mov"
  Adyar:
    video_source: "data/sample_videos/adyar.mp4"
```

### Example 3: Mixed (Images + Videos)
```yaml
junctions:
  Guindy:
    video_source: "data/sample_videos/guindy.jpg"  # Image
  Velachery:
    video_source: "data/sample_videos/velachery.mp4"  # Video
  Teynampet:
    video_source: "data/sample_videos/teynampet.png"  # Image
  Adyar:
    video_source: "data/sample_videos/adyar.avi"  # Video
```

## 🚀 Testing

### Test with Image:
```python
from main_controller import TrafficController

controller = TrafficController()
result = controller.process_junction('Guindy')  # Uses image from config
print(f"Vehicles: {result['yolo']['total_vehicles']}")
```

### Test with Video:
```python
controller = TrafficController()
result = controller.process_junction('Velachery')  # Uses video from config
print(f"Vehicles: {result['yolo']['total_vehicles']}")
```

## ⚙️ Path Options

### Relative Path (Recommended):
```yaml
video_source: "data/sample_videos/traffic.jpg"
```

### Absolute Path:
```yaml
video_source: "C:/Users/ASUS/traffic/traffic_ai/data/sample_videos/traffic.jpg"
```

## 🎯 Key Features

- ✅ **Automatic Detection** - No need to specify image vs video
- ✅ **Multiple Formats** - Supports all common image/video formats
- ✅ **Path Resolution** - Handles relative and absolute paths
- ✅ **Error Handling** - Falls back to simulation if file not found
- ✅ **Same Processing** - Images and videos processed identically

## 📋 Quick Checklist

- [ ] Place images/videos in `traffic_ai/data/sample_videos/`
- [ ] Update `config.yaml` with file paths
- [ ] Use relative paths: `"data/sample_videos/filename.jpg"`
- [ ] System automatically detects and processes!

## 🔧 Troubleshooting

**Issue**: File not found
- Check file exists in `data/sample_videos/`
- Verify path in `config.yaml` is correct
- Use absolute path if relative doesn't work

**Issue**: Image not loading
- Check file format is supported
- Verify file is not corrupted
- Check file permissions

**Issue**: Video not playing
- Check video codec is supported
- Verify file is not corrupted
- Try different video format (mp4 recommended)

---

**The system now seamlessly handles both images and videos!** 🎥📸


