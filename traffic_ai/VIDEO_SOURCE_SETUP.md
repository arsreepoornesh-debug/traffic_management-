# Video Source Setup Guide

## Overview

The system now automatically reads from real video sources configured in `config.yaml`. It supports:
- **Webcam** (0, 1, 2, etc.)
- **Video Files** (mp4, avi, mov, etc.)
- **RTSP Streams** (rtsp://...)
- **HTTP Streams** (http://...)

## Configuration

### Edit `config.yaml`

Update the `video_source` for each junction:

```yaml
junctions:
  Guindy:
    video_source: "rtsp://192.168.1.100:554/stream"  # RTSP camera
    coordinates: [12.9716, 80.2206]
  
  Velachery:
    video_source: "http://camera.example.com:8080/video"  # HTTP stream
    coordinates: [12.9700, 80.2195]
  
  Teynampet:
    video_source: "data/videos/teynampet.mp4"  # Video file
    coordinates: [12.9680, 80.2210]
  
  Adyar:
    video_source: 0  # Webcam (0 = default camera)
    coordinates: [12.9750, 80.2220]
```

## Video Source Types

### 1. Webcam
```yaml
video_source: 0  # 0 = first camera, 1 = second camera, etc.
```

### 2. Video File
```yaml
video_source: "data/videos/traffic.mp4"
video_source: "C:/Videos/traffic.avi"
```

### 3. RTSP Stream (IP Camera)
```yaml
video_source: "rtsp://username:password@192.168.1.100:554/stream"
video_source: "rtsp://192.168.1.100:554/h264"
```

### 4. HTTP Stream
```yaml
video_source: "http://192.168.1.100:8080/video"
video_source: "http://camera.example.com/mjpeg_stream"
```

## How It Works

1. **System loads video sources from `config.yaml`** on startup
2. **For each update cycle**, it reads a frame from the configured source
3. **If video source is unavailable**, it falls back to simulation (with warning)
4. **Frame is processed** by YOLO, CNN, ML, and GNN components

## Testing Video Sources

### Test Individual Junction
```python
from main_controller import TrafficController

controller = TrafficController()
result = controller.process_junction('Guindy')
print(f"Vehicles detected: {result['yolo']['total_vehicles']}")
```

### Test Video Source Directly
```python
import cv2

# Test RTSP
cap = cv2.VideoCapture("rtsp://your_camera_url")
ret, frame = cap.read()
if ret:
    print("✓ Video source working!")
    cv2.imshow("Test", frame)
    cv2.waitKey(0)
else:
    print("✗ Video source not available")
cap.release()
```

## Troubleshooting

### Issue: "Could not read from video source"
**Solutions:**
1. Check camera/stream is accessible
2. Verify URL/path is correct
3. Test with OpenCV directly
4. Check network connection (for RTSP/HTTP)
5. System will use simulation as fallback

### Issue: RTSP stream timeout
**Solution:** The system has a 5-second timeout. For slower connections:
- Check network speed
- Reduce video resolution on camera
- Use HTTP instead of RTSP if possible

### Issue: Video file not found
**Solution:**
- Use absolute path: `"C:/full/path/to/video.mp4"`
- Or relative path from `traffic_ai/` directory
- Check file exists and format is supported

## Production Setup

For production deployment:

1. **Use RTSP streams** from IP cameras at each junction
2. **Set up dedicated cameras** for Signal A and Signal B (separate detection)
3. **Configure network access** for camera streams
4. **Test all video sources** before deployment
5. **Monitor logs** for any video source failures

## Example Production Config

```yaml
junctions:
  Guindy:
    video_source: "rtsp://admin:password@192.168.1.101:554/stream1"  # Signal A
    video_source_b: "rtsp://admin:password@192.168.1.102:554/stream1"  # Signal B
    coordinates: [12.9716, 80.2206]
  
  Velachery:
    video_source: "rtsp://admin:password@192.168.1.103:554/stream1"
    coordinates: [12.9700, 80.2195]
  
  # ... etc
```

## Notes

- **Simulation mode** is automatically used if video source fails
- **System logs warnings** when falling back to simulation
- **No code changes needed** - just update `config.yaml`
- **Supports all OpenCV-compatible video sources**

---

**The system is now production-ready for real video feeds!** 🎥


