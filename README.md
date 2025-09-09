# Vehicle License Plate Detection System

A comprehensive computer vision system for detecting vehicles and extracting license plate information from images and videos using YOLO and OCR technologies.

## 🚀 Features

- **Vehicle Detection**: Detect cars, motorcycles, buses, and trucks using YOLOv8
- **License Plate Recognition**: Extract license plate text using EasyOCR
- **Web Interface**: Streamlit-based web application for easy interaction
- **Video Processing**: Real-time processing of video files
- **Business Card OCR**: Extract text from business cards
- **Export Results**: Save detection results to CSV/Excel files

## 📋 Requirements

- Python 3.8+
- OpenCV
- YOLOv8 (Ultralytics)
- EasyOCR
- Streamlit
- Pandas
- NumPy

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/vehicle_plate_detection.git
cd vehicle_plate_detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download YOLO models (if not included):
```bash
# YOLOv8 will automatically download models on first use
```

## 🎯 Usage

### Web Application (Recommended)
```bash
streamlit run streamlit.py
```

### Video Processing
```python
from combine_detect import detect_vehicles_and_plates
detect_vehicles_and_plates('path/to/video.mp4')
```

### Business Card OCR
```python
from card_detect import main
main('path/to/business_card.jpg')
```

## 📁 Project Structure

```
vehicle_plate_detection/
├── streamlit.py          # Main web application
├── combine_detect.py     # Video processing pipeline
├── card_detect.py        # Business card OCR
├── final.py             # Alternative implementation
├── goodcode.py          # Reference implementation
├── vehicle.py           # Vehicle detection only
├── requirements.txt     # Dependencies
├── data.yaml           # YOLO configuration
└── models/             # Trained models
    ├── yolov8n.pt
    └── license_plate_detector.pt
```

## 🔧 Configuration

Update model paths in the Python files according to your setup:

```python
# Update these paths in your files
vehicle_model = YOLO('path/to/yolov8n.pt')
license_plate_model = YOLO('path/to/license_plate_detector.pt')
```

## 📊 Supported Formats

- **Images**: JPG, JPEG, PNG
- **Videos**: MP4, AVI, MOV
- **Output**: CSV, Excel

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Streamlit](https://streamlit.io/)
- [OpenCV](https://opencv.org/)