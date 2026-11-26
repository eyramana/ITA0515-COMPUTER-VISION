import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Configure environment directories to operate safely within workspace
os.environ.setdefault('YOLO_CONFIG_DIR', os.path.join(BASE_DIR, '.ultralytics'))
os.environ.setdefault('EASYOCR_MODULE_PATH', os.path.join(BASE_DIR, '.easyocr'))

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'traffic-violation-secret-key-2026')
    DATABASE = os.path.join(BASE_DIR, 'database', 'traffic_violations.db')
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    PROCESSED_FOLDER = os.path.join(BASE_DIR, 'processed_videos')
    EVIDENCE_FOLDER = os.path.join(BASE_DIR, 'static', 'evidence')
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
    
    # Model Configurations
    YOLO_MODEL = os.path.join(BASE_DIR, 'yolov8n.pt') if os.path.exists(os.path.join(BASE_DIR, 'yolov8n.pt')) else 'yolov8n.pt'
    HELMET_MODEL = os.path.join(BASE_DIR, 'models', 'helmet_yolov8n.pt')
    DEVICE = 'cuda' if False else 'cpu'  # Auto-detected in detectors
    
    # Detection Thresholds (Configurable)
    VEHICLE_CONFIDENCE = 0.35
    HELMET_CONFIDENCE = 0.35
    PLATE_CONFIDENCE = 0.30
    OCR_MIN_CONFIDENCE = 0.50
    MIN_RIDER_HEIGHT = 45  # Pixels; riders smaller than this are marked Uncertain
    
    # Temporal Consistency & Filtering Parameters
    MIN_FRAMES_WRONG_WAY = 8
    MIN_FRAMES_TRIPLE_RIDING = 6
    MIN_FRAMES_HELMET_VIOLATION = 4
    MIN_DISPLACEMENT_WRONG_WAY = 40.0 # Minimum pixels displaced to confirm wrong-way
    MIN_SPEED_PX = 2.0                # Minimum px/frame speed to differentiate from stationary jitter
    
    # Default Rule Parameters
    DEFAULT_SPEED_LIMIT = 60  # km/h
    WRONG_WAY_ALLOWED_DIRECTION = 'down'  # 'down', 'up', 'both', 'left', 'right'
    STOP_LINE_Y_RATIO = 0.65  # Relative y-position for red light virtual line

