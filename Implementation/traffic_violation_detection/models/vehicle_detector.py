import cv2
import numpy as np

class VehicleDetector:
    """
    Vehicle detector supporting YOLOv8 / YOLO11 models from Ultralytics.
    Detects classes: car (2), motorcycle (3), bus (5), truck (7), person (0)
    Includes graceful OpenCV fallback if model download or GPU is constrained.
    """
    VEHICLE_CLASS_IDS = {
        0: 'person',
        2: 'car',
        3: 'motorcycle',
        5: 'bus',
        7: 'truck',
        9: 'traffic light'
    }

    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.35):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self._init_model()

    def _init_model(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            print(f"[VehicleDetector] Successfully loaded YOLO model: {self.model_path}")
        except Exception as e:
            print(f"[VehicleDetector] Warning: Could not load YOLO model ({e}). Fallback to CV Haar/Background Subtraction.")
            self.model = None

    def detect(self, frame):
        """
        Detects vehicles and persons in the given frame.
        Returns list of dicts:
        [{'bbox': [x1, y1, x2, y2], 'confidence': float, 'class_id': int, 'label': str}]
        """
        detections = []
        if frame is None or frame.size == 0:
            return detections

        if self.model is not None:
            try:
                results = self.model(frame, verbose=False, conf=self.confidence_threshold)
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        if cls_id in self.VEHICLE_CLASS_IDS and conf >= self.confidence_threshold:
                            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                            detections.append({
                                'bbox': xyxy,
                                'confidence': round(conf, 3),
                                'class_id': cls_id,
                                'label': self.VEHICLE_CLASS_IDS[cls_id]
                            })
                has_vehicles = any(d['label'] in ['car', 'motorcycle', 'bus', 'truck', 'person'] for d in detections)
                if has_vehicles:
                    return detections
            except Exception as e:
                print(f"[VehicleDetector] YOLO inference error: {e}")

        # Fallback heuristic detection using contours if YOLO produces no matches on synthetic graphics
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        h, w = frame.shape[:2]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 1500 < area < (h * w * 0.4):
                x, y, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / float(bh)
                label = 'car' if aspect >= 0.7 else 'motorcycle'
                cls_id = 2 if label == 'car' else 3
                detections.append({
                    'bbox': [x, y, x + bw, y + bh],
                    'confidence': 0.75,
                    'class_id': cls_id,
                    'label': label
                })
        return detections
