import cv2
import time
from database.db import record_vehicle, record_violation

class LiveStreamManager:
    """
    Manages live camera streams (Webcam 0, 1, or RTSP/IP CCTV URL).
    Generates annotated MJPEG multipart stream frames for web interface.
    """
    def __init__(self, video_processor):
        self.vp = video_processor
        self.cap = None
        self.is_running = False
        self.source = 0
        self.latest_frame = None
        self.violations_count = 0
        self.active_vehicles_count = 0

    def start(self, source=0):
        if self.is_running:
            self.stop()
        
        # Parse source as int if webcam index
        if str(source).isdigit():
            self.source = int(source)
        else:
            self.source = source

        self.cap = cv2.VideoCapture(self.source)
        self.is_running = self.cap.isOpened()
        self.violations_count = 0
        return self.is_running

    def stop(self):
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def generate_frames(self, options=None):
        options = options or {}
        signal_state = options.get('signal_state', 'RED')
        stop_line_ratio = float(options.get('stop_line_ratio', 0.65))
        permitted_dir = options.get('permitted_dir', 'down')
        enable_ocr = options.get('enable_ocr', False) # Optional on live to preserve 25+ FPS

        from detection.vehicle_tracker import VehicleTracker
        from detection.violation_detector import ViolationDetector

        tracker = VehicleTracker(max_lost=20, iou_threshold=0.3)
        violation_detector = ViolationDetector(
            self.vp.helmet_detector,
            self.vp.signal_detector,
            permitted_direction=permitted_dir,
            stop_line_y_ratio=stop_line_ratio
        )
        self.vp.signal_detector.set_signal_state(signal_state)

        frame_count = 0
        while self.is_running and self.cap is not None and self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                time.sleep(0.05)
                continue

            frame_count += 1
            frame = cv2.resize(frame, (800, 480))

            # Detect
            all_dets = self.vp.vehicle_detector.detect(frame)
            veh_dets = [d for d in all_dets if d['label'] in ['car', 'motorcycle', 'bus', 'truck']]
            per_dets = [d for d in all_dets if d['label'] == 'person']

            # Track
            active_tracks = tracker.update(veh_dets)
            self.active_vehicles_count = len(active_tracks)

            for t in active_tracks:
                record_vehicle(t['track_id'], t['label'])

            # Violations
            violations = violation_detector.inspect_violations(frame, active_tracks, per_dets, signal_state=signal_state)
            for v in violations:
                plate_text = "UNREGISTERED"
                if enable_ocr:
                    x1, y1, x2, y2 = v['bbox']
                    crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
                    plate_text, _, _ = self.vp.plate_recognizer.recognize(crop)

                ev_file = self.vp.evidence_capture.capture(
                    frame=frame,
                    bbox=v['bbox'],
                    violation_type=v['violation_type'],
                    track_id=v['track_id'],
                    vehicle_type=v['vehicle_type'],
                    plate_number=plate_text,
                    confidence=v['confidence'],
                    details=v.get('details', ''),
                    review_status=v.get('review_status', 'Pending')
                )

                record_violation(
                    tracking_id=v['track_id'],
                    violation_type=v['violation_type'],
                    confidence=v['confidence'],
                    evidence_image=ev_file,
                    video_source=f"Live Camera {self.source}",
                    registration_number=plate_text,
                    vehicle_type=v['vehicle_type'],
                    review_status=v.get('review_status', 'Pending'),
                    details=v.get('details', '')
                )
                self.violations_count += 1

            # Overlay
            self.vp._draw_overlay(frame, active_tracks, stop_line_ratio, signal_state, frame_count, 30)

            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
