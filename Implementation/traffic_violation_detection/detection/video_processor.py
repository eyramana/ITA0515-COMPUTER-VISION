import os
import cv2
import time
from models.vehicle_detector import VehicleDetector
from models.helmet_detector import HelmetDetector
from models.traffic_signal import TrafficSignalDetector
from models.license_plate import LicensePlateRecognizer
from detection.vehicle_tracker import VehicleTracker
from detection.violation_detector import ViolationDetector
from detection.evidence_capture import EvidenceCapture
from database.db import record_vehicle, record_violation, update_session

class VideoProcessor:
    """
    Frame-by-frame Video Processing and Live Streaming Pipeline.
    Integrates detectors, trackers, OCR, violation detectors, and database logging.
    Includes comprehensive Debug Mode with real-time HUD overlays, bounding box details,
    tracking vectors, and violation reasoning.
    """
    def __init__(self, config):
        self.config = config
        self.evidence_dir = config.EVIDENCE_FOLDER
        self.processed_dir = config.PROCESSED_FOLDER

        self.vehicle_detector = VehicleDetector(model_path=config.YOLO_MODEL, confidence_threshold=config.VEHICLE_CONFIDENCE)
        self.helmet_detector = HelmetDetector(
            custom_model_path=getattr(config, 'HELMET_MODEL', None),
            confidence_threshold=config.HELMET_CONFIDENCE,
            min_rider_height=getattr(config, 'MIN_RIDER_HEIGHT', 45)
        )
        self.signal_detector = TrafficSignalDetector()
        self.signal_detector.set_stop_line(config.STOP_LINE_Y_RATIO)
        self.plate_recognizer = LicensePlateRecognizer(use_gpu=False, min_ocr_confidence=getattr(config, 'OCR_MIN_CONFIDENCE', 0.50))

        self.evidence_capture = EvidenceCapture(self.evidence_dir)

        self.is_processing = False
        self.current_progress = 0.0
        self.current_fps = 0.0
        self.latest_violations = []

    def process_video_file(self, video_path, session_id, options=None):
        options = options or {}
        signal_state = options.get('signal_state', 'RED')
        stop_line_ratio = float(options.get('stop_line_ratio', self.config.STOP_LINE_Y_RATIO))
        permitted_dir = options.get('permitted_dir', self.config.WRONG_WAY_ALLOWED_DIRECTION)
        enable_ocr = options.get('enable_ocr', True)
        debug_mode = options.get('debug_mode', True)

        tracker = VehicleTracker(max_lost=30, iou_threshold=0.25)
        violation_detector = ViolationDetector(
            self.helmet_detector,
            self.signal_detector,
            permitted_direction=permitted_dir,
            stop_line_y_ratio=stop_line_ratio
        )
        if signal_state != 'AUTO':
            self.signal_detector.set_signal_state(signal_state)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[VideoProcessor] Failed to open video: {video_path}")
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        target_w = 960
        target_h = int(frame_h * (target_w / float(frame_w))) if frame_w > 0 else 540

        base_name = os.path.basename(video_path)
        output_filename = f"processed_{os.path.splitext(base_name)[0]}.mp4"
        output_path = os.path.join(self.processed_dir, output_filename)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, orig_fps, (target_w, target_h))

        frame_idx = 0
        total_vehicles_seen = set()
        violations_count = 0
        self.is_processing = True

        while cap.isOpened() and self.is_processing:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            frame = cv2.resize(frame, (target_w, target_h))

            # 1. Detect vehicles, persons, and traffic signals
            all_dets = self.vehicle_detector.detect(frame)
            vehicle_dets = [d for d in all_dets if d['label'] in ['car', 'motorcycle', 'bus', 'truck']]
            person_dets = [d for d in all_dets if d['label'] == 'person']
            signal_dets = [d for d in all_dets if d['label'] == 'traffic light']

            # Auto-detect signal state from detected traffic lights if enabled
            if signal_state == 'AUTO' and len(signal_dets) > 0:
                sx1, sy1, sx2, sy2 = signal_dets[0]['bbox']
                tl_crop = frame[max(0, sy1):min(target_h, sy2), max(0, sx1):min(target_w, sx2)]
                current_active_signal = self.signal_detector.detect_state_from_roi(tl_crop)
            else:
                current_active_signal = signal_state if signal_state != 'AUTO' else self.signal_detector.current_state

            # 2. Tracking with motion filtering and ByteTrack association
            active_tracks = tracker.update(vehicle_dets)
            for t in active_tracks:
                total_vehicles_seen.add(t['track_id'])
                record_vehicle(t['track_id'], t['label'])

            # 3. Violation Detection with Temporal Verification
            detected_violations = violation_detector.inspect_violations(
                frame, active_tracks, person_dets, signal_state=current_active_signal
            )

            # 4. Handle Confirmed Violations
            for v in detected_violations:
                tid = v['track_id']
                vtype = v['violation_type']
                vbbox = v['bbox']
                vlabel = v['vehicle_type']
                vconf = v['confidence']
                vdetails = v.get('details', '')
                vstatus = v.get('review_status', 'Pending')

                # Crop vehicle for license plate OCR
                x1, y1, x2, y2 = vbbox
                vh, vw = frame.shape[:2]
                veh_crop = frame[max(0, y1):min(vh, y2), max(0, x1):min(vw, x2)]

                plate_num = "UNREGISTERED"
                if enable_ocr and veh_crop.size > 0:
                    plate_num, pconf, _ = self.plate_recognizer.recognize(veh_crop)

                # Capture Evidence with detailed metadata banner
                ev_filename = self.evidence_capture.capture(
                    frame=frame,
                    bbox=vbbox,
                    violation_type=vtype,
                    track_id=tid,
                    vehicle_type=vlabel,
                    plate_number=plate_num,
                    confidence=vconf,
                    details=vdetails,
                    review_status=vstatus
                )

                # Flag as Uncertain review status if evidence is borderline
                if vconf < 0.75:
                    vstatus = 'Uncertain'

                record_violation(
                    tracking_id=tid,
                    violation_type=vtype,
                    confidence=vconf,
                    evidence_image=ev_filename,
                    video_source=os.path.basename(video_path),
                    registration_number=plate_num,
                    vehicle_type=vlabel,
                    review_status=vstatus,
                    details=vdetails
                )
                violations_count += 1
                self.latest_violations.append({
                    'id': tid,
                    'type': vtype,
                    'time': time.strftime("%H:%M:%S"),
                    'reason': vdetails
                })
                print(f"[Violation Registered] #{tid} {vtype} ({vstatus}) - {vdetails}")

            # 5. Overlay Graphics & Debug Mode
            self._draw_overlay(frame, active_tracks, stop_line_ratio, current_active_signal, frame_idx, orig_fps, debug_mode)
            out.write(frame)

            if total_frames > 0:
                self.current_progress = round((frame_idx / float(total_frames)) * 100, 1)

        cap.release()
        out.release()
        self.is_processing = False
        self.current_progress = 100.0

        update_session(
            session_id=session_id,
            vehicles_detected=len(total_vehicles_seen),
            violations_detected=violations_count,
            processed_video_path=output_filename
        )

        return {
            'processed_video': output_filename,
            'total_vehicles': len(total_vehicles_seen),
            'total_violations': violations_count,
            'total_frames': frame_idx
        }

    def _draw_overlay(self, frame, active_tracks, stop_line_ratio, signal_state, frame_num, fps, debug_mode=True):
        h, w = frame.shape[:2]
        stop_line_y = int(h * stop_line_ratio)

        # 1. Virtual Stop Line
        line_color = (0, 0, 255) if signal_state == 'RED' else ((0, 255, 255) if signal_state == 'YELLOW' else (0, 255, 0))
        cv2.line(frame, (0, stop_line_y), (w, stop_line_y), line_color, 2)
        cv2.putText(frame, f"STOP LINE [SIGNAL: {signal_state}]", (15, stop_line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, line_color, 2)

        # 2. Draw Tracks & Debug Info
        for t in active_tracks:
            x1, y1, x2, y2 = t['bbox']
            tid = t['track_id']
            label = t['label']
            conf = t.get('confidence', 0.8)
            direction = t.get('direction', 'stationary')
            speed = t.get('speed_px', 0.0)

            has_violation = len(t['violations']) > 0
            color = (0, 0, 255) if has_violation else (0, 210, 80)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Debug Tag: ID, Label, Conf, Direction, Speed
            if debug_mode:
                tag = f"#{tid} {label} ({conf:.2f}) | {direction} {speed:.1f}px/f"
            else:
                tag = f"#{tid} {label}"

            if has_violation:
                tag += f" [{','.join(t['violations'])}]"

            tag_w = len(tag) * 8 + 10
            cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + tag_w, y1), color, -1)
            cv2.putText(frame, tag, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

            # Centroid Trajectory Tail
            traj = t['trajectory']
            if len(traj) > 1:
                for i in range(1, len(traj)):
                    cv2.line(frame, traj[i - 1], traj[i], (0, 255, 255), 2)

        # 3. Status HUD (Top Left)
        hud = frame.copy()
        cv2.rectangle(hud, (10, 10), (340, 95), (15, 20, 28), -1)
        cv2.addWeighted(hud, 0.80, frame, 0.20, 0, frame)

        cv2.putText(frame, "TrafficAI Surveillance Monitor", (20, 32), cv2.FONT_HERSHEY_DUPLEX, 0.52, (0, 220, 255), 1)
        cv2.putText(frame, f"Active Vehicles: {len(active_tracks)} | Frame: {frame_num}", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 225, 235), 1)
        cv2.putText(frame, f"Traffic Signal: {signal_state} | Mode: {'DEBUG ACTIVE' if debug_mode else 'NORMAL'}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.42, line_color, 1)
        cv2.putText(frame, f"Violations Detected: {len(self.latest_violations)}", (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 205, 215), 1)
