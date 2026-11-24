import os
import sys
import unittest
import numpy as np
import cv2

# Add base directory to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config import Config
from database.db import init_db, record_vehicle, record_violation, get_all_violations, get_dashboard_stats
from models.vehicle_detector import VehicleDetector
from models.helmet_detector import HelmetDetector
from models.traffic_signal import TrafficSignalDetector
from models.license_plate import LicensePlateRecognizer
from detection.vehicle_tracker import VehicleTracker
from detection.violation_detector import ViolationDetector
from detection.evidence_capture import EvidenceCapture
from app import create_app

class TestTrafficViolationDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def test_01_database_operations(self):
        """Test vehicle & violation insertion, deduplication and queries."""
        vid = record_vehicle(tracking_id=101, vehicle_type='car', registration_number='TEST1234')
        self.assertIsNotNone(vid)

        # Test violation logging with details and review_status
        v_id = record_violation(
            tracking_id=101,
            violation_type='Red Light Violation',
            confidence=0.95,
            evidence_image='test_ev.jpg',
            video_source='test.mp4',
            registration_number='TEST1234',
            vehicle_type='car',
            review_status='Verified',
            details='Test red light violation reasoning'
        )
        self.assertIsNotNone(v_id)

        # Test duplicate suppression for same tracking ID and video source
        v_id_dup = record_violation(
            tracking_id=101,
            violation_type='Red Light Violation',
            confidence=0.95,
            evidence_image='test_ev.jpg',
            video_source='test.mp4',
            registration_number='TEST1234',
            vehicle_type='car'
        )
        self.assertEqual(v_id, v_id_dup)

        # Test dashboard stats
        stats = get_dashboard_stats()
        self.assertGreaterEqual(stats['total_vehicles'], 1)
        self.assertGreaterEqual(stats['total_violations'], 1)
        self.assertGreaterEqual(stats['red_light'], 1)

    def test_02_vehicle_tracker(self):
        """Test tracking ID persistence and trajectory calculation."""
        tracker = VehicleTracker(iou_threshold=0.25)
        
        # Frame 1: Detection at (100, 100, 200, 200)
        dets1 = [{'bbox': [100, 100, 200, 200], 'class_id': 2, 'label': 'car', 'confidence': 0.88}]
        active1 = tracker.update(dets1)
        self.assertEqual(len(active1), 1)
        track_id = active1[0]['track_id']

        # Frame 2: Shifted downwards (105, 120, 205, 220)
        dets2 = [{'bbox': [105, 120, 205, 220], 'class_id': 2, 'label': 'car', 'confidence': 0.90}]
        active2 = tracker.update(dets2)
        self.assertEqual(len(active2), 1)
        self.assertEqual(active2[0]['track_id'], track_id)
        self.assertEqual(active2[0]['direction'], 'down')

    def test_03_traffic_signal_and_stop_line(self):
        """Test traffic signal detector logic and virtual stop line crossing."""
        signal = TrafficSignalDetector()
        signal.set_stop_line(0.60) # 60% of height = 600px for 1000px height
        signal.set_signal_state('RED')

        # Vehicle originates before the line (initial_y=450) and crosses from 580 to 620 at speed 4.0
        violation = signal.check_stop_line_violation(
            prev_bottom_y=580, current_bottom_y=620, frame_height=1000, speed=4.0, initial_y=450
        )
        self.assertTrue(violation)

        # Vehicle entered video ALREADY past the stop line (initial_y=650) -> should NOT violate
        no_violation_origin = signal.check_stop_line_violation(
            prev_bottom_y=680, current_bottom_y=710, frame_height=1000, speed=4.0, initial_y=650
        )
        self.assertFalse(no_violation_origin)

        # Vehicle stopped at the line with jitter speed 0.5px/f -> should NOT violate
        no_violation_jitter = signal.check_stop_line_violation(
            prev_bottom_y=600, current_bottom_y=602, frame_height=1000, speed=0.5, initial_y=450
        )
        self.assertFalse(no_violation_jitter)

        # Signal GREEN: should not violate
        signal.set_signal_state('GREEN')
        no_violation_green = signal.check_stop_line_violation(
            prev_bottom_y=580, current_bottom_y=620, frame_height=1000, speed=4.0, initial_y=450
        )
        self.assertFalse(no_violation_green)

    def test_04_helmet_and_triple_riding(self):
        """Test helmet and triple riding association on motorcycles and pedestrian rejection."""
        helmet_det = HelmetDetector()
        dummy_frame = np.zeros((600, 800, 3), dtype=np.uint8)
        moto_box = [200, 200, 350, 450]
        
        # Scenario 1: 3 seated riders on motorcycle
        riders = [
            {'bbox': [210, 150, 255, 320], 'class_id': 0, 'label': 'person'},
            {'bbox': [250, 150, 295, 320], 'class_id': 0, 'label': 'person'},
            {'bbox': [290, 160, 335, 330], 'class_id': 0, 'label': 'person'}
        ]

        result = helmet_det.analyze_motorcycle(dummy_frame, moto_box, riders)
        self.assertEqual(result['riders_count'], 3)
        self.assertTrue(result['is_triple_riding'])

        # Scenario 2: Nearby pedestrian walking beside motorcycle (feet at y=520, below bike)
        pedestrian = [{'bbox': [130, 250, 180, 520], 'class_id': 0, 'label': 'person'}]
        ped_result = helmet_det.analyze_motorcycle(dummy_frame, moto_box, pedestrian)
        self.assertEqual(ped_result['riders_count'], 0)

        # Scenario 3: Distant rider (< 45px height) -> should classify as UNCERTAIN
        tiny_rider = [{'bbox': [240, 185, 265, 225], 'class_id': 0, 'label': 'person'}] # height = 40px < 45px
        tiny_result = helmet_det.analyze_motorcycle(dummy_frame, moto_box, tiny_rider)
        self.assertEqual(len(tiny_result['uncertain_riders']), 1)
        self.assertEqual(len(tiny_result['helmet_violations']), 0)

    def test_05_license_plate_pipeline(self):
        """Test license plate reader with clear fallback handling and strict validation."""
        lp = LicensePlateRecognizer(use_gpu=False, min_ocr_confidence=0.50)
        dummy_car = np.zeros((200, 300, 3), dtype=np.uint8)
        # Put synthetic plate rectangle
        cv2.rectangle(dummy_car, (100, 130), (200, 170), (255, 255, 255), -1)
        cv2.putText(dummy_car, "MH12AB1234", (105, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        text, conf, plate_crop = lp.recognize(dummy_car)
        self.assertIsNotNone(plate_crop)
        self.assertTrue(isinstance(text, str))

        # Test syntax validation rejects invalid tokens
        self.assertFalse(lp._is_valid_plate_syntax("1234"))
        self.assertFalse(lp._is_valid_plate_syntax("STOP"))
        self.assertTrue(lp._is_valid_plate_syntax("DL01AB1234"))

    def test_06_wrong_way_and_bidirectional(self):
        """Test wrong way violation engine and bidirectional bypass."""
        signal = TrafficSignalDetector()
        helmet = HelmetDetector()
        
        # Test bidirectional road setting ('both'): no vehicle should be flagged as wrong-way
        detector_bi = ViolationDetector(helmet, signal, permitted_direction='both')
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_track = [{
            'track_id': 1,
            'bbox': [100, 100, 150, 150],
            'label': 'car',
            'trajectory': [(125, y) for y in range(400, 200, -5)], # moving UP
            'violations': set(),
            'candidate_counts': {},
            'direction': 'up',
            'speed_px': 5.0,
            'dy': -200,
            'dx': 0,
            'frames_visible': 40
        }]
        v_bi = detector_bi.inspect_violations(dummy_frame, dummy_track, [])
        self.assertEqual(len(v_bi), 0)

        # Test stationary vehicle: speed < 2.0 or direction 'stationary' -> no wrong-way violation
        detector_down = ViolationDetector(helmet, signal, permitted_direction='down')
        stationary_track = [{
            'track_id': 2,
            'bbox': [100, 100, 150, 150],
            'label': 'car',
            'trajectory': [(125, 200)] * 20,
            'violations': set(),
            'candidate_counts': {},
            'direction': 'stationary',
            'speed_px': 0.0,
            'dy': 0,
            'dx': 0,
            'frames_visible': 20
        }]
        v_stat = detector_down.inspect_violations(dummy_frame, stationary_track, [])
        self.assertEqual(len(v_stat), 0)

    def test_07_flask_routes(self):
        """Test Flask application endpoints."""
        app = create_app()
        client = app.test_client()

        res_dash = client.get('/')
        self.assertEqual(res_dash.status_code, 200)

        res_video = client.get('/video-analysis')
        self.assertEqual(res_video.status_code, 200)

        res_live = client.get('/live-monitoring')
        self.assertEqual(res_live.status_code, 200)

        res_violations = client.get('/violations')
        self.assertEqual(res_violations.status_code, 200)

        res_analytics = client.get('/analytics')
        self.assertEqual(res_analytics.status_code, 200)

        res_export = client.get('/export-csv')
        self.assertEqual(res_export.status_code, 200)
        self.assertEqual(res_export.mimetype, 'text/csv')

if __name__ == '__main__':
    unittest.main()
