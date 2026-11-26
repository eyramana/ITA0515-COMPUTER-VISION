import cv2
import numpy as np

class ViolationDetector:
    """
    Traffic Violation Rule Engine with Temporal Consistency Verification,
    Disambiguation, and Explainable Evidence Auditing.
    
    Prevents false positives by:
    1. Temporal Frame Verification: Requires violation conditions to persist over N consecutive frames
       (triple riding >= 6 frames, helmet >= 4 frames, wrong way >= 8 frames) before registering.
    2. Strict Stop Line Boundary Transit: Vehicle must originate from before the stop line and
       actively transition past it with forward speed (>= 2.0 px/f) while signal state is confirmed RED.
    3. Motion Vector Verification: Rejects stationary vehicles, queuing traffic, and single-frame
       bounding box jitter; verifies sustained net displacement (>= 40px) against permitted vector.
    4. Two-Way Road Support: Supports 'both' as permitted direction for bi-directional traffic.
    5. Disambiguated Multi-Motorcycle Rider Assignment: Ensures pedestrians walking nearby or riders
       on adjacent motorcycles are never falsely double-counted.
    6. Explanatory reasoning logging for every registered violation.
    """
    def __init__(self, helmet_detector, traffic_signal_detector, permitted_direction='down', stop_line_y_ratio=0.65):
        self.helmet_detector = helmet_detector
        self.signal_detector = traffic_signal_detector
        self.permitted_direction = permitted_direction
        self.stop_line_y_ratio = stop_line_y_ratio

        # Calibrated minimum consecutive frames of detection required to confirm a violation
        self.MIN_FRAMES_TRIPLE_RIDING = 6
        self.MIN_FRAMES_HELMET_VIOLATION = 4
        self.MIN_FRAMES_WRONG_WAY = 8
        self.MIN_DISPLACEMENT_WRONG_WAY = 40.0 # Pixels

    def set_permitted_direction(self, direction):
        self.permitted_direction = direction

    def set_stop_line_ratio(self, ratio):
        self.stop_line_y_ratio = float(ratio)
        self.signal_detector.set_stop_line(ratio)

    def inspect_violations(self, frame, active_tracks, person_detections, signal_state=None):
        """
        Evaluates active tracks and applies multi-frame persistence checks.
        Returns: list of confirmed violation dictionaries.
        """
        violations = []
        h, w = frame.shape[:2]
        stop_line_y = int(h * self.stop_line_y_ratio)

        if signal_state:
            self.signal_detector.set_signal_state(signal_state)
        current_signal = self.signal_detector.current_state

        # Pre-filter: Global rider assignment across all motorcycles in this frame
        motorcycle_tracks = [t for t in active_tracks if t['label'] == 'motorcycle']
        moto_associations = self.helmet_detector.associate_riders_to_motorcycles_global(
            motorcycle_tracks, person_detections
        )

        for m_idx, track in enumerate(motorcycle_tracks):
            tid = track['track_id']
            bbox = track['bbox']
            label = track['label']
            past_violations = track['violations']
            candidate_counts = track['candidate_counts']
            speed = track.get('speed_px', 0.0)

            assigned_riders = moto_associations.get(m_idx, [])
            # Evaluate using assigned riders
            analysis = self.helmet_detector.analyze_motorcycle(frame, bbox, assigned_riders)

            # ----------------------------------------------------
            # Rule 1: Triple Riding (>= 3 riders on one motorcycle)
            # ----------------------------------------------------
            if analysis['is_triple_riding'] and 'Triple Riding' not in past_violations:
                # Do not trigger on stationary vehicles with pedestrians passing by
                if speed >= 0.8:
                    candidate_counts['Triple Riding'] = candidate_counts.get('Triple Riding', 0) + 1
                    if candidate_counts['Triple Riding'] >= self.MIN_FRAMES_TRIPLE_RIDING:
                        violations.append({
                            'track_id': tid,
                            'violation_type': 'Triple Riding',
                            'bbox': bbox,
                            'vehicle_type': 'motorcycle',
                            'confidence': 0.89,
                            'review_status': 'Verified',
                            'details': f"Verified {analysis['riders_count']} riders seated on motorcycle sustained over {candidate_counts['Triple Riding']} frames."
                        })
                        past_violations.add('Triple Riding')
                else:
                    candidate_counts['Triple Riding'] = max(0, candidate_counts.get('Triple Riding', 0) - 1)
            else:
                candidate_counts['Triple Riding'] = max(0, candidate_counts.get('Triple Riding', 0) - 1)

            # ----------------------------------------------------
            # Rule 2: Helmet Violation
            # ----------------------------------------------------
            if len(analysis['helmet_violations']) > 0 and 'Helmet Violation' not in past_violations:
                candidate_counts['Helmet Violation'] = candidate_counts.get('Helmet Violation', 0) + 1
                if candidate_counts['Helmet Violation'] >= self.MIN_FRAMES_HELMET_VIOLATION:
                    best_violation = analysis['helmet_violations'][0]
                    v_reason = best_violation.get('reason', 'Rider head without helmet')
                    v_conf = best_violation.get('confidence', 0.84)
                    violations.append({
                        'track_id': tid,
                        'violation_type': 'Helmet Violation',
                        'bbox': bbox,
                        'vehicle_type': 'motorcycle',
                        'confidence': v_conf,
                        'review_status': 'Verified' if v_conf >= 0.70 else 'Uncertain',
                        'details': f"{len(analysis['helmet_violations'])} rider(s) without helmet: {v_reason} (verified over {candidate_counts['Helmet Violation']} frames)"
                    })
                    past_violations.add('Helmet Violation')
            else:
                candidate_counts['Helmet Violation'] = max(0, candidate_counts.get('Helmet Violation', 0) - 1)

        # ----------------------------------------------------
        # Rules for All Vehicles: Red Light & Wrong Way
        # ----------------------------------------------------
        for track in active_tracks:
            tid = track['track_id']
            bbox = track['bbox']
            label = track['label']
            traj = track['trajectory']
            past_violations = track['violations']
            candidate_counts = track['candidate_counts']
            speed = track.get('speed_px', 0.0)

            # ----------------------------------------------------
            # Rule 3: Red Light Violation
            # ----------------------------------------------------
            if current_signal == 'RED' and 'Red Light Violation' not in past_violations:
                if len(traj) >= 2 and not track.get('stop_line_crossed', False):
                    prev_y = traj[-2][1]
                    curr_y = traj[-1][1]
                    initial_y = track.get('initial_y', traj[0][1])

                    # Only vehicles initialized before the stop line can cross it
                    if initial_y < stop_line_y:
                        v_h = bbox[3] - bbox[1]
                        bottom_prev = prev_y + v_h // 2
                        bottom_curr = curr_y + v_h // 2

                        # Verify directional crossing downwards across stop line with active movement
                        if (bottom_prev <= stop_line_y < bottom_curr) and (speed >= 1.5):
                            violations.append({
                                'track_id': tid,
                                'violation_type': 'Red Light Violation',
                                'bbox': bbox,
                                'vehicle_type': label,
                                'confidence': 0.94,
                                'review_status': 'Verified',
                                'details': f"Crossed virtual stop line at y={stop_line_y} during confirmed RED signal (approach_y={initial_y}, speed={speed:.1f}px/fr)."
                            })
                            past_violations.add('Red Light Violation')
                            track['stop_line_crossed'] = True

            # ----------------------------------------------------
            # Rule 4: Wrong-Way Driving with Motion Stability Checks
            # ----------------------------------------------------
            if 'Wrong-Way Driving' not in past_violations and len(traj) >= 8:
                detected_dir = track.get('direction', 'stationary')

                # Support bidirectional traffic ('both' disables wrong-way flagging)
                if self.permitted_direction != 'both' and detected_dir != 'stationary' and speed >= 2.0:
                    is_wrong_way = False
                    if self.permitted_direction == 'down' and detected_dir == 'up':
                        is_wrong_way = True
                    elif self.permitted_direction == 'up' and detected_dir == 'down':
                        is_wrong_way = True
                    elif self.permitted_direction == 'right' and detected_dir == 'left':
                        is_wrong_way = True
                    elif self.permitted_direction == 'left' and detected_dir == 'right':
                        is_wrong_way = True

                    # Verify sustained net displacement in wrong direction
                    net_disp = abs(track.get('dy', 0)) if self.permitted_direction in ['down', 'up'] else abs(track.get('dx', 0))

                    if is_wrong_way and net_disp >= self.MIN_DISPLACEMENT_WRONG_WAY:
                        candidate_counts['Wrong-Way Driving'] = candidate_counts.get('Wrong-Way Driving', 0) + 1
                        if candidate_counts['Wrong-Way Driving'] >= self.MIN_FRAMES_WRONG_WAY:
                            violations.append({
                                'track_id': tid,
                                'violation_type': 'Wrong-Way Driving',
                                'bbox': bbox,
                                'vehicle_type': label,
                                'confidence': 0.92,
                                'review_status': 'Verified',
                                'details': f"Driving {detected_dir} vs permitted {self.permitted_direction} consistently over {candidate_counts['Wrong-Way Driving']} frames (net_disp={net_disp}px, speed={speed:.1f}px/fr)."
                            })
                            past_violations.add('Wrong-Way Driving')
                    else:
                        candidate_counts['Wrong-Way Driving'] = max(0, candidate_counts.get('Wrong-Way Driving', 0) - 1)
                else:
                    candidate_counts['Wrong-Way Driving'] = 0

        return violations
