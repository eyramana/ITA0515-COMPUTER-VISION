import cv2
import numpy as np
import os

class HelmetDetector:
    """
    Dedicated Detector for Two-Wheelers, Riders, and Helmet Compliance.
    Integrates trained YOLOv8 helmet detection model ({0: 'With Helmet', 1: 'Without Helmet'})
    with robust spatial association, distant rider filtering, and uncertain classification.
    
    Prevents false positives by:
    1. Distant / Low-Resolution Filtering: Riders < min_rider_height (45px) or near borders
       are explicitly classified as 'UNCERTAIN' instead of helmetless violations.
    2. Exclusive Bipartite Rider Association: Associates detected people strictly with the best-matching
       motorcycle; a person can never be shared between two motorcycles.
    3. Pedestrian Rejection: Verifies seated posture, vertical overlap with motorcycle chassis/seat,
       and horizontal centrality to discard nearby pedestrians walking on sidewalks or crossings.
    4. Multi-class Status: 'HELMET', 'NO_HELMET', 'UNCERTAIN'.
    5. Context-aware inference: Evaluates head-and-shoulders contextual ROI so YOLO helmet weights
       maintain high recall and precision.
    """
    def __init__(self, custom_model_path=None, confidence_threshold=0.35, min_rider_height=45):
        self.confidence_threshold = confidence_threshold
        self.min_rider_height = min_rider_height
        self.custom_model = None

        # Automatically locate trained weights
        if not custom_model_path:
            candidate_path = os.path.join(os.path.dirname(__file__), 'helmet_yolov8n.pt')
            if os.path.exists(candidate_path):
                custom_model_path = candidate_path

        if custom_model_path and os.path.exists(custom_model_path):
            try:
                # Ensure YOLO uses workspace config dir
                os.environ.setdefault('YOLO_CONFIG_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.ultralytics'))
                from ultralytics import YOLO
                self.custom_model = YOLO(custom_model_path)
                print(f"[HelmetDetector] Loaded trained YOLO helmet model from {custom_model_path}")
            except Exception as e:
                print(f"[HelmetDetector] Note: Could not load custom helmet model ({e}). Using CV heuristic fallback.")
                self.custom_model = None

    def associate_riders_to_motorcycles_global(self, motorcycle_detections, person_detections):
        """
        Globally associates detected persons to motorcycles to prevent any person
        from being associated with multiple motorcycles or nearby pedestrians counted as riders.
        Returns: dict {moto_idx: [person_dict, ...]}
        """
        associations = {i: [] for i in range(len(motorcycle_detections))}
        assigned_persons = set()

        candidates = []
        for m_idx, moto in enumerate(motorcycle_detections):
            mx1, my1, mx2, my2 = moto['bbox']
            mw = mx2 - mx1
            mh = my2 - my1
            mcx = (mx1 + mx2) / 2.0

            for p_idx, person in enumerate(person_detections):
                px1, py1, px2, py2 = person['bbox']
                pw = px2 - px1
                ph = py2 - py1
                pcx = (px1 + px2) / 2.0

                # 1. Horizontal check: Center must be within motorcycle width (+ small tolerance)
                x_margin = mw * 0.15
                if not (mx1 - x_margin <= pcx <= mx2 + x_margin):
                    continue

                # 2. Vertical posture: Seated rider
                # Head near or above motorcycle top
                head_in_seat_zone = (py1 <= my1 + mh * 0.45)
                # Bottom/hips seated on the bike (not standing below bike level on pavement)
                bottom_in_bike_body = (my1 + mh * 0.10 <= py2 <= my2 + mh * 0.12)
                
                # Height proportion: Allow smaller distant riders (from 0.15x up to 1.85x)
                height_ratio = ph / float(mh + 1e-5)
                reasonable_scale = 0.15 <= height_ratio <= 1.85

                if head_in_seat_zone and bottom_in_bike_body and reasonable_scale:
                    # Association cost: lower is better
                    cost = abs(pcx - mcx) / float(mw) + 0.3 * abs(py2 - (my1 + mh * 0.65)) / float(mh)
                    candidates.append((cost, m_idx, p_idx))

        # Sort candidates by best match (lowest cost)
        candidates.sort(key=lambda x: x[0])
        for cost, m_idx, p_idx in candidates:
            if p_idx not in assigned_persons:
                assigned_persons.add(p_idx)
                associations[m_idx].append(person_detections[p_idx])

        return associations

    def associate_riders_to_motorcycle(self, motorcycle_bbox, person_detections, already_assigned=None):
        """
        Associates detected people strictly with the given motorcycle.
        Prevents counting nearby pedestrians or riders belonging to adjacent vehicles.
        """
        mx1, my1, mx2, my2 = motorcycle_bbox
        moto_w = mx2 - mx1
        moto_h = my2 - my1
        moto_cx = (mx1 + mx2) / 2.0

        associated = []
        for p_idx, person in enumerate(person_detections):
            if already_assigned and p_idx in already_assigned:
                continue

            px1, py1, px2, py2 = person['bbox']
            p_w = px2 - px1
            p_h = py2 - py1
            p_cx = (px1 + px2) / 2.0
            p_bottom_y = py2

            # Horizontal overlap check: Person center within motorcycle bounds (+ tolerance)
            x_margin = moto_w * 0.15
            if not (mx1 - x_margin <= p_cx <= mx2 + x_margin):
                continue

            # Rider's bottom/waist must be inside the motorcycle body (seated posture)
            # Pedestrians standing beside motorcycle will have feet below motorcycle body
            is_sitting_on_moto = (py1 <= my1 + moto_h * 0.45) and (my1 + moto_h * 0.05 <= p_bottom_y <= my2 + moto_h * 0.15)
            
            # Person height should be reasonable compared to motorcycle
            height_ratio = p_h / float(moto_h + 1e-5)
            reasonable_scale = 0.15 <= height_ratio <= 1.85

            if is_sitting_on_moto and reasonable_scale:
                dist_to_center = abs(p_cx - moto_cx) / float(moto_w)
                associated.append({
                    'person': person,
                    'dist': dist_to_center
                })

        # Sort by horizontal centrality
        associated.sort(key=lambda x: x['dist'])
        return [item['person'] for item in associated]

    def analyze_motorcycle(self, frame, motorcycle_bbox, person_detections, already_assigned=None):
        """
        Analyzes a motorcycle bounding box against candidate persons.
        Returns:
        - riders_count (int)
        - associated_riders (list)
        - helmet_violations (list): Confirmed helmetless riders
        - uncertain_riders (list): Distant / occluded riders where evidence is insufficient
        - is_triple_riding (bool): Confirmed >= 3 riders
        """
        associated_riders = self.associate_riders_to_motorcycle(motorcycle_bbox, person_detections, already_assigned)
        riders_count = len(associated_riders)
        is_triple_riding = (riders_count >= 3)

        helmet_violations = []
        uncertain_riders = []

        h_img, w_img = frame.shape[:2]

        for rider in associated_riders:
            rx1, ry1, rx2, ry2 = rider['bbox']
            rider_w = rx2 - rx1
            rider_h = ry2 - ry1

            # Check 1: Too small / distant? Do NOT classify as helmetless
            if rider_h < self.min_rider_height or rider_w < 16:
                uncertain_riders.append({
                    'rider_bbox': rider['bbox'],
                    'confidence': 0.50,
                    'reason': f'Low resolution / distant rider (h={rider_h}px < {self.min_rider_height}px)'
                })
                continue

            # Check 2: Partially visible near frame border?
            if rx1 <= 3 or ry1 <= 3 or rx2 >= w_img - 3 or ry2 >= h_img - 3:
                uncertain_riders.append({
                    'rider_bbox': rider['bbox'],
                    'confidence': 0.50,
                    'reason': 'Partially visible rider at image border; classification marked uncertain'
                })
                continue

            # Crop head area: upper 35% of rider bounding box with slight context margin
            head_y1 = max(0, ry1)
            head_y2 = min(h_img, int(ry1 + rider_h * 0.35))
            head_x1 = max(0, rx1)
            head_x2 = min(w_img, rx2)
            head_roi = frame[head_y1:head_y2, head_x1:head_x2]

            if head_roi.shape[0] < 12 or head_roi.shape[1] < 12:
                uncertain_riders.append({
                    'rider_bbox': rider['bbox'],
                    'confidence': 0.50,
                    'reason': 'Head ROI dimensions below inspection threshold'
                })
                continue

            # Check 3: Contextual Head-and-Shoulders Crop for YOLO
            margin_y = int(rider_h * 0.10)
            margin_x = int(rider_w * 0.15)
            ctx_y1 = max(0, ry1 - margin_y)
            ctx_y2 = min(h_img, int(ry1 + rider_h * 0.50))
            ctx_x1 = max(0, rx1 - margin_x)
            ctx_x2 = min(w_img, rx2 + margin_x)
            context_roi = frame[ctx_y1:ctx_y2, ctx_x1:ctx_x2]

            # Evaluate with trained YOLO Helmet model
            status, conf, reason = self._evaluate_head(head_roi, context_roi)
            if status == 'NO_HELMET':
                helmet_violations.append({
                    'rider_bbox': rider['bbox'],
                    'head_bbox': [head_x1, head_y1, head_x2, head_y2],
                    'confidence': conf,
                    'reason': reason
                })
            elif status == 'UNCERTAIN':
                uncertain_riders.append({
                    'rider_bbox': rider['bbox'],
                    'head_bbox': [head_x1, head_y1, head_x2, head_y2],
                    'confidence': conf,
                    'reason': reason
                })

        return {
            'riders_count': riders_count,
            'associated_riders': associated_riders,
            'helmet_violations': helmet_violations,
            'uncertain_riders': uncertain_riders,
            'is_triple_riding': is_triple_riding
        }

    def _evaluate_head(self, head_roi, context_roi=None):
        """
        Classifies head ROI using trained model or heuristic analysis.
        Returns: (status: 'HELMET' | 'NO_HELMET' | 'UNCERTAIN', confidence: float, reason: str)
        """
        if self.custom_model is not None:
            # 1. Try on contextual crop (preferred for YOLO object detector)
            target_img = context_roi if (context_roi is not None and context_roi.size > 0) else head_roi
            try:
                results = self.custom_model(target_img, verbose=False, conf=self.confidence_threshold)
                with_helmet_confs = []
                without_helmet_confs = []

                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        cls_name = r.names.get(cls_id, '').lower()

                        if 'with' in cls_name and 'without' not in cls_name:
                            with_helmet_confs.append(conf)
                        elif 'without' in cls_name or 'no' in cls_name:
                            without_helmet_confs.append(conf)

                if with_helmet_confs and (not without_helmet_confs or max(with_helmet_confs) >= max(without_helmet_confs)):
                    return 'HELMET', round(max(with_helmet_confs), 2), f"YOLO Helmet model verified 'With Helmet' (conf={max(with_helmet_confs):.2f})"
                elif without_helmet_confs and max(without_helmet_confs) >= 0.40:
                    return 'NO_HELMET', round(max(without_helmet_confs), 2), f"YOLO Helmet model detected 'Without Helmet' (conf={max(without_helmet_confs):.2f})"
            except Exception:
                pass  # Fall through to heuristic

        # Computer Vision Heuristic Fallback
        hsv = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 25, 60], dtype=np.uint8)
        upper_skin = np.array([25, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_ratio = np.sum(skin_mask > 0) / float(head_roi.shape[0] * head_roi.shape[1])

        gray = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 40, 120)
        edge_density = np.sum(edges > 0) / float(head_roi.shape[0] * head_roi.shape[1])

        # Clear bare scalp/face without helmet
        if skin_ratio > 0.45 and edge_density < 0.12:
            return 'NO_HELMET', 0.82, f"Bare scalp and facial skin detected (skin_ratio={skin_ratio:.2f})"
        
        # Ambiguous / uncertain case
        if 0.18 < skin_ratio <= 0.45:
            return 'UNCERTAIN', 0.50, f"Ambiguous head ROI (skin_ratio={skin_ratio:.2f}); marked uncertain"

        # Default: Uniform dark or reflective curvature consistent with helmet shell
        return 'HELMET', 0.78, "Uniform curvature consistent with helmet shell"
