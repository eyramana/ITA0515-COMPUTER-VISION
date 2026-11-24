import os
import cv2
import datetime

class EvidenceCapture:
    """
    Evidence Capture and Annotator.
    Saves high-resolution violation snapshot frames with bounding box, metadata banner,
    violation tag, confidence score, explicit reasoning details, and timestamp watermark.
    """
    def __init__(self, evidence_dir):
        self.evidence_dir = evidence_dir
        os.makedirs(self.evidence_dir, exist_ok=True)

    def capture(self, frame, bbox, violation_type, track_id, vehicle_type, plate_number='UNREGISTERED', confidence=0.85, details='', review_status='Pending'):
        """
        Annotates frame with detailed audit information and saves to static evidence folder.
        Returns filename relative to static/evidence/.
        """
        if frame is None or frame.size == 0:
            return ""

        snapshot = frame.copy()
        h, w = snapshot.shape[:2]

        x1, y1, x2, y2 = bbox
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w - 1, int(x2)))
        y2 = max(0, min(h - 1, int(y2)))

        # Color coding
        box_color = (0, 0, 255) # Red default
        if violation_type == 'Helmet Violation':
            box_color = (0, 140, 255) # Amber/Orange
        elif violation_type == 'Triple Riding':
            box_color = (180, 0, 255) # Magenta
        elif violation_type == 'Wrong-Way Driving':
            box_color = (0, 69, 255)  # Orange-Red

        cv2.rectangle(snapshot, (x1, y1), (x2, y2), box_color, 3)

        # Multi-line Top Banner with Comprehensive Metadata
        banner_height = 84
        overlay = snapshot.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_height), (15, 20, 28), -1)
        cv2.addWeighted(overlay, 0.88, snapshot, 0.12, 0, snapshot)

        timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        status_tag = f"[{review_status.upper()}]" if review_status else "[VERIFIED]"
        title_text = f"TRAFFIC VIOLATION AUDIT {status_tag}: {violation_type.upper()}"
        line1_text = f"Track: #{track_id} | Class: {vehicle_type.capitalize()} | Plate: {plate_number} | Conf: {confidence:.2f} | Time: {timestamp_str}"
        line2_text = f"Audit Reason: {details}" if details else "Audit Reason: Verified rule violation threshold exceeded."

        cv2.putText(snapshot, title_text, (20, 24), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 220, 255), 2)
        cv2.putText(snapshot, line1_text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 235, 245), 1)
        cv2.putText(snapshot, line2_text[:115], (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 210, 240), 1)

        now_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        safe_name = violation_type.lower().replace(" ", "_").replace("-", "_")
        filename = f"ev_{safe_name}_id{track_id}_{now_ts}.jpg"
        filepath = os.path.join(self.evidence_dir, filename)

        cv2.imwrite(filepath, snapshot, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return filename
