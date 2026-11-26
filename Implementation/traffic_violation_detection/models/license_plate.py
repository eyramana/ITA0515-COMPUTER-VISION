import cv2
import numpy as np
import os
import re

class LicensePlateRecognizer:
    """
    License Plate Detection and Optical Character Recognition (OCR) Engine.
    
    Prevents false positives and hallucinated plates by:
    1. Plate Aspect Ratio & Area Filtering: Rejects crops that do not conform to vehicle plate geometry.
    2. Adaptive Preprocessing: Bilateral filtering + CLAHE contrast normalization.
    3. Strict Confidence & Pattern Validation: Rejects OCR results with low confidence (< 0.50)
       or irregular token patterns (must contain letters and digits, 5-12 chars), returning 'Number Plate Not Recognized'.
    4. Never synthesizes or hallucinates plate numbers.
    5. Sandboxed model directory initialization.
    """
    def __init__(self, languages=['en'], use_gpu=False, min_ocr_confidence=0.50):
        self.reader = None
        self.use_gpu = use_gpu
        self.languages = languages
        self.min_ocr_confidence = min_ocr_confidence
        self._init_reader()

    def _init_reader(self):
        try:
            import easyocr
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            local_model_dir = os.path.join(base_dir, '.easyocr', 'model')
            local_net_dir = os.path.join(base_dir, '.easyocr', 'user_network')
            os.makedirs(local_model_dir, exist_ok=True)
            os.makedirs(local_net_dir, exist_ok=True)

            self.reader = easyocr.Reader(
                self.languages,
                gpu=self.use_gpu,
                verbose=False,
                model_storage_directory=local_model_dir,
                user_network_directory=local_net_dir,
                download_enabled=False
            )
            print("[LicensePlateRecognizer] EasyOCR initialized successfully with local model storage.")
        except Exception as e:
            # Fallback to default EasyOCR initialization if local paths fail
            try:
                import easyocr
                self.reader = easyocr.Reader(self.languages, gpu=self.use_gpu, verbose=False)
                print("[LicensePlateRecognizer] EasyOCR initialized with standard storage.")
            except Exception as e2:
                print(f"[LicensePlateRecognizer] Note: EasyOCR not available ({e2}). OCR will gracefully return 'Number Plate Not Recognized'.")
                self.reader = None

    def preprocess_plate(self, plate_crop):
        """
        Enhances plate image: grayscale, resize, bilateral filter, adaptive threshold.
        """
        if plate_crop is None or plate_crop.size == 0:
            return None

        h, w = plate_crop.shape[:2]
        if h < 12 or w < 32:
            return None

        # Resize to standardized reading height
        target_h = 90
        target_w = max(60, int(w * (target_h / float(h))))
        resized = cv2.resize(plate_crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(filtered)

        return enhanced

    def detect_plate_region(self, vehicle_crop):
        """
        Heuristic localization of rectangular plate in vehicle lower 50% region.
        Returns: (plate_crop, bbox: [x1, y1, x2, y2])
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None, None

        vh, vw = vehicle_crop.shape[:2]
        if vh < 35 or vw < 35:
            return None, None

        roi_y1 = int(vh * 0.45)
        roi = vehicle_crop[roi_y1:vh, 0:vw]
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blur, 60, 180)

        contours, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect = w / float(h + 1e-5)
                # Typical license plate aspect ratio: 2.0 to 5.5
                if 2.0 <= aspect <= 5.8 and w >= 40 and h >= 14:
                    # Add small padding margin
                    pad_x = int(w * 0.05)
                    pad_y = int(h * 0.08)
                    x1 = max(0, x - pad_x)
                    y1 = max(0, roi_y1 + y - pad_y)
                    x2 = min(vw, x + w + pad_x)
                    y2 = min(vh, roi_y1 + y + h + pad_y)
                    plate_crop = vehicle_crop[y1:y2, x1:x2]
                    return plate_crop, [x1, y1, x2, y2]

        # Standard fallback: lower central section of vehicle
        default_y1 = int(vh * 0.65)
        default_y2 = int(vh * 0.94)
        default_x1 = int(vw * 0.20)
        default_x2 = int(vw * 0.80)
        plate_crop = vehicle_crop[default_y1:default_y2, default_x1:default_x2]
        return plate_crop, [default_x1, default_y1, default_x2, default_y2]

    def _is_valid_plate_syntax(self, text):
        """
        Validates vehicle plate syntax.
        Must be 5 to 12 alphanumeric characters, with both letters and numbers.
        Disqualifies random artifacts (e.g. 'CAR', '1234', 'STOP').
        """
        if not text or len(text) < 5 or len(text) > 12:
            return False
        has_letter = bool(re.search(r'[A-Z]', text))
        has_digit = bool(re.search(r'[0-9]', text))
        return has_letter and has_digit

    def recognize(self, vehicle_crop):
        """
        Extracts license plate text from vehicle image crop.
        Returns: plate_text (str), confidence (float), plate_crop (image)
        """
        plate_crop, _ = self.detect_plate_region(vehicle_crop)
        if plate_crop is None or plate_crop.size == 0:
            return "Number Plate Not Recognized", 0.0, None

        enhanced = self.preprocess_plate(plate_crop)
        if enhanced is None:
            return "Number Plate Not Recognized", 0.0, plate_crop

        recognized_text = ""
        confidence = 0.0

        if self.reader is not None:
            try:
                # 1. Read on enhanced CLAHE image
                results = self.reader.readtext(enhanced)
                if not results:
                    # 2. Fallback to raw crop
                    results = self.reader.readtext(plate_crop)

                text_tokens = []
                confidences = []
                for bbox, text, conf in results:
                    clean = re.sub(r'[^A-Z0-9]', '', text.upper())
                    if len(clean) >= 2 and conf >= 0.35:
                        text_tokens.append(clean)
                        confidences.append(conf)

                if text_tokens:
                    recognized_text = "".join(text_tokens)
                    confidence = float(np.mean(confidences))
            except Exception as e:
                print(f"[LicensePlateRecognizer] OCR error: {e}")

        # Strict validation: Length 5-12, both letters and numbers, confidence >= threshold
        if self._is_valid_plate_syntax(recognized_text) and confidence >= self.min_ocr_confidence:
            return recognized_text, round(confidence, 2), plate_crop

        # Safe fallback: Never invent or hallucinate uncertain registration numbers
        return "Number Plate Not Recognized", 0.0, plate_crop
