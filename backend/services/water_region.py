import cv2
import numpy as np
from typing import Tuple

class WaterRegionSegmenter:
    """
    Color-space & texture based water surface estimation module.
    Detects water region using adaptive HSV range (blues/teals/cyans/greys)
    and spatial morphology, preventing false positives from dry shoreline / vegetation / vessel hulls.
    """

    def __init__(self, coverage_threshold: float = 0.15):
        self.coverage_threshold = coverage_threshold

    def compute_water_mask(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Computes a binary mask (uint8, values 0 or 255) of the water surface.
        Returns:
            mask: np.ndarray (same H, W as input, 255 where water detected)
            coverage_pct: float (percentage of image estimated as water, 0.0 - 100.0)
        """
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # Marine / coastal water typically spans:
        # Hue: 75 to 140 (cyan to deep ocean blue)
        # Low saturation / grey water: Saturation 10-60 with moderate Value
        lower_blue_cyan = np.array([75, 25, 30])
        upper_blue_cyan = np.array([140, 255, 255])
        mask1 = cv2.inRange(hsv, lower_blue_cyan, upper_blue_cyan)

        # Murky / deep water / reflection areas (often muted saturation)
        lower_dark_water = np.array([60, 10, 20])
        upper_dark_water = np.array([150, 90, 190])
        mask2 = cv2.inRange(hsv, lower_dark_water, upper_dark_water)

        combined_mask = cv2.bitwise_or(mask1, mask2)

        # Morphological operations to bridge small water ripples and fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Smooth boundary
        blurred = cv2.GaussianBlur(opened_mask, (11, 11), 0)
        _, final_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

        white_pixels = np.count_nonzero(final_mask)
        coverage_pct = round((white_pixels / (h * w)) * 100.0, 2)

        return final_mask, coverage_pct

    def is_box_on_water(self, box: Tuple[float, float, float, float], water_mask: np.ndarray, overlap_threshold: float = 0.35) -> bool:
        """
        Checks if a bounding box (x1, y1, x2, y2) has sufficient overlap with the water mask.
        """
        h, w = water_mask.shape[:2]
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(w, int(box[2]))
        y2 = min(h, int(box[3]))

        if x2 <= x1 or y2 <= y1:
            return False

        box_region = water_mask[y1:y2, x1:x2]
        water_in_box = np.count_nonzero(box_region)
        total_in_box = (x2 - x1) * (y2 - y1)

        ratio = water_in_box / total_in_box
        return bool(ratio >= overlap_threshold)
