import cv2
import numpy as np
import base64
from typing import List, Dict, Any, Tuple

# Aesthetic color palette matching ocean theme: (B, G, R)
CLASS_COLORS = {
    "plastic_bottle": (235, 140, 52),       # Ocean Amber / Coral (RGB: 52, 140, 235)
    "plastic_bag": (220, 20, 60),          # Crimson (RGB: 60, 20, 220)
    "food_wrapper": (50, 205, 50),         # Lime green (RGB: 50, 205, 50)
    "plastic_container": (255, 191, 0),    # Deep Sky Gold (RGB: 0, 191, 255)
    "fishing_related_plastic": (180, 105, 255), # Neon Purple/Pink
    "metal_can": (0, 215, 255),            # Bright Gold / Yellow
    "glass_bottle": (0, 220, 255),         # Cyan / Aqua glass
    "organic_waste": (34, 139, 34),        # Forest Green / Earth
    "other_plastic_waste": (0, 165, 255),  # Bright Cyan/Orange
    "other_metal_waste": (192, 192, 192),  # Steel grey
    "paper_cardboard": (140, 180, 210),    # Kraft / cardboard
    "other_waste": (160, 160, 160)         # Neutral grey
}

CATEGORY_COLORS = {
    "Plastic Waste": (235, 140, 52),
    "Metal Waste": (0, 215, 255),
    "Glass Waste": (0, 220, 255),
    "Organic Waste": (34, 139, 34),
    "Paper Waste": (255, 191, 0),
    "Other Waste": (160, 160, 160)
}

DEFAULT_COLOR = (0, 200, 255)

def draw_styled_box(
    img: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    color: Tuple[int, int, int]
) -> np.ndarray:
    """
    Draws modern anti-aliased bounding boxes with translucent tag backgrounds and crisp labels.
    """
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]

    # Draw primary box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    # Accent corners for a high-tech HUD aesthetic
    corner_length = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
    cv2.line(img, (x1, y1), (x1 + corner_length, y1), color, 3, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_length), color, 3, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - corner_length, y1), color, 3, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_length), color, 3, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + corner_length, y2), color, 3, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_length), color, 3, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - corner_length, y2), color, 3, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_length), color, 3, cv2.LINE_AA)

    # Label text
    text = f"{label} {confidence:.1%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # Label background position
    tag_y1 = max(0, y1 - text_h - 8)
    tag_y2 = y1
    tag_x1 = x1
    tag_x2 = min(w, x1 + text_w + 12)

    # Draw colored header tag
    cv2.rectangle(img, (tag_x1, tag_y1), (tag_x2, tag_y2), color, -1)

    # Contrast text: dark on light, white on dark
    brightness = (color[0] * 0.114 + color[1] * 0.587 + color[2] * 0.299)
    text_color = (15, 23, 42) if brightness > 140 else (255, 255, 255)

    cv2.putText(
        img,
        text,
        (tag_x1 + 6, tag_y2 - 5),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )
    return img

def encode_image_to_base64(img_bgr: np.ndarray, format: str = ".jpg") -> str:
    """Encodes an OpenCV image to base64 string for immediate JSON transmission."""
    success, buffer = cv2.imencode(format, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise ValueError("Could not encode image to base64")
    return base64.b64encode(buffer).decode("utf-8")

def overlay_water_mask(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Applies a semi-transparent cyan tint over the detected water region."""
    overlay = image_bgr.copy()
    overlay[mask > 0] = [210, 180, 0] # Cyan-ish blue overlay in BGR
    cv2.addWeighted(overlay, alpha, image_bgr, 1 - alpha, 0, image_bgr)
    return image_bgr
