import cv2
import numpy as np
from typing import Tuple

def preprocess_cv_image(
    img_bgr: np.ndarray,
    output_size: Tuple[int, int] = (28, 28),
    invert: bool = True
) -> np.ndarray:
    """
    Preprocess an arbitrary BGR image to a normalized 2D float array.

    Steps:
    - Convert to grayscale
    - Gaussian blur (denoising)
    - Adaptive threshold or Otsu binarization
    - Find bounding box of the digit
    - Crop and resize to output_size
    - Pad to keep aspect ratio
    - Normalize to [0, 1]

    Args:
        img_bgr: Input image in BGR format (as read by cv2.imread).
        output_size: Target size (H, W), e.g., (28, 28).
        invert: Whether to invert colors so that digit is white on black.

    Returns:
        processed: float32 array of shape (H, W) with values in [0, 1].
    """
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Gaussian blur to reduce noise
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Binarization (you can switch to adaptive threshold if needed)
    # _, thresh = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    if invert:
        # Ensure the digit is white (255) and background is black (0)
        thresh = 255 - thresh

    # 4. Find the bounding box of the non-zero pixels
    coords = cv2.findNonZero(thresh)
    if coords is None:
        # If nothing is found, return a blank image
        return np.zeros(output_size, dtype=np.float32)

    x, y, w, h = cv2.boundingRect(coords)

    # 5. Crop the image around the digit
    digit_roi = thresh[y:y + h, x:x + w]

    # 6. Resize while keeping aspect ratio
    target_h, target_w = output_size
    # Compute scaling factor
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    digit_resized = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 7. Create a blank canvas and paste the resized digit in the center
    canvas = np.zeros(output_size, dtype=np.uint8)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = digit_resized

    # 8. Normalize to [0, 1]
    canvas = canvas.astype(np.float32) / 255.0

    return canvas


