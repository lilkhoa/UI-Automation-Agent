import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from perception.ui_detector import TextDetector


class TestTextDetectorNormalization:
    """Unit tests for coordinate computation and confidence filtering without GPU."""

    @patch("perception.ui_detector.easyocr.Reader")
    def test_calculate_center_from_bbox(self, mock_reader_class):
        mock_reader_class.return_value = MagicMock()
        detector = TextDetector()
        
        bbox = [[10, 20], [110, 20], [110, 50], [10, 50]]
        center = detector._calculate_center(bbox)
        
        expected_x = (10 + 110 + 110 + 10) // 4
        expected_y = (20 + 20 + 50 + 50) // 4
        
        assert center == (expected_x, expected_y)
        assert center == (60, 35)

    @patch("perception.ui_detector.easyocr.Reader")
    def test_confidence_threshold_filtering(self, mock_reader_class):
        mock_reader_instance = MagicMock()
        mock_reader_class.return_value = mock_reader_instance
        
        mock_reader_instance.readtext.return_value = [
            ([[10, 20], [110, 20], [110, 50], [10, 50]], "Login", 0.95),
            ([[200, 30], [280, 30], [280, 60], [200, 60]], "Submit", 0.85),
            ([[50, 100], [150, 100], [150, 130], [50, 130]], "NoiseText", 0.25),
            ([[300, 150], [400, 150], [400, 180], [300, 180]], "Cancel", 0.55),
        ]
        
        detector = TextDetector()
        dummy_image = np.zeros((200, 400, 3), dtype=np.uint8)
        results = detector.detect_text(dummy_image)
        
        assert len(results) == 3
        detected_texts = [r["text"] for r in results]
        assert "Login" in detected_texts
        assert "Submit" in detected_texts
        assert "Cancel" in detected_texts
        assert "NoiseText" not in detected_texts

    @patch("perception.ui_detector.easyocr.Reader")
    def test_normalized_output_structure(self, mock_reader_class):
        mock_reader_instance = MagicMock()
        mock_reader_class.return_value = mock_reader_instance
        
        mock_reader_instance.readtext.return_value = [
            ([[100, 200], [300, 200], [300, 250], [100, 250]], "Test", 0.90),
        ]
        
        detector = TextDetector()
        dummy_image = np.zeros((400, 500, 3), dtype=np.uint8)
        results = detector.detect_text(dummy_image)
        
        assert len(results) == 1
        result = results[0]
        
        assert "text" in result
        assert "center" in result
        assert "bbox" in result
        assert "confidence" in result
        
        assert result["text"] == "Test"
        assert isinstance(result["center"], tuple)
        assert len(result["center"]) == 2
        assert result["center"] == (200, 225)
        assert result["confidence"] == 0.90


@pytest.mark.skipif(
    os.environ.get("RUN_VISUAL_TESTS") != "1",
    reason="Set RUN_VISUAL_TESTS=1 to run visual OCR tests on real screenshots.",
)
def test_text_detector_on_real_screenshot():
    """Visual test: process a real screenshot and print OCR results."""
    screenshots_dir = Path(__file__).resolve().parents[2] / "data" / "screenshots"
    
    if not screenshots_dir.exists() or not any(screenshots_dir.glob("*.png")):
        pytest.skip(f"No screenshots found in {screenshots_dir}")
    
    screenshot_files = list(screenshots_dir.glob("*.png"))
    test_image_path = screenshot_files[0]
    
    print(f"\n{'='*60}")
    print(f"Processing screenshot: {test_image_path.name}")
    print(f"{'='*60}\n")
    
    image_bgr = cv2.imread(str(test_image_path))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    detector = TextDetector()
    results = detector.detect_text(image_rgb)
    
    print(f"Detected {len(results)} text regions:\n")
    for i, detection in enumerate(results, 1):
        print(f"{i}. Text: '{detection['text']}'")
        print(f"   Center: {detection['center']}")
        print(f"   Confidence: {detection['confidence']:.2f}")
        print()
    
    assert isinstance(results, list)
    for detection in results:
        assert "text" in detection
        assert "center" in detection
        assert "bbox" in detection
        assert "confidence" in detection


if __name__ == "__main__":
    import sys
    
    screenshots_dir = Path(__file__).resolve().parents[2] / "data" / "screenshots"
    if not screenshots_dir.exists() or not any(screenshots_dir.glob("*.png")):
        print(f"No screenshots found in {screenshots_dir}")
        print("Please run the screen reader test first to capture screenshots.")
        sys.exit(1)
    
    screenshot_files = list(screenshots_dir.glob("*.png"))
    test_image_path = screenshot_files[0]
    
    print(f"\n{'='*60}")
    print(f"Loading screenshot: {test_image_path.name}")
    print(f"{'='*60}\n")
    
    image_bgr = cv2.imread(str(test_image_path))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    print("Initializing TextDetector...")
    detector = TextDetector()
    
    print("Running OCR detection...\n")
    results = detector.detect_text(image_rgb)
    
    print(f"{'='*60}")
    print(f"Detected {len(results)} text regions:")
    print(f"{'='*60}\n")
    
    for i, detection in enumerate(results, 1):
        print(f"{i}. Text: '{detection['text']}'")
        print(f"   Center: {detection['center']}")
        print(f"   Confidence: {detection['confidence']:.2f}")
        print(f"   BBox: {detection['bbox']}")
        print()
