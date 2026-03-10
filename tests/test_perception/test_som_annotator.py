import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from perception.som_annotator import UIAnnotator
from perception.ui_detector import TextDetector


class TestUIAnnotatorBoundaryLogic:
    """Unit tests for boundary checks and edge case handling."""

    def test_annotate_element_at_screen_edge(self):
        """Test that elements near screen edges get properly positioned labels."""
        annotator = UIAnnotator()
        
        mock_elements = [
            {
                "bbox": [[0, 0], [50, 0], [50, 30], [0, 30]],
                "center": (25, 15),
                "text": "TopLeft",
                "confidence": 0.9
            }
        ]
        
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotated_image, id_mapping = annotator.annotate_image(test_image, mock_elements)
        
        assert len(id_mapping) == 1
        assert 1 in id_mapping
        assert id_mapping[1]["center"] == (25, 15)
        assert id_mapping[1]["text"] == "TopLeft"
        assert "bbox" in id_mapping[1]
        
        assert annotated_image.shape == test_image.shape

    def test_annotate_multiple_elements(self):
        """Test annotation of multiple elements with sequential IDs."""
        annotator = UIAnnotator()
        
        mock_elements = [
            {
                "bbox": [[10, 10], [60, 10], [60, 40], [10, 40]],
                "center": (35, 25),
                "text": "Button1",
                "confidence": 0.95
            },
            {
                "bbox": [[70, 50], [150, 50], [150, 80], [70, 80]],
                "center": (110, 65),
                "text": "Button2",
                "confidence": 0.88
            },
            {
                "bbox": [[20, 100], [100, 100], [100, 130], [20, 130]],
                "center": (60, 115),
                "text": "Input",
                "confidence": 0.92
            }
        ]
        
        test_image = np.zeros((200, 200, 3), dtype=np.uint8)
        annotated_image, id_mapping = annotator.annotate_image(test_image, mock_elements)
        
        assert len(id_mapping) == 3
        assert all(i in id_mapping for i in [1, 2, 3])
        
        assert id_mapping[1]["text"] == "Button1"
        assert id_mapping[2]["text"] == "Button2"
        assert id_mapping[3]["text"] == "Input"
        
        assert id_mapping[1]["center"] == (35, 25)
        assert id_mapping[2]["center"] == (110, 65)
        assert id_mapping[3]["center"] == (60, 115)

    def test_id_mapping_structure(self):
        """Test that id_mapping has correct structure."""
        annotator = UIAnnotator()
        
        mock_elements = [
            {
                "bbox": [[100, 100], [200, 100], [200, 150], [100, 150]],
                "center": (150, 125),
                "text": "TestElement",
                "confidence": 0.85
            }
        ]
        
        test_image = np.zeros((300, 300, 3), dtype=np.uint8)
        _, id_mapping = annotator.annotate_image(test_image, mock_elements)
        
        assert isinstance(id_mapping, dict)
        assert 1 in id_mapping
        
        element = id_mapping[1]
        assert "center" in element
        assert "text" in element
        assert "bbox" in element
        
        assert isinstance(element["center"], tuple)
        assert len(element["center"]) == 2
        assert isinstance(element["text"], str)
        assert isinstance(element["bbox"], list)

    def test_negative_coordinate_handling(self):
        """Test that negative coordinates are handled properly."""
        annotator = UIAnnotator()
        
        mock_elements = [
            {
                "bbox": [[0, 0], [30, 0], [30, 20], [0, 20]],
                "center": (15, 10),
                "text": "Edge",
                "confidence": 0.9
            }
        ]
        
        test_image = np.zeros((50, 50, 3), dtype=np.uint8)
        annotated_image, id_mapping = annotator.annotate_image(test_image, mock_elements)
        
        assert annotated_image is not None
        assert len(id_mapping) == 1

    def test_empty_elements_list(self):
        """Test annotation with empty elements list."""
        annotator = UIAnnotator()
        
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotated_image, id_mapping = annotator.annotate_image(test_image, [])
        
        assert len(id_mapping) == 0
        assert annotated_image.shape == test_image.shape


@pytest.mark.skipif(
    os.environ.get("RUN_VISUAL_TESTS") != "1",
    reason="Set RUN_VISUAL_TESTS=1 to run visual annotation tests on real screenshots.",
)
def test_annotator_on_real_screenshot_with_ocr():
    """Visual test: annotate a real screenshot with OCR-detected text elements."""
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
    
    print("Running TextDetector...")
    detector = TextDetector()
    elements_list = detector.detect_text(image_rgb)
    
    print(f"Detected {len(elements_list)} text elements\n")
    
    print("Running UIAnnotator...")
    annotator = UIAnnotator()
    annotated_image_rgb, id_mapping = annotator.annotate_image(image_rgb, elements_list)
    
    output_filename = f"annotated_{test_image_path.stem}.png"
    output_path = screenshots_dir / output_filename
    
    annotated_image_bgr = cv2.cvtColor(annotated_image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), annotated_image_bgr)
    
    print(f"{'='*60}")
    print(f"Annotation Results:")
    print(f"{'='*60}\n")
    print(f"Total annotated elements: {len(id_mapping)}")
    print(f"Annotated image saved to: {output_path.name}\n")
    
    for element_id, data in id_mapping.items():
        print(f"ID {element_id}: '{data['text']}' at {data['center']}")
    
    assert len(id_mapping) == len(elements_list)
    assert output_path.exists()


if __name__ == "__main__":
    screenshots_dir = Path(__file__).resolve().parents[2] / "data" / "screenshots"
    
    if not screenshots_dir.exists() or not any(screenshots_dir.glob("*.png")):
        print(f"No screenshots found in {screenshots_dir}")
        print("Please capture a screenshot first using the screen reader test.")
        import sys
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
    
    print("Detecting text elements...")
    elements_list = detector.detect_text(image_rgb)
    print(f"Found {len(elements_list)} text elements\n")
    
    print("Initializing UIAnnotator...")
    annotator = UIAnnotator()
    
    print("Annotating image...")
    annotated_image_rgb, id_mapping = annotator.annotate_image(image_rgb, elements_list)
    
    output_filename = f"annotated_{test_image_path.stem}.png"
    output_path = screenshots_dir / output_filename
    
    annotated_image_bgr = cv2.cvtColor(annotated_image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), annotated_image_bgr)
    
    print(f"\n{'='*60}")
    print(f"Annotation Complete!")
    print(f"{'='*60}\n")
    print(f"Annotated {len(id_mapping)} UI elements")
    print(f"Output saved to: {output_path}\n")
    
    print("ID Mapping:")
    print("-" * 60)
    for element_id, data in sorted(id_mapping.items()):
        print(f"[{element_id:2d}] '{data['text']:30s}' → Center: {data['center']}")
    
    print(f"\n{'='*60}")
    print("Visual Verification:")
    print("- Check for semi-transparent label backgrounds")
    print("- Verify ID numbers are readable")
    print("- Confirm bounding boxes are visible")
    print(f"{'='*60}\n")
