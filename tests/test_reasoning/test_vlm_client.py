import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from dotenv import load_dotenv

# Load environment variables before tests run
load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from reasoning.vlm_client import AgentAction, VLMClient


class TestAgentActionSchema:
    """Test Pydantic schema validation."""

    def test_agent_action_click(self):
        """Test valid click action."""
        action = AgentAction(
            thought="Need to click the login button",
            action="click",
            target_id=1
        )
        
        assert action.thought == "Need to click the login button"
        assert action.action == "click"
        assert action.target_id == 1
        assert action.text_to_type is None

    def test_agent_action_type(self):
        """Test valid type action."""
        action = AgentAction(
            thought="Need to enter username",
            action="type",
            text_to_type="testuser"
        )
        
        assert action.action == "type"
        assert action.text_to_type == "testuser"
        assert action.target_id is None

    def test_agent_action_done(self):
        """Test done action."""
        action = AgentAction(
            thought="Task completed successfully",
            action="done"
        )
        
        assert action.action == "done"
        assert action.target_id is None
        assert action.text_to_type is None

    def test_agent_action_from_json(self):
        """Test parsing from JSON string."""
        json_str = '{"thought": "Click login", "action": "click", "target_id": 5}'
        action = AgentAction.model_validate_json(json_str)
        
        assert action.thought == "Click login"
        assert action.action == "click"
        assert action.target_id == 5


class TestVLMClientBasic:
    """Basic tests for VLM client functionality without API calls."""

    def test_format_ocr_mapping_empty(self):
        """Test OCR mapping formatting with empty input."""
        if not os.getenv("GEMINI_API_KEY"):
            pytest.skip("GEMINI_API_KEY not set in environment")
        
        client = VLMClient()
        result = client._format_ocr_mapping({})
        assert "No UI elements detected" in result

    def test_format_ocr_mapping_single(self):
        """Test OCR mapping formatting with single element."""
        if not os.getenv("GEMINI_API_KEY"):
            pytest.skip("GEMINI_API_KEY not set in environment")
        
        client = VLMClient()
        mapping = {1: {"text": "Login", "center": (100, 200)}}
        result = client._format_ocr_mapping(mapping)
        
        assert 'ID 1: "Login"' in result

    def test_format_ocr_mapping_multiple(self):
        """Test OCR mapping formatting with multiple elements."""
        if not os.getenv("GEMINI_API_KEY"):
            pytest.skip("GEMINI_API_KEY not set in environment")
        
        client = VLMClient()
        mapping = {
            1: {"text": "Login", "center": (100, 200)},
            2: {"text": "Cancel", "center": (200, 200)}
        }
        result = client._format_ocr_mapping(mapping)
        
        assert 'ID 1: "Login"' in result
        assert 'ID 2: "Cancel"' in result
        assert "|" in result


@pytest.mark.skipif(
    os.environ.get("RUN_API_TESTS") != "1",
    reason="Set RUN_API_TESTS=1 to run tests that call external APIs.",
)
@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY environment variable not set.",
)
def test_vlm_client_with_mock_som_image():
    """Test VLM client with mock SoM image."""
    print("\\n" + "="*60)
    print("Testing VLM Client with Mock SoM Image")
    print("="*60 + "\\n")
    
    mock_ocr_mapping = {
        1: {"text": "OK", "center": (150, 200)},
        2: {"text": "Cancel", "center": (250, 200)}
    }
    
    test_image = np.ones((400, 500, 3), dtype=np.uint8) * 255
    cv2.rectangle(test_image, (100, 180), (200, 220), (0, 255, 0), 2)
    cv2.putText(test_image, "1", (110, 210), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(test_image, "OK", (130, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    cv2.rectangle(test_image, (200, 180), (300, 220), (0, 255, 0), 2)
    cv2.putText(test_image, "2", (210, 210), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(test_image, "Cancel", (240, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    user_goal = "Click the OK button"
    
    print(f"User Goal: {user_goal}")
    print(f"OCR Mapping: {mock_ocr_mapping}\\n")
    
    client = VLMClient()
    result = client.get_next_action(test_image, mock_ocr_mapping, user_goal)
    
    print("VLM Response:")
    print("-" * 60)
    print(f"Thought: {result.thought}")
    print(f"Action: {result.action}")
    print(f"Target ID: {result.target_id}")
    print(f"Text to Type: {result.text_to_type}")
    print("-" * 60 + "\\n")
    
    assert isinstance(result, AgentAction)
    assert result.action in ["click", "type", "scroll_up", "scroll_down", "double_click", "right_click", "done", "fail"]
    assert result.thought is not None
    assert len(result.thought) > 0


if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY environment variable not set.")
        print("Please set it in your .env file.")
        sys.exit(1)
    
    print("="*60)
    print("VLM Client Test Suite")
    print("="*60 + "\\n")
    
    print("Testing Pydantic Schema...")
    action = AgentAction(
        thought="Need to click login",
        action="click",
        target_id=1
    )
    print(f"✓ AgentAction created: {action.model_dump()}\\n")
    
    print("Testing VLMClient initialization...")
    client = VLMClient()
    print("✓ VLMClient initialized\\n")
    
    print("Testing OCR formatting...")
    mapping = {1: {"text": "OK", "center": (100, 200)}}
    formatted = client._format_ocr_mapping(mapping)
    print(f"Formatted: {formatted}\\n")
    
    if os.environ.get("RUN_API_TESTS") == "1":
        print("Running API test...\\n")
        test_image = np.ones((400, 500, 3), dtype=np.uint8) * 255
        cv2.rectangle(test_image, (100, 180), (200, 220), (0, 255, 0), 2)
        cv2.putText(test_image, "1: OK", (110, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        result = client.get_next_action(
            test_image,
            {1: {"text": "OK", "center": (150, 200)}},
            "Click the OK button"
        )
        
        print("API Response:")
        print(f"  Thought: {result.thought}")
        print(f"  Action: {result.action}")
        print(f"  Target ID: {result.target_id}")
        print(f"  Text: {result.text_to_type}")
    
    print("\\n" + "="*60)
    print("Tests completed successfully!")
    print("="*60)
