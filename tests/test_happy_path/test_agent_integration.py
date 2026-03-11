import os
import sys
from pathlib import Path

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.agent import UIAgent


class TestUIAgentIntegration:
    """Integration tests for UIAgent."""

    def test_agent_initialization(self):
        """Test that agent initializes all modules correctly."""
        agent = UIAgent()
        
        assert agent.screen_observer is not None
        assert agent.text_detector is not None
        assert agent.ui_annotator is not None
        assert agent.vlm_client is not None
        assert agent.system_controller is not None
        assert agent.max_steps > 0
        assert agent.step_pause > 0

    def test_format_id_mapping(self):
        """Test ID mapping formatting."""
        agent = UIAgent()
        
        id_mapping = {
            1: {"text": "OK", "center": (150, 200)},
            2: {"text": "Cancel", "center": (250, 200)}
        }
        
        result = agent._format_id_mapping(id_mapping)
        
        assert "ID 1:" in result
        assert "OK" in result
        assert "ID 2:" in result
        assert "Cancel" in result

    def test_format_id_mapping_empty(self):
        """Test ID mapping formatting with empty input."""
        agent = UIAgent()
        
        result = agent._format_id_mapping({})
        
        assert result == "No UI elements detected."


@pytest.mark.skipif(
    os.environ.get("RUN_VISUAL_TESTS") != "1",
    reason="Set RUN_VISUAL_TESTS=1 to run visual integration tests.",
)
class TestUIAgentVisual:
    """Visual integration tests that capture real screenshots."""

    def test_agent_perception_pipeline(self):
        """Test the perception pipeline (screenshot -> OCR -> annotation)."""
        agent = UIAgent()
        
        screenshot = agent.screen_observer.capture_screen()
        assert screenshot is not None
        assert screenshot.shape[0] > 0
        assert screenshot.shape[1] > 0
        
        text_elements = agent.text_detector.detect_text(screenshot)
        print(f"\nDetected {len(text_elements)} text elements")
        
        if text_elements:
            som_image, id_mapping = agent.ui_annotator.annotate_image(screenshot, text_elements)
            
            assert som_image is not None
            assert len(id_mapping) == len(text_elements)
            
            cv2.imwrite("data/screenshots/test_perception_pipeline.png", som_image)
            print(f"Saved annotated image with {len(id_mapping)} elements")


@pytest.mark.skipif(
    os.environ.get("RUN_API_TESTS") != "1",
    reason="Set RUN_API_TESTS=1 to run tests that call external APIs.",
)
@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY environment variable not set.",
)
class TestUIAgentFullPipeline:
    """Full pipeline tests with VLM integration."""

    def test_agent_single_step(self):
        """Test a single step of the agent loop."""
        agent = UIAgent()
        agent.max_steps = 1
        
        user_goal = "Describe what you see on the screen"
        
        screenshot = agent.screen_observer.capture_screen()
        text_elements = agent.text_detector.detect_text(screenshot)
        
        if not text_elements:
            pytest.skip("No text elements detected in current screen")
        
        som_image, id_mapping = agent.ui_annotator.annotate_image(screenshot, text_elements)
        action = agent.vlm_client.get_next_action(som_image, id_mapping, user_goal)
        
        print(f"\nVLM Response:")
        print(f"  Thought: {action.thought}")
        print(f"  Action: {action.action}")
        print(f"  Target ID: {action.target_id}")
        
        assert action.thought is not None
        assert action.action in ["click", "type", "scroll_up", "scroll_down", "double_click", "right_click", "done", "fail"]
