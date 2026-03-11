import time
from typing import Any, Dict

from loguru import logger

from action.controller import SystemController
from perception.screen_reader import ScreenObserver
from perception.som_annotator import UIAnnotator
from perception.ui_detector import TextDetector
from reasoning.vlm_client import VLMClient
from utils.utils import ConfigLoader


class UIAgent:
    """UI Automation Agent orchestrator."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = ConfigLoader.load_config(config_path)
        
        agent_config = self.config.get("agent", {})
        self.max_steps = agent_config.get("max_steps", 15)
        self.step_pause = agent_config.get("step_pause", 2.0)
        
        self.screen_observer = ScreenObserver()
        self.text_detector = TextDetector(config_path)
        self.ui_annotator = UIAnnotator(config_path)
        self.vlm_client = VLMClient(config_path)
        self.system_controller = SystemController(config_path)
        
        logger.info(f"UIAgent initialized (max_steps={self.max_steps}, step_pause={self.step_pause}s)")

    def run(self, user_goal: str):
        """Execute the agent loop to achieve the user goal."""

        logger.info(f"Starting agent with goal: {user_goal}")
        action_history = []

        for step in range(1, self.max_steps + 1):
            logger.info(f"Step {step}/{self.max_steps}")
            
            screenshot = self.screen_observer.capture_screen()
            logger.debug(f"Captured screenshot: {screenshot.shape}")
            
            text_elements = self.text_detector.detect_text(screenshot)
            logger.debug(f"Detected {len(text_elements)} text elements")
            
            if not text_elements:
                logger.warning("No text elements detected, retrying...")
                time.sleep(self.step_pause)
                continue
            
            som_image, id_mapping = self.ui_annotator.annotate_image(screenshot, text_elements)
            logger.debug(f"Annotated image with {len(id_mapping)} elements")
            
            ocr_text = self._format_id_mapping(id_mapping)
            logger.debug(f"OCR context: {ocr_text}")
            
            action = self.vlm_client.get_next_action(som_image, id_mapping, user_goal, action_history)
            logger.info(f"VLM Decision: {action.action} | Thought: {action.thought}")
            current_action_str = f"Action: {action.action}, Target ID: {action.target_id}, Type Text: {action.text_to_type}"
            action_history.append(current_action_str)

            if action.action == "done":
                logger.success(f"Goal completed: {user_goal}")
                break
            
            elif action.action == "fail":
                logger.error(f"VLM cannot determine next step: {action.thought}")
                break
            
            elif action.action == "click":
                if not self._execute_click(action, id_mapping):
                    logger.error("Click action failed, stopping")
                    break
            
            elif action.action == "type":
                if not self._execute_type(action):
                    logger.error("Type action failed, stopping")
                    break
            
            elif action.action == "scroll_down":
                self.system_controller.scroll(5)
                logger.info("Executed scroll down")
            
            elif action.action == "scroll_up":
                self.system_controller.scroll(-5)
                logger.info("Executed scroll up")
            
            elif action.action == "double_click":
                if not self._execute_double_click(action, id_mapping):
                    logger.error("Double-click action failed, stopping")
                    break
            
            elif action.action == "right_click":
                if not self._execute_right_click(action, id_mapping):
                    logger.error("Right-click action failed, stopping")
                    break
            
            else:
                logger.warning(f"Unknown action: {action.action}")
            
            logger.debug(f"Pausing for {self.step_pause}s")
            time.sleep(self.step_pause)
        else:
            logger.warning(f"Reached max steps ({self.max_steps}) without completion")

    def _format_id_mapping(self, id_mapping: Dict[int, Dict[str, Any]]) -> str:
        """Format ID mapping into readable text."""

        if not id_mapping:
            return "No UI elements detected."
        
        elements = []
        for element_id, data in sorted(id_mapping.items()):
            text = data.get("text", "")
            elements.append(f'ID {element_id}: "{text}"')
        
        return " | ".join(elements)

    def _execute_click(self, action, id_mapping: Dict[int, Dict[str, Any]]) -> bool:
        """Execute click action with safety checks."""

        if action.target_id is None:
            logger.error("Click action missing target_id")
            return False
        
        if action.target_id not in id_mapping:
            logger.error(f"Invalid target_id: {action.target_id} not in {list(id_mapping.keys())}")
            return False
        
        center = id_mapping[action.target_id]["center"]
        cx, cy = center
        
        self.system_controller.click_at(cx, cy)
        logger.info(f"Clicked at ({cx}, {cy}) - ID {action.target_id}: {id_mapping[action.target_id]['text']}")
        return True

    def _execute_type(self, action) -> bool:
        """Execute type action with safety checks."""

        if not action.text_to_type:
            logger.error("Type action missing text_to_type")
            return False
        
        self.system_controller.type_text(action.text_to_type)
        logger.info(f"Typed: {action.text_to_type}")
        return True

    def _execute_double_click(self, action, id_mapping: Dict[int, Dict[str, Any]]) -> bool:
        """Execute double-click action with safety checks."""

        if action.target_id is None:
            logger.error("Double-click action missing target_id")
            return False
        
        if action.target_id not in id_mapping:
            logger.error(f"Invalid target_id: {action.target_id}")
            return False
        
        center = id_mapping[action.target_id]["center"]
        cx, cy = center
        
        self.system_controller.double_click_at(cx, cy)
        logger.info(f"Double-clicked at ({cx}, {cy}) - ID {action.target_id}")
        return True

    def _execute_right_click(self, action, id_mapping: Dict[int, Dict[str, Any]]) -> bool:
        """Execute right-click action with safety checks."""

        if action.target_id is None:
            logger.error("Right-click action missing target_id")
            return False
        
        if action.target_id not in id_mapping:
            logger.error(f"Invalid target_id: {action.target_id}")
            return False
        
        center = id_mapping[action.target_id]["center"]
        cx, cy = center
        
        self.system_controller.right_click_at(cx, cy)
        logger.info(f"Right-clicked at ({cx}, {cy}) - ID {action.target_id}")
        return True
