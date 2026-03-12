import time
import threading
import tkinter as tk
import cv2
import mss
import numpy as np
from tkinter import messagebox
from typing import Any, Dict

from loguru import logger

from action.controller import SystemController
from core.memory import AgentMemory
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
        
        retry_config = self.config.get("retry", {})
        self.wait_duration = retry_config.get("wait_duration", 3.0)
        
        hitl_config = self.config.get("hitl", {})
        self.hitl_enabled = hitl_config.get("enabled", True)
        
        self.memory = AgentMemory(config_path)
        self.screen_observer = ScreenObserver()
        self.text_detector = TextDetector(config_path)
        self.ui_annotator = UIAnnotator(config_path)
        self.vlm_client = VLMClient(config_path)
        self.system_controller = SystemController(config_path)
        
        self.tk_root = None
        if self.hitl_enabled:
            self.tk_root = tk.Tk()
            self.tk_root.withdraw()

        self.video_writer = None
        self.video_path = self.config.get("system", {}).get("video_dir", "data/videos/") + \
            f"agent_run_{time.strftime('%Y-%m-%d_%H-%M')}.mp4"
        self.recording_thread = None
        self.stop_recording = threading.Event()
        self.recording_fps = 10
        
        logger.info(f"UIAgent initialized (max_steps={self.max_steps}, step_pause={self.step_pause}s, hitl_enabled={self.hitl_enabled})")

    def _recording_worker(self):
        """Background thread worker for continuous screen recording at 10 FPS."""

        try:
            frame_interval = 1.0 / self.recording_fps
            logger.info(f"Recording thread started at {self.recording_fps} FPS")
            
            with mss.mss() as sct:
                monitor_index = self.config.get("perception", {}).get("monitor_index", 1)
                monitor = sct.monitors[monitor_index]
                
                while not self.stop_recording.is_set():
                    start_time = time.time()
                    
                    raw = sct.grab(monitor)
                    bgra = np.array(raw)
                    frame_bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                    
                    if self.video_writer is not None:
                        self.video_writer.write(frame_bgr)
                    
                    elapsed = time.time() - start_time
                    sleep_time = max(0, frame_interval - elapsed)
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    
        except Exception as e:
            logger.error(f"Recording thread error: {e}")

    def run(self, user_goal: str):
        """Execute the agent loop to achieve the user goal."""

        logger.info(f"Starting agent with goal: {user_goal}")
        try:
            screenshot = self.screen_observer.capture_screen()
            height, width = screenshot.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(self.video_path, fourcc, self.recording_fps, (width, height))
            logger.info(f"Video writer initialized: {self.video_path} at {self.recording_fps} FPS")
            
            self.recording_thread = threading.Thread(target=self._recording_worker, daemon=True)
            self.recording_thread.start()
            logger.info("Background recording thread started")
            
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
                
                recent_history = self.memory.get_recent_history()
                
                action = self.vlm_client.get_next_action(som_image, id_mapping, user_goal, recent_history)
                logger.info(f"VLM Decision: {action.action} | Thought: {action.thought}")

                if self.hitl_enabled and action.requires_human_approval:
                    if not self._request_human_approval(step, action, id_mapping):
                        continue

                if action.action == "done":
                    self.memory.log_action(step, "done", status="success")
                    logger.success(f"Goal completed: {user_goal}")
                    break
                
                elif action.action == "fail":
                    self.memory.log_action(step, "fail", status="failed")
                    logger.error(f"VLM cannot determine next step: {action.thought}")
                    break
                
                elif action.action == "click":
                    if action.target_id is None:
                        self.memory.log_error(step, "Click action missing target_id")
                        logger.error("Click action missing target_id")
                        continue
                    
                    if action.target_id not in id_mapping:
                        error_msg = f"Error: ID {action.target_id} does not exist in the current screenshot. Available IDs: {list(id_mapping.keys())}. Please choose another valid ID."
                        self.memory.log_error(step, error_msg, target_id=action.target_id)
                        logger.warning(error_msg)
                        continue
                    
                    if self._execute_click(action, id_mapping):
                        self.memory.log_action(step, "click", target_id=action.target_id, status="success")
                    else:
                        self.memory.log_error(step, "Click execution failed", target_id=action.target_id)
                        break
                
                elif action.action == "type":
                    if self._execute_type(action, id_mapping):
                        self.memory.log_action(step, "type", text=action.text_to_type, status="success")
                    else:
                        self.memory.log_error(step, "Type action missing text_to_type")
                        break

                elif action.action == "press_key":
                    if not action.key_name:
                        self.memory.log_error(step, "Press key action missing key_name")
                        logger.error("Press key action missing key_name")
                        continue
                    
                    self.system_controller.press_key(action.key_name)
                    self.memory.log_action(step, "press_key", text=action.key_name, status="success")
                    logger.info(f"Pressed key: {action.key_name}")
                
                elif action.action == "scroll_down":
                    self.system_controller.scroll(5)
                    self.memory.log_action(step, "scroll_down", status="success")
                    logger.info("Executed scroll down")
                
                elif action.action == "scroll_up":
                    self.system_controller.scroll(-5)
                    self.memory.log_action(step, "scroll_up", status="success")
                    logger.info("Executed scroll up")
                
                elif action.action == "wait":
                    logger.info(f"Waiting for {self.wait_duration}s for interface to respond...")
                    self.memory.log_action(step, "wait", status="success")
                    time.sleep(self.wait_duration)
                    continue
                
                elif action.action == "double_click":
                    if action.target_id is None:
                        self.memory.log_error(step, "Double-click action missing target_id")
                        logger.error("Double-click action missing target_id")
                        continue
                    
                    if action.target_id not in id_mapping:
                        error_msg = f"Error: ID {action.target_id} does not exist in the current screenshot. Available IDs: {list(id_mapping.keys())}. Please choose another valid ID."
                        self.memory.log_error(step, error_msg, target_id=action.target_id)
                        logger.warning(error_msg)
                        continue
                    
                    if self._execute_double_click(action, id_mapping):
                        self.memory.log_action(step, "double_click", target_id=action.target_id, status="success")
                    else:
                        self.memory.log_error(step, "Double-click execution failed", target_id=action.target_id)
                        break
                
                elif action.action == "right_click":
                    if action.target_id is None:
                        self.memory.log_error(step, "Right-click action missing target_id")
                        logger.error("Right-click action missing target_id")
                        continue
                    
                    if action.target_id not in id_mapping:
                        error_msg = f"Error: ID {action.target_id} does not exist in the current screenshot. Available IDs: {list(id_mapping.keys())}. Please choose another valid ID."
                        self.memory.log_error(step, error_msg, target_id=action.target_id)
                        logger.warning(error_msg)
                        continue
                    
                    if self._execute_right_click(action, id_mapping):
                        self.memory.log_action(step, "right_click", target_id=action.target_id, status="success")
                    else:
                        self.memory.log_error(step, "Right-click execution failed", target_id=action.target_id)
                        break
                
                else:
                    self.memory.log_error(step, f"Unknown action: {action.action}")
                    logger.warning(f"Unknown action: {action.action}")
                
                logger.debug("Waiting for screen stability...")
                self.screen_observer.wait_for_stability()
            else:
                logger.warning(f"Reached max steps ({self.max_steps}) without completion")
        except Exception as e:
            logger.exception(f"Unexpected error during agent run: {e}")
        finally:
            logger.info("Stopping recording thread...")
            self.stop_recording.set()
            if self.recording_thread is not None:
                self.recording_thread.join(timeout=2.0)
                logger.info("Recording thread stopped")
            
            if self.video_writer is not None:
                self.video_writer.release()
                logger.info(f"Video recording saved to {self.video_path}")
            
            self.screen_observer.close()
            if self.tk_root:
                self.tk_root.destroy()

    def _format_id_mapping(self, id_mapping: Dict[int, Dict[str, Any]]) -> str:
        """Format ID mapping into readable text."""

        if not id_mapping:
            return "No UI elements detected."
        
        elements = []
        for element_id, data in sorted(id_mapping.items()):
            text = data.get("text", "")
            elements.append(f'ID {element_id}: "{text}"')
        
        return " | ".join(elements)

    def _request_human_approval(self, step: int, action, id_mapping: Dict[int, Dict[str, Any]]) -> bool:
        """Request human approval for sensitive actions via blocking dialog."""
        
        action_details = f"Action: {action.action.upper()}"
        
        if action.target_id is not None and action.target_id in id_mapping:
            target_text = id_mapping[action.target_id].get("text", "")
            action_details += f"\nTarget: ID {action.target_id} - \"{target_text}\""
        
        if action.text_to_type:
            action_details += f"\nText to type: \"{action.text_to_type}\""
        
        if action.key_name:
            action_details += f"\nKey to press: \"{action.key_name}\""
        
        action_details += f"\n\nReasoning: {action.thought}"
        
        message = f"HUMAN APPROVAL REQUIRED \n\nThe AI wants to perform a potentially sensitive action:\n\n{action_details}\n\nDo you approve this action?"
        
        logger.warning(f"Requesting human approval for: {action.action}")
        
        approved = messagebox.askyesno("Human-in-the-Loop Approval", message, icon='warning')
        
        if approved:
            logger.info("Human approved the action")
            return True
        else:
            rejection_msg = f"Human rejected action '{action.action}' on target_id={action.target_id}. Reason: User deemed the action too risky. Re-observe the screen and find a safer alternative, or return 'fail' if no further progress is possible."
            self.memory.log_error(step, rejection_msg)
            logger.warning(f"Human rejected the action: {action.action}")
            return False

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

    def _execute_type(self, action, id_mapping: Dict[int, Dict[str, Any]]) -> bool:
        """Execute smart-type action with safety checks."""

        if not action.text_to_type:
            logger.error("Type action missing text_to_type")
            return False
        
        if action.target_id is not None:
            if action.target_id in id_mapping:
                center = id_mapping[action.target_id]["center"]
                cx, cy = center
                self.system_controller.click_at(cx, cy)
                logger.info(f"Focused on ID {action.target_id} before typing")
                time.sleep(0.5)
            else:
                logger.error(f"Invalid target_id for typing: {action.target_id} not in {list(id_mapping.keys())}")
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
