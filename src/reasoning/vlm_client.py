import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union, List

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from loguru import logger
from PIL import Image
from pydantic import BaseModel, Field

from utils.utils import ConfigLoader


class AgentAction(BaseModel):
    """Structured output schema for agent actions."""
    
    thought: str = Field(
        description="Logical reasoning about the next step to achieve the goal"
    )
    action: str = Field(
        description="One of: click, type, scroll_up, scroll_down, double_click, right_click, press_key, wait, done, fail"
    )
    target_id: Optional[int] = Field(
        default=None,
        description="The ID number of the UI element to interact with (required for click actions)"
    )
    text_to_type: Optional[str] = Field(
        default=None,
        description="The text string to type (required when action is 'type')"
    )
    key_name: Optional[str] = Field(
        default=None,
        description="The name of the key to press, e.g. 'enter', 'esc', 'tab' (required only when action is 'press_key')"
    )
    requires_human_approval: bool = Field(
        default=False,
        description="Set to True if the action is sensitive, destructive, or security-related (e.g., deleting data, sending messages/emails, making payments, posting content, modifying system settings). Set to False for safe actions like scrolling, searching, or clicking to switch tabs. You are operating in a real-world environment - analyze the button context based on OCR text before finalizing any click or type command. If the button text suggests irreversible changes (e.g., 'Submit', 'Delete', 'Send', 'Post', 'Pay', 'Confirm'), you must proactively set this flag to True."
    )


class VLMClient:
    """Client for Vision Language Model using Google Gemini with structured output."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        load_dotenv()
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        self.client = genai.Client(api_key=api_key)
        
        self.config = ConfigLoader.load_config(config_path)
        self.llm_config = self.config.get("llm", {})
        
        self.model_name = self.llm_config.get("model_name", "models/gemini-2.5-flash")
        self.temperature = self.llm_config.get("temperature", 0.0)
        
        retry_config = self.config.get("retry", {})
        self.max_attempts = retry_config.get("max_attempts", 3)
        self.initial_backoff = retry_config.get("initial_backoff", 2.0)
        self.max_backoff = retry_config.get("max_backoff", 16.0)
        
        self.system_prompt = self._load_system_prompt()
        
        logger.info(f"VLMClient initialized with model: {self.model_name}")

    def _load_system_prompt(self) -> str:
        """Load system prompt from configuration file."""
        
        prompt_path = self.llm_config.get("system_prompt_path", "configs/prompts.txt")
        prompt_file = Path(prompt_path)
        
        with open(prompt_file, "r") as f:
            prompt = f.read().strip()
        
        logger.debug(f"Loaded system prompt from {prompt_path}")
        return prompt

    def get_next_action(
        self, 
        image: Union[np.ndarray, str, Path], 
        ocr_mapping: Dict[int, Dict[str, Any]], 
        user_goal: str,
        history: List[str] = None
    ) -> AgentAction:
        """Generate next action using VLM based on image, OCR data, and user goal."""

        if not history:
            history = []

        image_part = self._prepare_image(image)
        ocr_context = self._format_ocr_mapping(ocr_mapping)
        prompt = self._build_prompt(ocr_context, user_goal, history)
        
        logger.info(f"Requesting action from VLM for goal: {user_goal}")
        
        backoff = self.initial_backoff
        last_error = None
        
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[prompt, image_part],
                    config=types.GenerateContentConfig(
                        temperature=self.temperature,
                        response_mime_type="application/json",
                        response_schema=AgentAction
                    )
                )
                
                result = AgentAction.model_validate_json(response.text)
                logger.debug(f"VLM response: {result.model_dump()}")
                
                return result
                
            except Exception as e:
                last_error = e
                error_type = type(e).__name__
                logger.warning(f"API call attempt {attempt}/{self.max_attempts} failed: {error_type} - {str(e)}")
                
                if attempt < self.max_attempts:
                    logger.info(f"Retrying in {backoff} seconds...")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, self.max_backoff)
        
        logger.error(f"All {self.max_attempts} API attempts failed")
        raise last_error

    def _prepare_image(self, image: Union[np.ndarray, str, Path]) -> Image.Image:
        """Prepare image for Gemini API."""

        if isinstance(image, (str, Path)):
            pil_image = Image.open(image)
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            pil_image = Image.fromarray(image_rgb)
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return pil_image

    def _format_ocr_mapping(self, ocr_mapping: Dict[int, Dict[str, Any]]) -> str:
        """Format OCR mapping dictionary into readable text."""

        if not ocr_mapping:
            return "No UI elements detected."
        
        elements = []
        for element_id, data in sorted(ocr_mapping.items()):
            text = data.get("text", "")
            elements.append(f'ID {element_id}: "{text}"')
        
        return " | ".join(elements)

    def _build_prompt(self, ocr_context: str, user_goal: str, history: List[str]) -> str:
        """Build the final prompt combining system instructions, OCR context and user goal."""

        history_text = "None"
        if history:
            history_text = "\n".join([f"- {step}" for step in history])

        prompt = f"""{self.system_prompt}

User Request: {user_goal}

Past Actions History (What you have done so far):
{history_text}

Detected UI Elements:
{ocr_context}

Analyze the screenshot and determine the next action to achieve the user's goal."""
        return prompt
