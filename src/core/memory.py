from typing import Any, Dict, List
from loguru import logger
from utils.utils import ConfigLoader


class AgentMemory:
    """Short-term memory for agent action history and error tracking."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = ConfigLoader.load_config(config_path)
        memory_config = self.config.get("memory", {})
        
        self.max_history = memory_config.get("max_history", 100)
        self.recent_limit = memory_config.get("recent_limit", 5)
        
        self.history: List[Dict[str, Any]] = []
        
        logger.info(f"AgentMemory initialized (max_history={self.max_history}, recent_limit={self.recent_limit})")

    def log_action(self, step: int, action: str, target_id: int = None, text: str = None, status: str = "success"):
        """Log an action taken by the agent."""

        entry = {
            "step": step,
            "type": "action",
            "action": action,
            "target_id": target_id,
            "text": text,
            "status": status
        }
        
        self.history.append(entry)
        
        if len(self.history) > self.max_history:
            self.history.pop(0)
        
        logger.debug(f"Logged action: {action} (step {step})")

    def log_error(self, step: int, error_message: str, target_id: int = None):
        """Log an error or warning message."""

        entry = {
            "step": step,
            "type": "error",
            "message": error_message,
            "target_id": target_id
        }
        
        self.history.append(entry)
        
        if len(self.history) > self.max_history:
            self.history.pop(0)
        
        logger.warning(f"Logged error: {error_message} (step {step})")

    def get_recent_history(self, limit: int = None) -> List[str]:
        """Get recent history as formatted strings."""

        if limit is None:
            limit = self.recent_limit
        
        recent_entries = self.history[-limit:] if len(self.history) > limit else self.history
        
        formatted_history = []
        for entry in recent_entries:
            if entry["type"] == "action":
                action_str = f"Step {entry['step']}: {entry['action']}"
                if entry.get("target_id"):
                    action_str += f" on ID {entry['target_id']}"
                if entry.get("text"):
                    action_str += f" with text '{entry['text']}'"
                action_str += f" ({entry['status']})"
                formatted_history.append(action_str)
            elif entry["type"] == "error":
                error_str = f"Step {entry['step']}: ERROR - {entry['message']}"
                if entry.get("target_id"):
                    error_str += f" (attempted ID: {entry['target_id']})"
                formatted_history.append(error_str)
        
        return formatted_history

    def clear(self):
        """Clear all history."""

        self.history.clear()
        logger.info("Memory cleared")

    def get_full_history(self) -> List[Dict[str, Any]]:
        """Get full history as raw entries."""
        
        return self.history.copy()
