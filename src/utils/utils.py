import yaml
from loguru import logger

from pathlib import Path
from typing import Any, Dict

class ConfigLoader:
    """Utility class for loading configuration from a YAML file."""

    @staticmethod
    def load_config(config_path: str) -> Dict[str, Any]:
        config_file = Path(config_path)
        if not config_file.exists():
            logger.warning(f"Configuration file not found: {config_path}. Using default values.")
            return {}
        
        with open(config_file, "r") as f:
            config = yaml.safe_load(f)
        
        logger.debug(f"Loaded configuration from {config_path}")
        return config