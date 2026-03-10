import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import easyocr
import numpy as np
import yaml
from loguru import logger
from utils.utils import ConfigLoader


class TextDetector:
    """Facade for text detection and OCR using EasyOCR."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = ConfigLoader().load_config(config_path)
        self.ocr_config = self.config["ocr"]
        
        self._ensure_model_directory()
        self._initialize_reader()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_file, "r") as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration from {config_path}")
        return config

    def _ensure_model_directory(self) -> None:
        model_dir = Path(self.ocr_config["model_storage_directory"])
        if not model_dir.exists():
            model_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created model storage directory: {model_dir}")

    def _initialize_reader(self) -> None:
        langs = self.ocr_config["langs"]
        gpu = self.ocr_config["gpu"]
        model_storage_dir = self.ocr_config["model_storage_directory"]
        
        logger.info(f"Initializing EasyOCR Reader (langs={langs}, gpu={gpu})")
        self.reader = easyocr.Reader(
            langs,
            gpu=gpu,
            model_storage_directory=model_storage_dir
        )
        logger.info("EasyOCR Reader initialized successfully")

    def detect_text(self, image: np.ndarray) -> List[Dict[str, Any]]:
        raw_results = self.reader.readtext(image)
        threshold = self.ocr_config["confidence_threshold"]
        
        normalized_results = []
        for detection in raw_results:
            bbox, text, confidence = detection
            
            if confidence < threshold:
                continue
            
            center = self._calculate_center(bbox)
            
            normalized_results.append({
                "text": text,
                "center": center,
                "bbox": bbox,
                "confidence": confidence
            })
        
        logger.debug(f"Detected {len(normalized_results)} text regions (filtered from {len(raw_results)} raw detections)")
        return normalized_results

    def _calculate_center(self, bbox: List[List[float]]) -> Tuple[int, int]:
        """Calculate center point from 4-point polygon coordinates."""
        
        xs = [point[0] for point in bbox]
        ys = [point[1] for point in bbox]
        
        center_x = int(sum(xs) / len(xs))
        center_y = int(sum(ys) / len(ys))
        
        return (center_x, center_y)
