from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from loguru import logger

from utils.utils import ConfigLoader


class UIAnnotator:
    """Annotates UI elements with numeric IDs and semi-transparent overlays."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = ConfigLoader.load_config(config_path)
        self.annotation_config = self.config.get("annotation", {})
        
        self.bbox_color = tuple(self.annotation_config.get("bbox_color", [0, 255, 0]))
        self.bbox_thickness = self.annotation_config.get("bbox_thickness", 2)
        self.label_bg_color = tuple(self.annotation_config.get("label_bg_color", [0, 255, 0]))
        self.label_bg_alpha = self.annotation_config.get("label_bg_alpha", 0.6)
        self.label_text_color = tuple(self.annotation_config.get("label_text_color", [0, 0, 0]))
        self.font_face = self.annotation_config.get("font_face", cv2.FONT_HERSHEY_SIMPLEX)
        self.base_font_scale = self.annotation_config.get("base_font_scale", 0.6)
        self.base_thickness = self.annotation_config.get("base_thickness", 2)
        self.padding = self.annotation_config.get("padding", 5)
        self.min_font_scale = self.annotation_config.get("min_font_scale", 0.4)
        self.max_font_scale = self.annotation_config.get("max_font_scale", 1.5)        

    def annotate_image(
        self, image: np.ndarray, elements_list: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]]]:
        """Annotate image with numeric IDs and return mapping."""

        annotated_image = image.copy()
        id_mapping = {}
        
        img_height, img_width = image.shape[:2]
        
        for idx, element in enumerate(elements_list, start=1):
            bbox = element["bbox"]
            center = element["center"]
            text = element.get("text", "")
            
            box_coords = self._get_box_coordinates(bbox)
            font_scale, thickness = self._compute_dynamic_styling(box_coords, img_width, img_height)
            
            self._draw_bounding_box(annotated_image, box_coords)
            self._draw_id_label(annotated_image, idx, box_coords, font_scale, thickness, img_width, img_height)
            
            id_mapping[idx] = {
                "center": center,
                "text": text,
                "bbox": bbox
            }
        
        logger.info(f"Annotated {len(elements_list)} UI elements")
        return annotated_image, id_mapping

    def _get_box_coordinates(self, bbox: List[List[float]]) -> Dict[str, int]:
        """Extract min/max coordinates from 4-point polygon."""

        xs = [point[0] for point in bbox]
        ys = [point[1] for point in bbox]
        
        return {
            "x_min": int(min(xs)),
            "y_min": int(min(ys)),
            "x_max": int(max(xs)),
            "y_max": int(max(ys))
        }

    def _compute_dynamic_styling(
        self, box_coords: Dict[str, int], img_width: int, img_height: int
    ) -> Tuple[float, int]:
        """Compute font scale and thickness based on bbox size and image dimensions."""

        box_width = box_coords["x_max"] - box_coords["x_min"]
        box_height = box_coords["y_max"] - box_coords["y_min"]
        
        avg_dimension = (img_width + img_height) / 2
        scale_factor = avg_dimension / 1000.0
        
        font_scale = self.base_font_scale * scale_factor
        font_scale = max(self.min_font_scale, min(font_scale, self.max_font_scale))
        
        box_area = box_width * box_height
        if box_area < 2000:
            font_scale *= 0.7
        
        thickness = max(1, int(self.base_thickness * scale_factor))
        
        return font_scale, thickness

    def _draw_bounding_box(self, image: np.ndarray, box_coords: Dict[str, int]) -> None:
        """Draw bounding box around UI element."""

        cv2.rectangle(
            image,
            (box_coords["x_min"], box_coords["y_min"]),
            (box_coords["x_max"], box_coords["y_max"]),
            self.bbox_color,
            self.bbox_thickness
        )

    def _draw_id_label(
        self,
        image: np.ndarray,
        element_id: int,
        box_coords: Dict[str, int],
        font_scale: float,
        thickness: int,
        img_width: int,
        img_height: int
    ) -> None:
        """Draw ID label with semi-transparent background inside bounding box."""

        label_text = str(element_id)
        
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, self.font_face, font_scale, thickness
        )
        
        label_x, label_y = self._compute_label_position(
            box_coords, text_width, text_height, baseline, img_width, img_height
        )
        
        bg_x1 = max(0, label_x - self.padding)
        bg_y1 = max(0, label_y - text_height - self.padding)
        bg_x2 = min(img_width - 1, label_x + text_width + self.padding)
        bg_y2 = min(img_height - 1, label_y + baseline + self.padding)
        
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (bg_x1, bg_y1),
            (bg_x2, bg_y2),
            self.label_bg_color,
            -1
        )
        
        cv2.addWeighted(
            overlay, self.label_bg_alpha,
            image, 1 - self.label_bg_alpha,
            0, image
        )
        
        cv2.putText(
            image,
            label_text,
            (label_x, label_y),
            self.font_face,
            font_scale,
            self.label_text_color,
            thickness,
            cv2.LINE_AA
        )

    def _compute_label_position(
        self,
        box_coords: Dict[str, int],
        text_width: int,
        text_height: int,
        baseline: int,
        img_width: int,
        img_height: int
    ) -> Tuple[int, int]:
        """Compute label position inside bounding box with boundary checks."""
        
        label_x = box_coords["x_min"] + self.padding
        label_y = box_coords["y_min"] + text_height + self.padding
        
        label_x = max(self.padding, label_x)
        label_y = max(text_height + self.padding, label_y)
        
        if label_x + text_width + self.padding > img_width:
            label_x = max(0, box_coords["x_max"] - text_width - self.padding)
        
        if label_y + baseline + self.padding > img_height:
            label_y = max(text_height, box_coords["y_max"] - self.padding)
        
        return label_x, label_y
