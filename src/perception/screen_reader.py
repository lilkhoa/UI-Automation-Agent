from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import mss
import numpy as np
from loguru import logger
from skimage.metrics import structural_similarity as ssim
from utils.utils import ConfigLoader


class ScreenObserver:
	"""Singleton class for capturing screenshots of the screen or specific regions."""

	_instance: Optional["ScreenObserver"] = None
	_instance_lock = threading.Lock()

	# Thread-safe singleton implementation
	def __new__(cls) -> "ScreenObserver":
		if cls._instance is None:
			with cls._instance_lock:
				if cls._instance is None:
					cls._instance = super().__new__(cls)
		return cls._instance

	def __init__(self, config_path: str = "configs/config.yaml") -> None:
		if getattr(self, "_initialized", False):
			return

		self.config = ConfigLoader.load_config(config_path)
		self.system_config = self.config.get("system", {})
		self.perception_config = self.config.get("perception", {})
		
		self.screenshot_dir = self.system_config.get("screenshot_dir", "data/screenshots/")
		self.monitor_index = self.perception_config.get("monitor_index", 1)
		self.image_format = self.perception_config.get("image_format", "png")
		
		stability_config = self.config.get("stability", {})
		self.stability_timeout = stability_config.get("timeout", 10.0)
		self.stability_interval = stability_config.get("interval", 0.5)
		self.stability_threshold = stability_config.get("threshold", 0.98)

		self._sct = mss.mss()
		self._monitor = self._sct.monitors[self.monitor_index]
		self.screen_width = int(self._monitor["width"])
		self.screen_height = int(self._monitor["height"])
		self._initialized = True
		logger.info(
			f"ScreenObserver initialized. Monitor {self.monitor_index}, Resolution: {self.screen_width}x{self.screen_height}"
		)

	def capture(self, region: Optional[Dict[str, int]] = None) -> np.ndarray:
		return self.capture_screen(region=region)

	def capture_screen(self, region: Optional[Dict[str, int]] = None) -> np.ndarray:
		"""
		Capture a screenshot of the entire screen or a specified region.
		
		Args:
			region: Optional dict with keys 'top', 'left', 'width', 'height' defining the capture area.
		Returns:
			Numpy array representing the captured image in RGB format.
		"""
		if region is None:
			monitor = self._monitor
		else:
			monitor = self._validate_and_normalize_region(region)

		raw = self._sct.grab(monitor)
		bgra = np.array(raw)
		rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
		return rgb

	def save_image(self, image_array: np.ndarray, filename: str) -> Path:
		output_dir = Path(self.screenshot_dir)
		if not output_dir.is_absolute():
			output_dir = Path(__file__).resolve().parents[2] / output_dir
		output_dir.mkdir(parents=True, exist_ok=True)

		output_path = output_dir / filename
		expected_suffix = f".{self.image_format}"
		if output_path.suffix.lower() != expected_suffix:
			output_path = output_path.with_suffix(expected_suffix)

		# capture_screen function returns RGB, while cv2.imwrite expects BGR ordering.
		bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
		success = cv2.imwrite(str(output_path), bgr)
		if not success:
			raise RuntimeError(f"Failed to save image to {output_path}")

		logger.debug(f"Saved screenshot to {output_path}")
		return output_path

	def wait_for_stability(
		self,
		timeout: Optional[float] = None,
		interval: Optional[float] = None,
		threshold: Optional[float] = None
	) -> bool:
		"""Wait for screen stability using SSIM comparison."""
		
		if timeout is None:
			timeout = self.stability_timeout
		if interval is None:
			interval = self.stability_interval
		if threshold is None:
			threshold = self.stability_threshold
		
		baseline = self.capture_screen()
		baseline_gray = cv2.cvtColor(baseline, cv2.COLOR_RGB2GRAY)
		
		start_time = time.time()
		
		while True:
			elapsed = time.time() - start_time
			
			if elapsed >= timeout:
				logger.warning(f"Screen stability timeout after {elapsed:.2f}s")
				return False
			
			time.sleep(interval)
			
			current = self.capture_screen()
			current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
			
			similarity = ssim(baseline_gray, current_gray)
			
			if similarity >= threshold:
				logger.debug(f"Screen stable (SSIM={similarity:.4f}) after {elapsed:.2f}s")
				return True
			
			baseline_gray = current_gray

	def close(self) -> None:
		if hasattr(self, "_sct") and self._sct is not None:
			self._sct.close()
			self._sct = None
			self._initialized = False
			logger.info("ScreenObserver resources released")

	def __enter__(self) -> "ScreenObserver":
		return self

	def __exit__(self, exc_type, exc, tb) -> None:
		self.close()

	def __del__(self) -> None:
		try:
			self.close()
		except Exception:
			pass

	def _validate_and_normalize_region(self, region: Dict[str, int]) -> Dict[str, int]:
		required = {"top", "left", "width", "height"}
		missing = required.difference(region.keys())
		if missing:
			missing_str = ", ".join(sorted(missing))
			raise ValueError(f"Region is missing required keys: {missing_str}")

		left = int(region["left"])
		top = int(region["top"])
		width = int(region["width"])
		height = int(region["height"])

		if width <= 0 or height <= 0:
			raise ValueError("Region width and height must be positive integers")

		max_left = self.screen_width - 1
		max_top = self.screen_height - 1

		left = min(max(0, left), max_left)
		top = min(max(0, top), max_top)

		width = min(width, self.screen_width - left)
		height = min(height, self.screen_height - top)

		if width <= 0 or height <= 0:
			raise ValueError("Region is outside visible screen bounds")

		return {
			"left": left,
			"top": top,
			"width": width,
			"height": height,
		}
