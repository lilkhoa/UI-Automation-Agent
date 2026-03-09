import os
import platform
import sys
import time
from pathlib import Path

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from perception.screen_reader import ScreenObserver


def run_screen_reader_visualizer(max_seconds: int = 30) -> None:
	observer = ScreenObserver()
	start = time.time()
	region = None

	try:
		while True:
			frame_rgb = observer.capture_screen(region=region)
			frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

			mode_label = "FULL" if region is None else "CENTER REGION"
			cv2.putText(
				frame_bgr,
				f"Mode: {mode_label} | q:quit s:save r:region f:full",
				(20, 32),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.7,
				(0, 255, 0),
				2,
				cv2.LINE_AA,
			)

			cv2.imshow("ScreenObserver Visualizer", frame_bgr)
			key = cv2.waitKey(1) & 0xFF

			if key == ord("q"):
				break
			if key == ord("s"):
				timestamp = int(time.time())
				observer.save_image(frame_rgb, f"screen_reader_{timestamp}.png")
			if key == ord("f"):
				region = None
			if key == ord("r"):
				region = {
					"left": observer.screen_width // 4,
					"top": observer.screen_height // 4,
					"width": observer.screen_width // 2,
					"height": observer.screen_height // 2,
				}

			if time.time() - start >= max_seconds:
				break
	finally:
		observer.close()
		cv2.destroyAllWindows()


@pytest.mark.skipif(platform.system() != "Linux", reason="Visualizer test targets Linux desktop sessions.")
@pytest.mark.skipif(os.environ.get("DISPLAY") is None, reason="DISPLAY is required for OpenCV window rendering.")
@pytest.mark.skipif(
	os.environ.get("RUN_VISUAL_TESTS") != "1",
	reason="Set RUN_VISUAL_TESTS=1 to run desktop visualizer tests.",
)
def test_screen_reader_visualizer() -> None:
	run_screen_reader_visualizer(max_seconds=20)


if __name__ == "__main__":
	run_screen_reader_visualizer(max_seconds=60)
