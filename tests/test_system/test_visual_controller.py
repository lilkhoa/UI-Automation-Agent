import multiprocessing as mp
import os
import platform
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def _visual_flow_with_esc_interrupt() -> None:
	from action.controller import SystemController

	controller = SystemController()

	controller.press_key("winleft")
	time.sleep(0.4)

	controller.type_text("note")
	time.sleep(0.2)
	controller.press_key("enter")

	time.sleep(2.0)
	controller.click_at(controller.screen_width // 2, controller.screen_height // 2)
	controller.type_text("Hello, this is a test from the AI Agent!")

	# Trigger the global emergency kill switch. This should terminate the process.
	time.sleep(0.5)
	controller.press_key("esc")

	# If kill switch did not trigger, fail this subprocess explicitly.
	time.sleep(1.0)
	os._exit(2)


@pytest.mark.skipif(
	platform.system() != "Linux",
	reason="Visual controller test is designed for Linux desktop sessions.",
)
@pytest.mark.skipif(
	os.environ.get("RUN_VISUAL_TESTS") != "1",
	reason="Set RUN_VISUAL_TESTS=1 to run OS-level visual automation tests.",
)
@pytest.mark.skipif(
	os.environ.get("DISPLAY") is None,
	reason="DISPLAY is required for X11 visual automation tests.",
)
@pytest.mark.skipif(
	os.environ.get("XDG_SESSION_TYPE", "").lower() not in {"x11", ""},
	reason="This visual scenario targets X11 sessions.",
)
def test_visual_controller_opens_editor_types_clicks_and_stops_on_esc() -> None:
	"""Run a real desktop scenario and verify ESC interrupts execution mid-flow."""
	
	process = mp.Process(target=_visual_flow_with_esc_interrupt, daemon=False)
	process.start()
	process.join(timeout=20)

	if process.is_alive():
		process.terminate()
		process.join(timeout=2)
		pytest.fail("Visual flow did not terminate. ESC kill switch may not have been triggered.")

	assert process.exitcode == 0, (
		"Expected subprocess exit code 0 from ESC emergency stop, "
		f"but got {process.exitcode}."
	)
