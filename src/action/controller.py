import os
import pyautogui
from pynput import keyboard
from loguru import logger


class SystemController:
    """
    Facade for system-level UI automation actions.
    """

    def __init__(self):
        """Initialize controller with screen dimensions and emergency kill switch."""

        pyautogui.FAILSAFE = False
        self.screen_width, self.screen_height = pyautogui.size()
        logger.info(f"SystemController initialized. Screen resolution: {self.screen_width}x{self.screen_height}")
        
        # Start emergency kill switch listener
        self._start_kill_switch()
        
    def _start_kill_switch(self):
        """Start background listener for emergency ESC key to terminate program."""

        def on_press(key):
            try:
                if key == keyboard.Key.esc:
                    logger.critical("ESC pressed. Terminating immediately.")
                    os._exit(0)
            except Exception as e:
                logger.error(f"Error in kill switch: {e}")
        
        listener = keyboard.Listener(on_press=on_press)
        listener.daemon = True
        listener.start()
        logger.info("Emergency kill switch activated (Press ESC to terminate)")
    
    def click_at(self, x: int, y: int):
        """
        Move mouse to coordinates and perform click with boundary validation.
        
        Args:
            x: X coordinate
            y: Y coordinate
        """

        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            logger.error(f"Click coordinates ({x}, {y}) out of screen bounds ({self.screen_width}x{self.screen_height})")
            return
        
        try:
            pyautogui.moveTo(x, y, duration=0.2)
            pyautogui.click()
            logger.info(f"Clicked at ({x}, {y})")
        except Exception as e:
            logger.error(f"Failed to click at ({x}, {y}): {e}")
    
    def type_text(self, text: str):
        """
        Type text string at current cursor position.
        
        Args:
            text: Text to type
        """

        try:
            pyautogui.typewrite(text, interval=0.05)
            logger.info(f"Typed text: '{text}'")
        except Exception as e:
            logger.error(f"Failed to type text '{text}': {e}")
    
    def press_key(self, key_name: str):
        """
        Press a special key.
        
        Args:
            key_name: Key name (e.g., 'enter', 'tab', 'esc', 'backspace')
        """

        try:
            pyautogui.press(key_name)
            logger.info(f"Pressed key: {key_name}")
        except Exception as e:
            logger.error(f"Failed to press key '{key_name}': {e}")
    
    def scroll(self, clicks: int):
        """
        Scroll mouse wheel.
        
        Args:
            clicks: Number of scroll clicks
        """

        try:
            pyautogui.scroll(clicks)
            direction = "up" if clicks > 0 else "down"
            logger.info(f"Scrolled {direction} by {abs(clicks)} clicks")
        except Exception as e:
            logger.error(f"Failed to scroll {clicks} clicks: {e}")
    
    def move_to(self, x: int, y: int, duration: float = 0.5):
        """
        Move mouse to coordinates without clicking.
        
        Args:
            x: X coordinate
            y: Y coordinate
            duration: Movement duration in seconds
        """

        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            logger.error(f"Move coordinates ({x}, {y}) out of screen bounds ({self.screen_width}x{self.screen_height})")
            return
        
        try:
            pyautogui.moveTo(x, y, duration=duration)
            logger.debug(f"Moved to ({x}, {y})")
        except Exception as e:
            logger.error(f"Failed to move to ({x}, {y}): {e}")
    
    def double_click_at(self, x: int, y: int):
        """
        Double-click at coordinates.
        
        Args:
            x: X coordinate
            y: Y coordinate
        """

        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            logger.error(f"Double-click coordinates ({x}, {y}) out of screen bounds ({self.screen_width}x{self.screen_height})")
            return
        
        try:
            pyautogui.moveTo(x, y, duration=0.2)
            pyautogui.doubleClick()
            logger.info(f"Double-clicked at ({x}, {y})")
        except Exception as e:
            logger.error(f"Failed to double-click at ({x}, {y}): {e}")
    
    def right_click_at(self, x: int, y: int):
        """
        Right-click at coordinates.
        
        Args:
            x: X coordinate
            y: Y coordinate
        """
        
        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            logger.error(f"Right-click coordinates ({x}, {y}) out of screen bounds ({self.screen_width}x{self.screen_height})")
            return
        
        try:
            pyautogui.moveTo(x, y, duration=0.2)
            pyautogui.rightClick()
            logger.info(f"Right-clicked at ({x}, {y})")
        except Exception as e:
            logger.error(f"Failed to right-click at ({x}, {y}): {e}")
