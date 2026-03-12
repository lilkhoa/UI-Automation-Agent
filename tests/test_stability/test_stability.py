import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from perception.screen_reader import ScreenObserver


class TestStabilityDetection:
    """Tests for screen stability detection."""

    def test_screen_observer_has_stability_params(self):
        """Test that ScreenObserver loads stability parameters."""
        observer = ScreenObserver()
        
        assert hasattr(observer, 'stability_timeout')
        assert hasattr(observer, 'stability_interval')
        assert hasattr(observer, 'stability_threshold')
        
        assert observer.stability_timeout > 0
        assert observer.stability_interval > 0
        assert 0 < observer.stability_threshold <= 1

    def test_wait_for_stability_accepts_custom_params(self):
        """Test that custom parameters can be passed to wait_for_stability."""
        observer = ScreenObserver()
        
        assert observer.wait_for_stability(timeout=0.1, interval=0.05, threshold=0.99) in [True, False]

    def test_stability_default_config_values(self):
        """Test default configuration values."""
        observer = ScreenObserver()
        
        assert observer.stability_timeout == 10.0
        assert observer.stability_interval == 0.5
        assert observer.stability_threshold == 0.98


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="Screen capture tests require X11 display"
)
class TestStabilityVisual:
    """Visual tests for stability detection."""

    def test_immediate_stability(self):
        """Test that static screen is detected as stable immediately."""
        observer = ScreenObserver()
        
        start = time.time()
        result = observer.wait_for_stability(timeout=2.0, interval=0.2)
        elapsed = time.time() - start
        
        assert result is True
        assert elapsed < 1.0

    def test_stability_timeout(self):
        """Test that timeout works when screen never stabilizes."""
        observer = ScreenObserver()
        
        start = time.time()
        result = observer.wait_for_stability(timeout=0.5, interval=0.1, threshold=0.9999)
        elapsed = time.time() - start
        
        assert elapsed >= 0.5
        assert elapsed < 1.0


class TestStabilityIntegration:
    """Integration tests for stability in agent."""

    def test_agent_uses_stability_detection(self):
        """Test that agent has access to stability detection."""
        from core.agent import UIAgent
        
        agent = UIAgent()
        
        assert hasattr(agent.screen_observer, 'wait_for_stability')
        assert callable(agent.screen_observer.wait_for_stability)

    def test_stability_config_loaded(self):
        """Test that stability configuration is loaded correctly."""
        from utils.utils import ConfigLoader
        
        config = ConfigLoader.load_config("configs/config.yaml")
        stability_config = config.get('stability', {})
        
        assert 'timeout' in stability_config
        assert 'interval' in stability_config
        assert 'threshold' in stability_config
        
        assert stability_config['timeout'] == 10.0
        assert stability_config['interval'] == 0.5
        assert stability_config['threshold'] == 0.98
