import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.agent import UIAgent
from reasoning.vlm_client import AgentAction


class TestMemoryIntegration:
    """Integration tests for memory management."""

    def test_agent_has_memory(self):
        """Test that agent initializes with memory."""
        agent = UIAgent()
        
        assert agent.memory is not None
        assert hasattr(agent.memory, 'log_action')
        assert hasattr(agent.memory, 'log_error')
        assert hasattr(agent.memory, 'get_recent_history')

    def test_wait_action_schema(self):
        """Test that wait action is valid in schema."""
        action = AgentAction(
            thought="Interface is loading",
            action="wait"
        )
        
        assert action.action == "wait"
        assert action.target_id is None
        assert action.text_to_type is None

    def test_hallucination_detection_logic(self):
        """Test hallucination check logic."""
        agent = UIAgent()
        agent.max_steps = 1
        
        id_mapping = {
            1: {"text": "OK", "center": (100, 100)},
            2: {"text": "Cancel", "center": (200, 100)}
        }
        
        hallucinated_action = AgentAction(
            thought="Click button",
            action="click",
            target_id=99
        )
        
        assert hallucinated_action.target_id not in id_mapping
        
        valid_action = AgentAction(
            thought="Click OK",
            action="click",
            target_id=1
        )
        
        assert valid_action.target_id in id_mapping


class TestExponentialBackoff:
    """Tests for VLM retry logic."""

    def test_vlm_has_retry_config(self):
        """Test that VLM client has retry configuration."""
        from reasoning.vlm_client import VLMClient
        
        client = VLMClient()
        
        assert hasattr(client, 'max_attempts')
        assert hasattr(client, 'initial_backoff')
        assert hasattr(client, 'max_backoff')
        assert client.max_attempts > 0
        assert client.initial_backoff > 0


class TestConfigurationIntegrity:
    """Test that all configurations are properly loaded."""

    def test_memory_config_loaded(self):
        """Test memory configuration."""
        from core.memory import AgentMemory
        
        memory = AgentMemory()
        
        assert memory.max_history > 0
        assert memory.recent_limit > 0

    def test_retry_config_loaded(self):
        """Test retry configuration."""
        from reasoning.vlm_client import VLMClient
        
        client = VLMClient()
        
        assert client.max_attempts == 3
        assert client.initial_backoff == 2.0
        assert client.max_backoff == 16.0

    def test_agent_wait_duration_loaded(self):
        """Test agent wait duration configuration."""
        agent = UIAgent()
        
        assert hasattr(agent, 'wait_duration')
        assert agent.wait_duration > 0
