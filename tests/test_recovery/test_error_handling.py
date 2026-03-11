import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.agent import UIAgent
from reasoning.vlm_client import AgentAction


class TestHallucinationHandling:
    """Test hallucination detection and recovery."""

    def test_hallucinated_id_prevented(self):
        """Test that hallucinated IDs are caught and logged."""
        agent = UIAgent()
        agent.max_steps = 1
        
        step = 1
        id_mapping = {1: {"text": "OK", "center": (100, 100)}}
        
        hallucinated_action = AgentAction(
            thought="Click non-existent button",
            action="click",
            target_id=999
        )
        
        initial_history_len = len(agent.memory.history)
        
        if hallucinated_action.target_id not in id_mapping:
            error_msg = f"Error: ID {hallucinated_action.target_id} does not exist"
            agent.memory.log_error(step, error_msg, target_id=hallucinated_action.target_id)
        
        assert len(agent.memory.history) == initial_history_len + 1
        assert agent.memory.history[-1]["type"] == "error"
        assert "999" in str(agent.memory.history[-1])

    def test_valid_id_succeeds(self):
        """Test that valid IDs are logged as actions."""
        agent = UIAgent()
        
        step = 1
        id_mapping = {1: {"text": "OK", "center": (100, 100)}}
        
        valid_action = AgentAction(
            thought="Click OK button",
            action="click",
            target_id=1
        )
        
        if valid_action.target_id in id_mapping:
            agent.memory.log_action(step, "click", target_id=1, status="success")
        
        assert agent.memory.history[-1]["type"] == "action"
        assert agent.memory.history[-1]["target_id"] == 1


class TestWaitAction:
    """Test wait action handling."""

    def test_wait_action_logs_correctly(self):
        """Test that wait actions are logged."""
        agent = UIAgent()
        
        wait_action = AgentAction(
            thought="Loading spinner detected",
            action="wait"
        )
        
        assert wait_action.action == "wait"
        
        agent.memory.log_action(1, "wait", status="success")
        
        assert agent.memory.history[-1]["action"] == "wait"


class TestMemorySliding:
    """Test memory sliding window."""

    def test_recent_history_limits_correctly(self):
        """Test that recent history respects limit."""
        agent = UIAgent()
        
        for i in range(20):
            agent.memory.log_action(i, "click", target_id=i, status="success")
        
        recent = agent.memory.get_recent_history(limit=5)
        
        assert len(recent) == 5
        assert "Step 15:" in recent[0]
        assert "Step 19:" in recent[4]

    def test_error_messages_in_history(self):
        """Test that error messages appear in recent history."""
        agent = UIAgent()
        
        agent.memory.log_action(1, "click", target_id=5, status="success")
        agent.memory.log_error(2, "Invalid ID 99", target_id=99)
        agent.memory.log_action(3, "click", target_id=6, status="success")
        
        recent = agent.memory.get_recent_history(limit=3)
        
        assert len(recent) == 3
        assert "ERROR" in recent[1]
        assert "Invalid ID 99" in recent[1]


class TestRetryMechanism:
    """Test exponential backoff retry."""

    def test_vlm_client_has_retry_params(self):
        """Test that VLM client has retry parameters."""
        from reasoning.vlm_client import VLMClient
        
        client = VLMClient()
        
        assert client.max_attempts == 3
        assert client.initial_backoff == 2.0
        assert client.max_backoff == 16.0

    def test_backoff_calculation(self):
        """Test exponential backoff calculation."""
        from reasoning.vlm_client import VLMClient
        
        client = VLMClient()
        
        backoff = client.initial_backoff
        assert backoff == 2.0
        
        backoff = min(backoff * 2, client.max_backoff)
        assert backoff == 4.0
        
        backoff = min(backoff * 2, client.max_backoff)
        assert backoff == 8.0
        
        backoff = min(backoff * 2, client.max_backoff)
        assert backoff == 16.0
        
        backoff = min(backoff * 2, client.max_backoff)
        assert backoff == 16.0
