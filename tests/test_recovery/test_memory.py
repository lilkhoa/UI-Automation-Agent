import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.memory import AgentMemory


class TestAgentMemory:
    """Tests for AgentMemory class."""

    def test_memory_initialization(self):
        """Test that memory initializes correctly."""
        memory = AgentMemory()
        
        assert memory.max_history > 0
        assert memory.recent_limit > 0
        assert len(memory.history) == 0

    def test_log_action(self):
        """Test logging actions."""
        memory = AgentMemory()
        
        memory.log_action(1, "click", target_id=5, status="success")
        
        assert len(memory.history) == 1
        assert memory.history[0]["type"] == "action"
        assert memory.history[0]["action"] == "click"
        assert memory.history[0]["target_id"] == 5
        assert memory.history[0]["status"] == "success"

    def test_log_error(self):
        """Test logging errors."""
        memory = AgentMemory()
        
        memory.log_error(2, "Invalid ID 99", target_id=99)
        
        assert len(memory.history) == 1
        assert memory.history[0]["type"] == "error"
        assert memory.history[0]["message"] == "Invalid ID 99"
        assert memory.history[0]["target_id"] == 99

    def test_get_recent_history_empty(self):
        """Test getting recent history when empty."""
        memory = AgentMemory()
        
        result = memory.get_recent_history()
        
        assert result == []

    def test_get_recent_history_limited(self):
        """Test sliding window mechanism."""
        memory = AgentMemory()
        
        for i in range(10):
            memory.log_action(i, "click", target_id=i, status="success")
        
        recent = memory.get_recent_history(limit=3)
        
        assert len(recent) == 3
        assert "Step 7:" in recent[0]
        assert "Step 8:" in recent[1]
        assert "Step 9:" in recent[2]

    def test_get_recent_history_default_limit(self):
        """Test default recent limit from config."""
        memory = AgentMemory()
        
        for i in range(10):
            memory.log_action(i, "click", target_id=i, status="success")
        
        recent = memory.get_recent_history()
        
        assert len(recent) == memory.recent_limit

    def test_max_history_limit(self):
        """Test that history respects max_history limit."""
        memory = AgentMemory()
        memory.max_history = 5
        
        for i in range(10):
            memory.log_action(i, "click", target_id=i, status="success")
        
        assert len(memory.history) == 5
        assert memory.history[0]["step"] == 5

    def test_formatted_history_action(self):
        """Test formatted history for actions."""
        memory = AgentMemory()
        
        memory.log_action(1, "click", target_id=5, status="success")
        
        recent = memory.get_recent_history()
        
        assert len(recent) == 1
        assert "Step 1:" in recent[0]
        assert "click" in recent[0]
        assert "ID 5" in recent[0]
        assert "success" in recent[0]

    def test_formatted_history_error(self):
        """Test formatted history for errors."""
        memory = AgentMemory()
        
        memory.log_error(2, "Invalid ID detected", target_id=99)
        
        recent = memory.get_recent_history()
        
        assert len(recent) == 1
        assert "Step 2:" in recent[0]
        assert "ERROR" in recent[0]
        assert "Invalid ID detected" in recent[0]
        assert "99" in recent[0]

    def test_mixed_history(self):
        """Test history with both actions and errors."""
        memory = AgentMemory()
        
        memory.log_action(1, "click", target_id=5, status="success")
        memory.log_error(2, "Invalid ID", target_id=99)
        memory.log_action(3, "type", text="hello", status="success")
        
        recent = memory.get_recent_history(limit=3)
        
        assert len(recent) == 3
        assert "click" in recent[0]
        assert "ERROR" in recent[1]
        assert "type" in recent[2]
        assert "hello" in recent[2]

    def test_clear_history(self):
        """Test clearing history."""
        memory = AgentMemory()
        
        memory.log_action(1, "click", target_id=5, status="success")
        memory.log_action(2, "type", text="test", status="success")
        
        assert len(memory.history) == 2
        
        memory.clear()
        
        assert len(memory.history) == 0

    def test_get_full_history(self):
        """Test getting full history."""
        memory = AgentMemory()
        
        memory.log_action(1, "click", target_id=5, status="success")
        memory.log_error(2, "Test error")
        
        full_history = memory.get_full_history()
        
        assert len(full_history) == 2
        assert isinstance(full_history, list)
        assert full_history[0]["type"] == "action"
        assert full_history[1]["type"] == "error"
