import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.agent import UIAgent


def main():
    # Configure logging
    logger.remove(0)
    # File logger
    logger.add(
        sink="data/logs/agent_run_{time:YYYY-MM-DD_HH-mm}.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        encoding="utf-8"
    )
    # Console logger
    logger.add(
        sys.stderr, 
        level="INFO", 
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
    )

    load_dotenv()
    logger.info("Initializing UI Automation Agent")
    agent = UIAgent()
    user_goal = "Search for 'OpenAI' on Google and click the first link on the search results page."
    agent.run(user_goal)
    logger.info("Agent execution complete")


if __name__ == "__main__":
    main()
