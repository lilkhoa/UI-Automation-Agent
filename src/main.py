import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.agent import UIAgent


def main():
    load_dotenv()
    
    logger.info("Initializing UI Automation Agent")
    agent = UIAgent()
    
    user_goal = "Follow the instructions on the screen to complete the login process."
    
    agent.run(user_goal)
    
    logger.info("Agent execution complete")


if __name__ == "__main__":
    main()
