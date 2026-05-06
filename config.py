import os
from pathlib import Path
from dotenv import load_dotenv

# Use absolute path to .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

class Config:
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    DEFAULT_MODEL: str = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    @classmethod
    def get_model(cls) -> str:
        return os.getenv("CHAT_MODEL", cls.DEFAULT_MODEL)
