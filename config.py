import os
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:8080")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.5-9B-Q5_K_M")
WORKSPACE_ROOT = os.getenv("WORKSPACE_ROOT", "F:/Agentic")

SCHEDULE_FILE = os.path.join(WORKSPACE_ROOT, "data", "schedule.xlsx")
DB_PATH = os.path.join(WORKSPACE_ROOT, "data", "runtime.db")

MAX_AGENT_ITERATIONS = 15
MAX_TOOL_OUTPUT_LENGTH = 2000
