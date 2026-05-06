import sys
import os
import warnings

# Must be set before any langchain imports
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

# Ensure the project root is importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.models import init_db
from ui.tui import start_tui


def main():
    init_db()
    start_tui()


if __name__ == "__main__":
    main()
