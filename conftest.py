import os
import sys

# Ensure the project root is importable so `gesture_tracker` and `tests`
# resolve regardless of where pytest is invoked from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
