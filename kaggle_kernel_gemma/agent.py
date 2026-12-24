"""Submission agent: memory-enhanced wrapper over scripted solvers + O1."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "o1")):
    if p not in sys.path:
        sys.path.insert(0, p)
from agent_memory import Agent  # noqa: F401
