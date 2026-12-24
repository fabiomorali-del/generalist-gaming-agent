"""Variant: scripted solvers + generic fallback (no O1)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "kaggle_data"))
sys.path.insert(0, os.path.join(ROOT, "src", "public_modules"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from solvers.dispatch import Agent