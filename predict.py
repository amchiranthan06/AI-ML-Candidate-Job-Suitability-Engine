"""
Root level wrapper for CampusPe assignment evaluation harness.
Allows directly calling:
    from predict import predict
    result = predict(resume, job_description)
"""

import sys
import os

# Ensure src is in sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from inference import predict

__all__ = ["predict"]
