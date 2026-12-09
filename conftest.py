"""Pytest bootstrap: make the workspace packages importable regardless of the
test file location.  The delivered libraries are plain stdlib packages living
next to this file (``marginproof`` and ``reviewjoint``).
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
