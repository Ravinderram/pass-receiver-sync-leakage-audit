"""verify/inspect_local_idsse.py - alias for step0_inspect_local_data.py.

The inspection lives at the project root because it runs before any step; this
shim exists so `python verify/inspect_local_idsse.py` works too.
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
runpy.run_path(os.path.join(ROOT, "step0_inspect_local_data.py"), run_name="__main__")
