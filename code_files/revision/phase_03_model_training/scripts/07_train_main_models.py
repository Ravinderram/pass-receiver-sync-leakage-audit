"""Main models only (their encoders must exist). The normal way is run_phase_03.py, which runs all kinds in the right order."""
import os, subprocess, sys
sys.exit(subprocess.run([sys.executable, "-B", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_phase_03.py"), "--only", "main"] + sys.argv[1:]).returncode)
