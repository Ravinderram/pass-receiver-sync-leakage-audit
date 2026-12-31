"""Continues the queue in this window. Same as run_phase_04.py --resume; finished work is kept."""
import sys; sys.argv = [sys.argv[0], "--resume", *sys.argv[1:]]
import run_phase_04 as R
if __name__ == "__main__": sys.exit(R.main())
