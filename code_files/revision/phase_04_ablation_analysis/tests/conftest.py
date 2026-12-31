import os, sys
sys.dont_write_bytecode = True
os.environ.setdefault("P3_DEVICE", "cpu"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
