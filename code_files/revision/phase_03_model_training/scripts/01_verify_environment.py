"""Hardware and software report."""
import platform, shutil, subprocess
from importlib import metadata
from p3core import *
import torch
q = lambda c: subprocess.run(c, capture_output=True, text=True).stdout.strip(); g = [x.strip() for x in q(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]).split(",")]
dump(f"{ROOT}/environment_report.json", dict(created=now(), gpu=dict(name=g[0], memory=g[1], driver=g[2]), cuda_of_pytorch=torch.version.cuda, cuda_available=torch.cuda.is_available(), pytorch=torch.__version__, cudnn=torch.backends.cudnn.version(), python=platform.python_version(), interpreter=sys.executable.replace(os.path.expanduser("~"), "~"), windows=platform.platform(), cpu=q(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]), logical_processors=os.cpu_count(), memory=memory(), free_disk_gb=round(shutil.disk_usage(ROOT).free / 2 ** 30, 1), power=q(["powershell", "-NoProfile", "-Command", "if ((Get-CimInstance Win32_Battery).BatteryStatus -eq 1) {'on battery'} else {'on mains power'}"]), precision="float32, no mixed precision", packages={p: metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow")}, packages_changed="none")); print(open(f"{ROOT}/environment_report.json").read())
