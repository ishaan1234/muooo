"""Run train.py in float64 (CPU), to separate rounding effects from logic differences. Used by tests/audit.py."""
import sys, runpy, torch
sys.path.insert(0, ".")
torch.set_default_dtype(torch.float64)
import optim
optim.NS_DTYPE = torch.float64
sys.argv = ["train.py"] + sys.argv[1:]
runpy.run_path("train.py", run_name="__main__")
