"""Runs every test_* function of tests/test_*.py without pytest.  python tests/run_plain.py"""
import glob, importlib, os, sys, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
ok = bad = 0
for f in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
    mod = importlib.import_module(os.path.basename(f)[:-3])
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            try:
                getattr(mod, name)(); ok += 1; print("ok  ", mod.__name__, name)
            except BaseException:
                bad += 1; print("FAIL", mod.__name__, name); traceback.print_exc()
print(f"{ok}/{ok + bad} passed"); sys.exit(1 if bad else 0)
