"""Runs every test_* function without pytest:  python tests/run_plain.py"""
import os, sys, importlib, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
bad = 0; n = 0
for mod in ("test_env5", "test_analyze5"):
    m = importlib.import_module(mod)
    for name in sorted(x for x in dir(m) if x.startswith("test_")):
        n += 1
        try: getattr(m, name)(); print("ok  ", mod, name)
        except Exception: bad += 1; print("FAIL", mod, name); traceback.print_exc()
print(f"{n - bad}/{n} passed"); sys.exit(1 if bad else 0)
