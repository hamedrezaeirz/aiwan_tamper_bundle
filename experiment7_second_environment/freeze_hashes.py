"""freeze_hashes.py -- prints sha256 of the frozen files of experiment 7 (compare with HASHES.md: python freeze_hashes.py | diff - HASHES.md)."""
import hashlib, os
FILES = ["PREREG_exp7.md", "env_shield.py", "dp_exp7.py", "exp7_common.py", "calibrate_exp7.py", "calibration_exp7.json", "run_exp7.py",
         "analyze_exp7.py", "check_exp7.py", "control_env.py", "run_control.py", "analyze_control.py", "horizon_check_exp7.py", "horizon_check_exp7_output.txt"]
here = os.path.dirname(os.path.abspath(__file__))
print("# SHA-256 of the frozen files of experiment 7")
for f in FILES:
    print(f"{hashlib.sha256(open(os.path.join(here, f), 'rb').read()).hexdigest()}  {f}")
