"""Print the SHA-256 digests (first 16 hex characters) of every file that must stay unchanged during experiment 4.
    python freeze_hashes.py > HASHES.md      # run immediately BEFORE the first registered run; deposit externally first"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
E2 = os.path.join(HERE, "..", "experiment2_analysis_plan")
FILES = [os.path.join(HERE, f) for f in ("PREREG_exp4.md", "env_sell.py", "exp4_common.py", "run_exp4.py", "regimes_sell.json",
                                         "v0.json", "calibrate_v0.py", "analyze_sell.py", "check_exp4.py")] + \
        [os.path.join(E2, f) for f in ("run_tamper_experiment.py",)] + \
        [os.path.join(HERE, "..", "..", "learned_gate", "env.py")]
for f in FILES:
    print(f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]}  {os.path.relpath(f, os.path.join(HERE, '..'))}")
