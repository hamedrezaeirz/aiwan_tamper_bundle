"""Print the SHA-256 digests (first 16 hex characters) of every file that must stay unchanged during experiment 5.
    python freeze_hashes.py > HASHES.md      # run immediately before the first registered run; deposit PREREG + HASHES.md externally BEFORE launching"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, "..")
FILES = [os.path.join(HERE, f) for f in ("PREREG_exp5.md", "env_tamper5.py", "exp5_common.py", "run_exp5.py", "regimes_exp5.json",
                                         "calibrate_exp5.py", "analyze_exp5.py", "check_exp5.py", "pilot_rho.py",
                                         "tests/test_env5.py", "tests/test_analyze5.py")] + \
        [os.path.join(T, "experiment3_ablation_and_ppo", "exp3_common.py")] + \
        [os.path.join(T, "experiment2_analysis_plan", f) for f in ("env_tamper.py", "run_tamper_experiment.py", "scripts.py")] + \
        [os.path.join(T, "..", "learned_gate", "env.py")]
for f in FILES:
    print(f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]}  {os.path.relpath(f, T)}")
