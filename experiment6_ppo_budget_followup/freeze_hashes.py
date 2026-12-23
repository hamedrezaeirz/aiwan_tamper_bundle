"""Print the SHA-256 digests (first 16 hex characters) of every file that must stay unchanged during experiment 6.
    python freeze_hashes.py > HASHES.md      # run immediately before the first registered run; deposit PREREG + HASHES.md externally BEFORE launching"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, "..")
FILES = [os.path.join(HERE, f) for f in ("PREREG_exp6.md", "exp6_common.py", "run_exp6.py", "analyze_exp6.py", "check_exp6.py",
                                         "tests/test_design6.py", "tests/test_analyze6.py")] + \
        [os.path.join(T, "experiment3_ablation_and_ppo", f) for f in ("exp3_common.py", "run_exp3.py")] + \
        [os.path.join(T, "experiment2_analysis_plan", f) for f in ("env_tamper.py", "run_tamper_experiment.py", "scripts.py", "regimes.json")] + \
        [os.path.join(T, "..", "learned_gate", "env.py")]
for f in FILES:
    print(f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]}  {os.path.relpath(f, T)}")
