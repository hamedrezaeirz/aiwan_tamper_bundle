"""freeze_bundle.py -- digests of the bundle's own files (the two experiment folders have their own HASHES.md):  python freeze_bundle.py > BUNDLE_HASHES.md"""
import hashlib, os
here = os.path.dirname(os.path.abspath(__file__))
print("# SHA-256 of the bundle files")
for f in ("PREREG_bundle.md", "run_bundle.sh", "freeze_bundle.py", "verify_pilot.py"):
    print(f"{hashlib.sha256(open(os.path.join(here, f), 'rb').read()).hexdigest()}  {f}")
