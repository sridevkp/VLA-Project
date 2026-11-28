import os

# Storage safeguards: tests run on tmpfs/small dirs; keep production defaults
# but do not fail test fixtures on low disk. Compression is opt-in in prod.
os.environ.setdefault("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "0")
os.environ.setdefault("VLAROBOT_EVIDENCE_COMPRESS", "0")
