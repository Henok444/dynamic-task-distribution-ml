import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELING = ROOT / "modeling"
for p in (str(ROOT), str(MODELING)):
    if p not in sys.path:
        sys.path.insert(0, p)
