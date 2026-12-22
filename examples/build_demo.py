"""Copy the trustdial package next to the demo page so the browser can load it.

    python examples/build_demo.py

The copy in docs/demo/trustdial/ must stay identical to src/trustdial/;
tests/test_demo.py fails if it drifts.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src, dst = ROOT / "src" / "trustdial", ROOT / "docs" / "demo" / "trustdial"
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
files = sorted(p.name for p in src.glob("*.py"))
for name in files:
    shutil.copy2(src / name, dst / name)
(dst / "FILES.txt").write_text("\n".join(files) + "\n")
print(f"copied {len(files)} files to {dst.relative_to(ROOT)}")
