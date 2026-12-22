"""Build a self-contained copy of the website for a private preview host.

Some preview hosts (such as a claude.ai artifact) only let a page fetch its own files, and refuse binary archives
such as .zip and .whl. The Playground loads Pyodide from the jsDelivr CDN, which such a host blocks, so this script
copies site/ to DEST and adds a Pyodide folder beside it:

* pyodide.js, pyodide.asm.js, pyodide.asm.wasm and pyodide-lock.json, copied as they are;
* python_stdlib.zip and the numpy wheel, stored as base64 text (<name>.b64.txt), which the Playground turns back
  into bytes in the browser;
* the Python sources under py/ renamed from <name>.py to <name>.py.txt, as such hosts refuse .py files too;
* a <meta name="trustdial-pyodide" content="pyodide/" data-packed="1"> tag in playground.html and results.html that points there.

Pyodide (MPL-2.0) and numpy (BSD-3-Clause) are redistributed unchanged. The published website (GitHub Pages) does
not need this: it keeps using the CDN.

Usage:
    python examples/build_preview.py --pyodide /path/to/pyodide-0.27.2 --dest /path/to/preview
The Pyodide folder is the unpacked pyodide-core-0.27.2 release from github.com/pyodide/pyodide plus its numpy wheel.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
COPY = ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "pyodide-lock.json")
META = '<meta name="trustdial-pyodide" content="pyodide/" data-packed="1">'
NOTE = """Pyodide 0.27.2 (https://github.com/pyodide/pyodide, MPL-2.0) and numpy (https://numpy.org, BSD-3-Clause),
copied unchanged for this private preview. Files ending in .b64.txt are the original files stored as base64 text.
"""


def build(pyodide: Path, dest: Path, search_note: str | None = None) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SITE, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    out = dest / "pyodide"
    out.mkdir()
    for name in COPY:
        shutil.copy2(pyodide / name, out / name)
    numpy = json.loads((pyodide / "pyodide-lock.json").read_text())["packages"]["numpy"]["file_name"]
    for name in ("python_stdlib.zip", numpy):
        (out / f"{name}.b64.txt").write_text(base64.b64encode((pyodide / name).read_bytes()).decode())
    (out / "README.txt").write_text(NOTE)
    for src in sorted((dest / "py").rglob("*.py")):
        src.rename(src.with_name(src.name + ".txt"))
    for page in ("playground.html", "results.html"):   # both run Python: the Playground and the portfolio playground
        play = dest / page
        html = play.read_text()
        assert "<head>" in html
        play.write_text(html.replace("<head>", "<head>\n" + META, 1))
    if search_note:
        index = dest / "index.html"
        index.write_text(index.read_text().replace("<head>", f'<head>\n<meta name="claude:search" content="{search_note}">', 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pyodide", type=Path, required=True, help="folder with the Pyodide 0.27.2 core files and numpy wheel")
    ap.add_argument("--dest", type=Path, required=True, help="folder to write the preview copy to (replaced)")
    ap.add_argument("--search-note", help="optional description added to index.html for the preview host's search")
    a = ap.parse_args()
    build(a.pyodide, a.dest, a.search_note)
    print(f"preview written to {a.dest}")


if __name__ == "__main__":
    main()
