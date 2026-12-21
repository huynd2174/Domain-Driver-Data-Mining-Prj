"""Build notebooks/*.ipynb from the percent-format sources in notebooks/_source/.

The ``# __EMBED_VNNEWS__`` marker is replaced by a cell that recreates the
``vnnews`` package inside the kernel when it cannot be imported, so the
notebook also runs when it is uploaded to Kaggle on its own (single source of
truth stays in ``src/vnnews``).

Usage: python scripts/build_notebook.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "notebooks" / "_source"
PKG = ROOT / "src" / "vnnews"


def embed_cell() -> str:
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(PKG.glob("*.py"))}
    # ship the stopword list with the embedded package so the n-gram EDA works on Kaggle
    for sw in ("vietnamese-stopwords.txt", "vietnamese-stopwords-dash-custom.txt"):
        files[sw] = (ROOT / "vietnamese-stopwords" / sw).read_text(encoding="utf-8")
    payload = json.dumps(files, ensure_ascii=False)
    return (
        "# Fallback for a stand-alone upload: recreate the `vnnews` package if it is not importable.\n"
        "try:\n"
        "    import vnnews  # noqa: F401\n"
        "except ImportError:\n"
        "    import json as _json\n"
        "    _root = Path('/kaggle/working/src' if Path('/kaggle/working').exists() else 'vnnews_embedded')\n"
        "    (_root / 'vnnews').mkdir(parents=True, exist_ok=True)\n"
        f"    for _name, _code in _json.loads({payload!r}).items():\n"
        "        (_root / 'vnnews' / _name).write_text(_code, encoding='utf-8')\n"
        "    sys.path.insert(0, str(_root.resolve()))\n"
        "    print('vnnews recreated in', _root)\n"
    )


def parse(source: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbf.v4.new_markdown_cell(text))
        else:
            if text.strip().startswith("# __EMBED_VNNEWS__"):
                text = embed_cell()
            cells.append(nbf.v4.new_code_cell(text))

    for line in source.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def build(src: Path) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = parse(src.read_text(encoding="utf-8"))
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    out = ROOT / "notebooks" / f"{src.stem}.ipynb"
    nbf.validate(nb)
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    targets = [Path(a) for a in sys.argv[1:]] or sorted(SRC_DIR.glob("*.py"))
    for t in targets:
        print("built", build(t).relative_to(ROOT))
