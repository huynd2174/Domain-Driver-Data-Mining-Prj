"""Exercise the standalone notebook with artificial fixtures and no external data."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import nbformat
import pandas as pd

os.environ["MPLBACKEND"] = "Agg"
BOOK = Path(__file__).resolve().parents[1] / "notebooks/00_complete_analysis.ipynb"
CELLS = nbformat.read(BOOK, as_version=4).cells


def execute(root, mode="auto", use_input=True):
    scope = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in CELLS:
            if cell.cell_type != "code":
                continue
            source = cell.source.replace("/kaggle/input", str(root / "input"))
            source = source.replace("/kaggle/working", str(root / "working"))
            exec(compile(source, cell.id, "exec"), scope)
            if cell.id == "config":
                scope.update(MODE=mode, WORK=root / "working")
            if not use_input and cell.id == "read":
                break
    return scope


class TestNews(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "input"
        self.data.mkdir()
        self.helpers = execute(self.root, mode="demo", use_input=False)
        self.fixture = self.helpers["read_articles"](None)

    def test_clean_and_multilingual_tags(self):
        raw = pd.DataFrame({"text": ["  X ", "x", "y", "Y", "z", " "],
                            "tags": ["Hà Nội, xe", "xe,Ha\u0300 Nô\u0323i", "a", "b", "", "z"]})
        kept, audit = self.helpers["clean"](raw)
        self.assertEqual(kept.tags.tolist(), [("hà nội", "xe")])
        self.assertEqual(audit, dict(input_rows=6, duplicate_rows=1, invalid_rows=2,
                                     conflicting_rows=2, unique_kept=1))

    def test_kaggle_discovery_and_holdout(self):
        raw = self.data / "dddm-dataset-public/articles_training.tsv"
        pre = self.data / "dataset/train_data_preprocessed_1130pm_12_12.csv"
        test = self.data / "test-cnn-data/train.csv"
        for path in (raw, pre, test):
            path.parent.mkdir()
        fixture = self.fixture.rename(columns={"text": "content"})
        fixture.to_csv(test, index=False)
        with self.assertRaises(FileNotFoundError):
            execute(self.root)
        fixture.rename(columns={"content": "preprocessed_content", "tags": "preprocessed_tags"}
                       ).to_csv(pre, index=False)
        self.assertEqual(self.helpers["training_paths"]([self.data]), [pre])
        fixture.to_csv(raw, index=False, sep="\t")
        result = execute(self.root)
        self.assertEqual(result["path"], raw)
        self.assertFalse(set(result["train"].text) & set(result["test"].text))
        self.assertFalse(set(result["val"].text) & set(result["test"].text))
        self.assertEqual(result["cutoff"], result["grid"].iloc[result["grid"].micro_f1.argmax()].cutoff)
        for file in ("training.png", "per_tag.csv", "run.json", "test_metrics.csv"):
            self.assertGreater((result["out"] / file).stat().st_size, 0)
        raw.unlink()
        self.assertEqual(execute(self.root)["path"], pre)

    def test_schema_and_demo(self):
        nbformat.validate(nbformat.read(BOOK, as_version=4))
        result = execute(self.root, "demo")
        self.assertEqual(result["run"], "demo")
        self.assertEqual(result["report"]["split_sizes"], [84, 18, 18])
        self.assertTrue(result["scores"].notna().all().all())


if __name__ == "__main__":
    unittest.main()
