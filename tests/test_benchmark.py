"""Regression checks on the actual benchmark cells without downloading the corpus."""
from pathlib import Path
import contextlib
import io
import os
import tempfile
import unittest
import warnings

os.environ["MPLBACKEND"] = "Agg"
import nbformat
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = nbformat.read(Path(__file__).resolve().parents[1] / 'notebooks/01_original_framework.ipynb',4)
        nbformat.validate(doc)
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        path=cls.root/'articles_training.tsv'
        pd.DataFrame([{'content':f'Bài {i} về chủ đề {i%13} thể thao {i%41}',
                       'tags':f'khu vực {i%13},tin số {i%41},sách {i%2}'} for i in range(510)]).to_csv(path,sep='\t',index=False)
        cls.ns={}
        with warnings.catch_warnings(),contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore', ConvergenceWarning)
            for c in doc.cells:
                if c.cell_type!='code':
                    continue
                source=c.source.replace("WORK = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()",f"WORK = Path({str(cls.root)!r})")
                exec(compile(source,c.id,'exec'),cls.ns)
                if c.id=='config':
                    cls.ns.update(INPUT=path, SIZES=(35,45),RUN='cpu')

    def test_partition(self):
        a,b,c=[set(self.ns[s].text) for s in ('train','val','test')]
        self.assertTrue(a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c))
        self.assertEqual(len(a|b|c),510)

    def test_tags_stay_phrases(self):
        self.assertIn('khu vực 0', self.ns['ordered'])
        self.assertNotIn('vực',self.ns['ordered'])

    def test_train_only_vocabulary(self):
        from collections import Counter
        expected=Counter(t for tags in self.ns['train'].tags for t in tags)
        self.assertEqual(self.ns['freq'],expected)

    def test_monotone_coverage(self):
        self.assertTrue(self.ns['eda'].assignment_coverage.is_monotonic_increasing)
        self.assertTrue(self.ns['eda'].article_coverage.is_monotonic_increasing)

    def test_validation_cutoff(self):
        for row in self.ns['results']:
            grid=pd.read_csv(self.ns['out']/(row['model']+'_validation.csv'))
            self.assertAlmostEqual(row['threshold'],grid.loc[grid.val_micro_f1.idxmax(),'threshold'])

    def test_long_tail(self):
        for row in self.ns['results']:
            self.assertLessEqual(row['full_micro_f1'],row['f1_micro']+1e-10)
            self.assertTrue(0<=row['hamming']<=1)

    def test_exports(self):
        self.assertEqual(set(self.ns['table'].model),{'SGD','Logistic'})
        for name in ('comparison.csv','report.json','coverage.png','SGD_tags.csv','Logistic_tags.csv'):
            self.assertGreater((self.ns['out']/name).stat().st_size,0)

if __name__=='__main__':
    unittest.main()
