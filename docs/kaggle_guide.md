# Running the notebook on Kaggle

The main notebook `notebooks/00_complete_analysis.ipynb` is CPU-only and needs no API key or internet
access. It has **not been published to Kaggle** by the author yet; the steps below describe how to run it.

## 1. Attach the data

The course dataset is not redistributed in this repository. On Kaggle it already exists as a private or
public dataset uploaded by the team (for example `dddm-dataset-public`). Attach it with
**Add Input → Datasets**. The notebook searches every folder below `/kaggle/input/` (up to four levels
deep) for `articles_training.tsv` and `articles_testing.tsv`, so the dataset slug does not matter.

To use a different location set an environment variable in the first cell:

```python
import os; os.environ["VNNEWS_DATA_DIR"] = "/kaggle/input/<your-dataset>"
```

## 2. Upload the notebook

**File → Import Notebook** and choose `notebooks/00_complete_analysis.ipynb`. The notebook carries an
embedded copy of the `vnnews` package (cell 3), so `src/` does not need to be uploaded. If you attach the
whole repository as a dataset instead, the notebook imports `src/vnnews` directly.

## 3. Settings

* Accelerator: **None (CPU)**. Nothing in the main notebook uses a GPU.
* Internet: off is fine.
* Persistence: not needed.

## 4. Run

* Quick check: set `FAST_MODE = True` in the setup cell (12,000-article sample, 1,000 labels).
* Full run: `FAST_MODE = False` (all de-duplicated articles, 3,000 labels).

Outputs are written to `/kaggle/working/outputs/` (`figures/*.png`, `metrics/*.csv|json`,
`unlabelled_test_predictions.tsv`).

## 5. Optional GPU notebook

`notebooks/01_gpu_deep_learning.ipynb` (TextCNN and PhoBERT) needs **GPU T4/P100** and internet for the
PhoBERT weights. It is an optional experiment and was not executed by the author (see its header).
