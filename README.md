# CognoRise Infotech | Three AI projects

Open analysis.ipynb inside each folder in VS Code or Jupyter to see the saved charts and results. Each model.py is the equivalent Python source. CSV files contain model outputs.

## Reproduce on Windows with Python 3.12

Run from this directory in PowerShell with curl.exe available. The first download requires internet access.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python fetch.py
.\.venv\Scripts\python build.py 01_students 02_sentiment 03_receipts
```

You can also open one notebook, choose the virtual environment and run all cells from the notebook directory. Edit model.py and findings.md before rebuilding. The build replaces saved notebooks. Raw datasets and the virtual environment are excluded from the package.

## Data sources

1. [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
2. [IMDb 50K reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
3. [SROIE boxes and keys](https://github.com/zzzDavid/ICDAR-2019-SROIE/tree/master/data), records 000 to 119.

Check dataset terms before republishing examples. The deck also lists GitHub publication, LinkedIn posting and a demonstration video of at least 30 seconds as separate internship steps.
