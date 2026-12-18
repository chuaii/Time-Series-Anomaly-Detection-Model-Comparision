# Forecasting vs. Reconstruction with FITS

EECS 6412 Data Mining · York University · Fall 2026

Abhishek Amin, Huayi Chen and Parattakorn Kamlangdee

We compare Forecast-FITS, Reconstruction-FITS, KAN-AD, Recon-LastPos and Persistence on NAB and UCR. Forecast-FITS detected more events than Reconstruction-FITS on both datasets. It also raised more false alarms on UCR.

## Reproduce the results

[Download the ZIP](https://github.com/stoicduck04/Time-Series-Anomaly-Detection-Model-Comparision/archive/refs/heads/main.zip), extract it and open a terminal in the repository root. Use a fresh Python 3.10 environment.

```bash
cd Final
python -m pip install -r requirements.txt
python evaluate.py
```

After installation, the last command works offline. It uses the [archived metrics](Final/reference) to generate 11 CSV files without training. Open the folder printed in the terminal under `Final/outputs/FITS_final/`.

| Report | Output files |
| --- | --- |
| Tables 3 and 4 | `seed_stability.csv` for averages and `by_seed.csv` for individual seeds |
| Table 5 | `paired.csv` for differences and 95% confidence intervals |
| Figures 3 and 4 | `budget_summary.csv`, `budget_directions.csv`, `ucr_length.csv` |
| Tables D1–D5, in order | `partitions.csv`, `main.csv`, `edge_summary.csv`, `alarms.csv`, `thresholds.csv` |

Select `NAB` and `UCR_common` for the main comparison. The latter covers the 203 series shared with KAN-AD. Use `UCR_full` for all 250 UCR series. The files label Reconstruction-FITS as `Reconstruction`.

## Run the notebooks

Run `python -m jupyterlab` from `Final/`. Use a fresh kernel for each notebook, change the first code cell and run all cells.

**Small example.** Open [FITS_NAB_UCR.ipynb](Final/FITS_NAB_UCR.ipynb) with the defaults to train on three NAB and two UCR series at seed 42. Set `DATASETS = ['NAB']` to skip the 184 MB UCR download. For offline replay, set `REPLAY = True`.

**Full comparison.** A GPU is recommended.

1. In [KANAD_NAB_UCR.ipynb](Final/KANAD_NAB_UCR.ipynb), set `RUN_ALL = True`. This replaces scores in `KAN-AD/` for seeds 42, 43 and 44. The last cell compares them with archived FITS results. To repeat only that comparison, run `python evaluate.py --kan-dir KAN-AD`.
2. In the FITS notebook, use the settings below. For FITS and controls alone, skip step 1 and set `KAN_DIR = None`.

```python
REPLAY = False
RUN_ALL = True
DATASETS = ['NAB', 'UCR']
SEEDS = [42, 43, 44]
RUN_BUDGET = True
KAN_DIR = Path('KAN-AD')
```

<details>
<summary>Using Google Colab</summary>

Open the notebook from GitHub and run this setup cell first in a new runtime. Keep the KAN-AD scores in the same working directory when you switch notebooks.

```python
!git clone --depth 1 https://github.com/stoicduck04/Time-Series-Anomaly-Detection-Model-Comparision.git /content/tsad
%cd /content/tsad/Final
%pip install -q -r requirements.txt
```

</details>

## Data and sources

[series_data.py](Final/series_data.py) downloads [NAB](https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140) and the [UCR archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip) as needed. We use the original UCR filename intervals, including both endpoints, for every model. [evaluate.py](Final/evaluate.py) applies the same metrics to all methods without point adjustment.

We adapted [FITS](https://github.com/VEWOXIC/FITS/blob/d040bb015b6299da26d879b90dd19c80fb72c160/AD/FITS.py) ([Apache 2.0](Final/LICENSE-FITS.txt)) and [KAN-AD](https://github.com/CSTCloudOps/KAN-AD) ([MIT](Final/LICENSE-KAN-AD.txt)). The [midterm notebooks](Midterm) cover NAB.
