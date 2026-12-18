# Forecasting vs. Reconstruction with FITS for Univariate Time Series Anomaly Detection

EECS 6412 Data Mining · York University · Fall 2026

Abhishek Amin, Huayi Chen and Parattakorn Kamlangdee

Can we detect an anomaly as soon as a new observation arrives? We compare one-step Forecast-FITS with Reconstruction-FITS, KAN-AD, Recon-LastPos and a last-value predictor. Forecast-FITS detected more events than Reconstruction-FITS on both datasets. On NAB, this came with lower average precision. On UCR, it also raised more alarms outside the labelled events.

## Reproduce the report

[Download the repository](https://github.com/stoicduck04/Time-Series-Anomaly-Detection-Model-Comparision/archive/refs/heads/main.zip) and extract it, or clone it with Git. Open a terminal at the repository root. Use Python 3.10 or 3.11 in a fresh environment.

```bash
cd Final
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
```

After installation, these commands work offline. The evaluator reads [reference](Final/reference), checks the series, seeds and thresholds, and writes 11 CSV files to a new folder under `outputs/FITS_final/`. The tests compare those calculations with the [saved results](Final/results). Replay uses archived metrics. To generate point-by-point scores, follow the training instructions below.

If you only need the numbers, open [seed_stability.csv](Final/results/seed_stability.csv) and [paired.csv](Final/results/paired.csv). The following AP values are means across three seeds.

| Dataset | Reconstruction-FITS | Forecast-FITS | KAN-AD |
| --- | ---: | ---: | ---: |
| NAB, 47 positive test series | 0.271 | 0.218 | 0.180 |
| UCR, 203 common series | 0.119 | 0.125 | 0.107 |

## Run the notebooks

Run `python -m jupyterlab` from `Final/`. Keep the Python files and `reference/` beside the notebooks. Start each notebook with a fresh kernel and run the cells in order. The FITS experiments used Python 3.10.21, PyTorch 2.5.1+cu121 and an RTX 4070. A CPU works for replay and small examples. Full training can take several hours, and results can vary with hardware.

| Notebook | Purpose |
| --- | --- |
| [FITS_NAB_UCR.ipynb](Final/FITS_NAB_UCR.ipynb) | Combined comparison. Set `REPLAY = True` to reproduce the archived tables and plot. |
| [KANAD_NAB_UCR.ipynb](Final/KANAD_NAB_UCR.ipynb) | Train KAN-AD, export scores and compare a full run with archived FITS results. |
| [FITS_NAB_UCR_Only.ipynb](Final/FITS_NAB_UCR_Only.ipynb) | Standalone FITS and controls. Its UCR tables cover all 250 series. Use the combined notebook for the 203-series comparison. |

**Small example.** The default settings use three NAB series and two UCR series at seed 42. Run the combined notebook alone to try FITS. To include KAN-AD, run its notebook first and set `KAN_DIR = Path('outputs/kan_demo')` in the combined notebook. Set `DATASETS = ['NAB']` in either FITS notebook to skip the UCR download.

**Full comparison.** In the KAN-AD notebook set `RUN_ALL = True`. It trains on 58 NAB and 203 UCR series, writes scores for seeds 42, 43 and 44 under `KAN-AD/`, and evaluates all three seeds. A full run replaces the selected score files. Change `ROOT` if you need to keep another run. To repeat only the comparison with archived FITS results, run this from `Final/` after exporting all scores.

```bash
python evaluate.py --kan-dir KAN-AD
```

To retrain FITS as well, use these settings in the combined notebook. Leave `KAN_DIR = None` if you only need FITS and the two controls.

```python
REPLAY = False
RUN_ALL = True
DATASETS = ['NAB', 'UCR']
SEEDS = [42, 43, 44]
RUN_BUDGET = True
KAN_DIR = Path('KAN-AD')
```

**Colab.** Open a notebook from GitHub. In a new cell before the first import, run the following once per runtime. Use the same runtime for both models or copy the exported score folder into the second runtime. Download the outputs before closing the session.

```python
!git clone --depth 1 https://github.com/stoicduck04/Time-Series-Anomaly-Detection-Model-Comparision.git /content/tsad
%cd /content/tsad/Final
%pip install -q -r requirements.txt
```

## Data and evaluation

[series_data.py](Final/series_data.py) downloads missing data into `Final/data/raw/`. Raw data, checkpoints and individual score arrays are excluded from Git.

* [NAB](https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140) uses chronological 30% training, 20% validation and 50% test splits. Both endpoints of each interval in `combined_windows.json` count. We report detection metrics on 47 positive series and false positives per 1,000 test points on the other 11.
* The [UCR archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip) is about 184 MB. We split each official training prefix 80/20 and keep the original test split. The [ID map](Final/reference/ucr_name_map.csv) matches 203 [CSTCloudOps series](https://github.com/CSTCloudOps/datasets/tree/0c6dfa195a5af8ef75938bc1ca6b870e49c7b14a/UTS/UCR) to the official files. Their values match, but the supplied labels omit the first point of each event. All methods now read the original one-based inclusive filename intervals, including both single-point events. This gives 36,502 positive test points on the common set.
* [metrics.py](Final/metrics.py) flags scores strictly above the validation quantile (0.99 for the main results). Point F1 uses the original binary predictions without point adjustment. Event F1 uses one-to-one matching between overlapping alarm and event intervals. Strict Top-1 and Top-1 within 100 points are fractions.
* [evaluate.py](Final/evaluate.py) computes each seed's macro average, then reports the mean and sample SD across seeds. For paired differences we average within each series first and bootstrap the paired series 10,000 times with seed 6412. Persistence is deterministic (seed 0). Recon-LastPos uses three seeds on NAB and only seed 42 on UCR.

### Import existing KAN-AD scores

For each series and seed, save one finite score per validation and test point in chronological order. Use both `_val.npy` and `_test.npy`. The importer accepts either layout below. Keep only one complete pair for each series.

| Dataset | Current example | Earlier export accepted by the importer |
| --- | --- | --- |
| NAB | `NAB/seed42/realKnownCause/nyc_taxi_val.npy` | `NAB/seed42/realKnownCause__nyc_taxi_val.npy` |
| UCR | `UCR/seed42/109_1sddb40_test.npy` | `UCR/seed42/1sddb40_test.npy` |

[kanad.py](Final/kanad.py) uses the preceding 96 standardised differences to score the first target of each split. The exporter checks target indices. The importer checks shapes and finite values. Length alone cannot detect a shift in external scores. A full comparison reads 1,566 arrays. The archive contains 7,740 FITS and control records and 2,349 KAN-AD records across three quantiles. We recalculated KAN-AD metrics from the exported arrays, including all 203 UCR series for each seed.

## Find a result

| Report | Output in Final/results |
| --- | --- |
| Tables 3 and 4 | [Three-seed results](Final/results/seed_stability.csv) and [individual seeds](Final/results/by_seed.csv). Select `NAB` and `UCR_common`. |
| Table 5 | [Paired differences and 95% intervals](Final/results/paired.csv). Select Forecast-FITS minus Reconstruction. |
| Figure 3 and Section 6.3 | [Training budgets](Final/results/budget_summary.csv) and [changes between budgets](Final/results/budget_directions.csv) at seed 42. |
| Figure 4 | [UCR event length groups](Final/results/ucr_length.csv) |
| Tables D1 and D2 | [Partition counts](Final/results/partitions.csv) and [seed 42 plus Persistence](Final/results/main.csv) for `UCR_full` |
| Tables D3, D4 and D5 | [Edge errors](Final/results/edge_summary.csv), [alarm counts](Final/results/alarms.csv) and [threshold sensitivity](Final/results/thresholds.csv) |

The CSV files use `Reconstruction` for Reconstruction-FITS. Empty cells indicate an inapplicable metric or an SD with only one run. The [AP plot](Final/results/comparison.png) shows seed 42 and Persistence. For the taxi example in Figure 2, use the full KAN-AD export and open the score arrays under `series/NAB/realKnownCause/nyc_taxi/` in the new combined output folder. The small demo processes fewer NAB series, which changes the KAN-AD random number sequence.

## Earlier work and sources

The [midterm FITS](Midterm/FITS_NAB.ipynb) and [midterm KAN-AD](Midterm/KANAD_NAB.ipynb) notebooks cover NAB. The final experiments add UCR, causal forecasting, control models and the shared evaluation.

We adapted [FITS](https://github.com/VEWOXIC/FITS/blob/d040bb015b6299da26d879b90dd19c80fb72c160/AD/FITS.py) by Xu, Zeng and Xu ([Apache 2.0](Final/LICENSE-FITS.txt)) and [KAN-AD](https://github.com/CSTCloudOps/KAN-AD) by Zhou et al. ([MIT](Final/LICENSE-KAN-AD.txt)).
