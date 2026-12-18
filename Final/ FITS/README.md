# FITS on NAB and UCR
EECS 6412 | Standalone post-midterm experiments

Open FITS_NAB_UCR_Only.ipynb in Jupyter or Colab from the folder containing this file. Keep reference/ beside the notebook.

- To inspect existing results, open results/main.csv or results/comparison.png.
- To rebuild all tables from the archived metrics offline, set REPLAY = True in section 1 and run all cells.
- The defaults retrain three NAB and two UCR examples. These use cached datasets or download missing files. UCR needs the full archive (~184 MB).
- To train all series, set RUN_ALL = True, SEEDS = [42, 43, 44], RUN_BUDGET = True and REPLAY = False. New outputs go in timestamped folders under outputs/FITS_final/.
- The required Python packages and original FITS attribution are in the notebook. Raw data, weights and per-point arrays are excluded.

## Scope
Reconstruction and Forecast-FITS are trained independently. Recon-LastPos reuses reconstruction weights. Persistence is a deterministic baseline. The main results use seed 42 and validation q = 0.99. Seed 0 represents Persistence.

NAB uses 47 positive series for detection metrics and 11 normal series for false positives per 1,000 observations. UCR_full covers all 250 official series. Use this archive for full-dataset reporting only. Top-1 values are fractions.

## Files
- results/main.csv, by_seed.csv and seed_stability.csv contain main metrics, individual seeds and three-seed summaries.
- results/paired.csv reports paired differences and bootstrap intervals. The two trained models use within-series seed means.
- results/budget_summary.csv and budget_directions.csv compare limits of 10, 50, 100 and 200 epochs with patience 30.
- results/thresholds.csv, alarms.csv, edge_summary.csv and ucr_length.csv cover sensitivity, alarm intervals, validation errors and duration groups.
- reference/per_run.csv contains 7,740 metric rows. budget_runs.csv and edge_error.csv contain checkpoint and validation diagnostics.
- examples/ contains plots from demo runs. results/ contains full-dataset summaries.
