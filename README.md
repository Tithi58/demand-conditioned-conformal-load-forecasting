# Demand-conditioned conformal prediction for household electricity forecasting

This repository evaluates seven interval methods on 20 REFIT households at 1, 6 and 24 hours, then evaluates one-hour transfer and local learning on the UCI household. It also tests the sensitivity of the conclusions to outcome times at the internal training boundaries.

Start with [the sensitivity results](RESULTS.md) or inspect the aggregate [reference results](reference/). Recreating the tables and checks requires the public datasets. No third-party meter data, trained models or observation-level forecasts are included.

## Environment

The verification run used Linux, Python 3.12.16, LightGBM 4.6.0, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1 and Matplotlib 3.10.8. The code runs on a CPU. Create a separate Python 3.12 environment at the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. Run the tests with assertions enabled. No external data is needed for the tests.

## Obtain the data

1. Visit the [University of Strathclyde REFIT record](https://pureportal.strath.ac.uk/en/datasets/refit-electrical-load-measurements-cleaned/). Choose `Processed_Data_CSV.7z` and extract it into `data/refit/` with a 7z-compatible program. Expect 20 files named `House_1.csv` through `House_21.csv`, excluding 14. The input uses the Time and Aggregate columns, with power in watts. Use the same processed archive edition across runs.
2. Download [Individual Household Electric Power Consumption from UCI](https://archive.ics.uci.edu/dataset/235/individual%2Bhousehold%2Belectric%2Bpower%2Bconsumption) and save the ZIP as `data/uci.zip`. The program reads `household_power_consumption.txt` inside it. Keep the file compressed.
3. Keep input data and generated caches outside version control. All example paths below are covered by the included ignore rules.

The reference data preparation uses the arithmetic mean of valid REFIT readings per clock hour. It combines chunk sums and counts before division and inserts missing clock hours. UCI uses Global_active_power in kW and requires 60 valid minute readings. Both use the supplied local timestamps. No interpolation is performed. The expected REFIT grid has 261,064 rows, 29,094 missing readings, 201,760 eligible one-hour origins and 197,467 common origins. UCI has 31,539 eligible one-hour origins and 6,308 test observations.

## Reproduce the analysis

From the project root, run the following commands.

```bash
python run.py --raw-dir data/refit --uci data/uci.zip --output artifacts --workers 2
python verify.py artifacts/summary
```

If an hourly REFIT file is already available, replace `--raw-dir data/refit` with `--hourly data/refit_hourly.csv`. The hourly file must be a complete hourly grid per household with columns Time, Household and Aggregate in watts. The original research backup ZIP, containing `Input_Data/Original_REFIT_Hourly.csv`, is also accepted by `--hourly`. The code reads the hourly input only. It does not use archived predictions to produce the results.

The reference run starts from the archived hourly REFIT data and original UCI minute ZIP. The REFIT conversion from processed sub-hourly readings has a synthetic cross-chunk test. Its full public source archive was unavailable for the verification run. Use the row checks above to detect a different release or timestamp interpretation.

The full analysis trains 120 four-model REFIT sets and three external four-model sets. Use one worker for lower memory use or increase workers to fit independent folds concurrently. If interrupted, add `--resume` to the same command. Completed REFIT fits are reused when the inputs and code signature agree. Other stages run again. Choose a fresh output folder when the data or model settings change. Keep the default two threads for the REFIT point and scale models. A one-thread diagnostic can be run separately with `--threads 1`. The quantile models and external one-hour models use one thread. Small numerical differences can affect tree splits across thread counts, libraries or hardware.

## Outputs

- `artifacts/run.json` records input checksums, package versions, thread settings and completion status.
- `artifacts/summary/tables/` contains Tables 4–9 under the original design. Table 4 matches the historical baselines at each horizon. Tables 5–7 use all eligible interval origins. Table 8 uses the common transfer-defined Q4. Table 9 uses equal household weights. Results are rounded once for display.
- `artifacts/summary/figures/` contains four numerical plots corresponding to Figures 2–5. The conceptual workflow diagram is outside the numerical pipeline.
- `artifacts/summary/q4_gains.csv` and `holm_comparison.csv` compare inferential results across designs. `transfer_q4_gain_pp.csv` reports percentage points. Other interval and bootstrap files store raw proportions unless a unit is specified.
- `artifacts/runs/` holds private prediction arrays, all seven methods, 7,140 sensitivity rows for the original analysis, 180 interval repair rows, split counts, per-household metrics and bootstrap results. In `boundaries.csv`, each row represents a source household, held-out home, horizon and internal boundary. Repeated folds share source observations.
- `verify.py` checks the numerical CSVs in `reference/` within absolute and relative tolerances of 1e-10. Differences remain visible for investigation. Image files are excluded from numerical checks.

## Statistical design

Twenty chronological leave-one-household-out folds use a cutoff at the start of each target home's final 20% of valid one-hour observations. Source households contribute common origins with the 24-hour label strictly before that cutoff. The source split is 60% training, 20% scale estimation and 20% calibration by time within each home. The pooled model can see different calendar dates in different source homes. Both designs use the same target cutoff.

- **Original** uses the source partitions as defined by forecast origin.
- **Purged** drops training and scale rows when the outcome time at horizon k reaches or exceeds the next segment's first origin in the same source home. The original cut points and calibration indices remain fixed. Different source homes are not forced onto one shared calendar boundary.
- **Fixed Q4** evaluates the purged forecasts on the exact high-demand hours of the original model. This separates model changes from changes in Q4 membership. There is no third REFIT refit.

Four LightGBM models predict power, absolute error, the 5th percentile and the 95th percentile. The point and quantile models use 500 estimators and the scale model uses 300. All have 31 leaves, a learning rate of 0.05 and seed 42. Point and scale use feature sampling of 0.8, with row sampling inactive. The scale is clipped below at 0.01 kW and then increased by 0.01 kW. The finite-sample conformal threshold uses rank ceil((n+1)(1−α)) with α of 0.10, split equally between tails for asymmetric intervals. Group sizes below 100 use a global correction. Primary inversions use the midpoint.

Calibration groups use pooled calibration prediction cutoffs. Retrospective Q4 ranks test predictions within a held-out home and horizon, breaking ties in time order. The external protocols share Q4 hours defined by the transferred model. The original and purged transfer fits use different internal source splits. The local model retains its original strict temporal separation in every comparison.

Two-sided household-paired Wilcoxon tests use 12-decimal paired differences and exclude zero differences from the ranks. Each design uses the same 72-test Holm family for conformal comparisons and a separate 8-test family for point RMSE. Additional designs are sensitivity checks. A changed significance decision is not itself a test of the difference between designs. The transfer analysis resamples paired calendar blocks of 7 and 14 days, anchored to the first test date, using 5,000 draws per length seeded with 42 plus the block length. The intervals are pointwise. The external results describe one household.

## Data sources

- Murray, Stankovic and Stankovic (2017). [REFIT dataset description, Scientific Data](https://doi.org/10.1038/sdata.2016.122). The processed files are distributed via the University of Strathclyde record linked above.
- Hébrail and Bérard. [Individual Household Electric Power Consumption, UCI Machine Learning Repository](https://doi.org/10.24432/C58K54).

The data providers retain their own terms. This repository contains no redistributed input datasets.
