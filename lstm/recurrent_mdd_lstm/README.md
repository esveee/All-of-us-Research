# All of Us: recurrent-MDD-coded 90-day prediction (ever-MDD cohort)

Code-only package for running **inside the authorized All of Us Verily Researcher Workbench**. **No participant-level data are bundled**. Code uses the current workspace's `R2025Q4R6` and `processed_data` references. The old first-MDD run is **not modified**.

## Methods — read this first

* **Population:** All participants who have **at least one** recorded MDD diagnosis on any date in the accessible EHR, **and** an eligible Fitbit/EHR prediction landmark. All positive and negative windows, in ALL three partitions, come from those people. This is a *case-only, retrospectively selected* study, **not general-population MDD risk prediction**.
* **MDD event:** Default is **one event for each distinct calendar date** with any MDD descendant SNOMED code `370143000`. Same-day duplicate condition records are deduplicated. A date can be a subsequent code/visit for the *same underlying episode*. `--event-separation-days 90` instead uses only the first code of each sequence of MDD-coded dates separated by more than 90 days; neither definition proves episode remission and recurrence.
* **Landmarks:** Approx. every 30 days, from the 181st Fitbit day onwards. Each sequence includes the preceding **180 calendar days**, ending one day before the landmark date. The target is **at least one selected MDD code date in `(landmark, landmark + 90 days]`**. If none is present, label 0 **only when the EHR observation period supports the full 90-day follow-up**; otherwise omit the landmark. A positive event must be recorded within that EHR observation period. A landmark on or after earlier MDD can be either positive or negative.
* **Repeated person samples:** Multiple landmarks are allowed; **all windows of each participant stay in one split**. 70/15/15 train/val/test by person; strata use positive-ever vs negative-only and, when sufficiently frequent, repeated MDD-coded dates.
* **Eligibility:** age >=18, >=180 days since first Fitbit day, >=14 recorded Fitbit days during prior 180, >=1 recorded day during prior 90 and 30, >=365 days prior continuous EHR observation. **No requirement** for 30%/50% valid coverage of every modality by default; add `--min-coverage 0.3` during training for an explicitly different-cohort experiment.
* **Psychiatric exclusions (as of each landmark):** prior/equal bipolar, schizophrenia, schizoaffective. **Physical exclusions:** first-recorded fracture, MI, any stroke, TIA, heart failure, cancer in `[landmark−365d, landmark)`; future diagnoses are never used to exclude an earlier landmark. Uses exact SNOMED descendants from the earlier report's SQL; these are research phenotype approximations, not clinically validated definitions.
* **No time matching** of negative and positive landmark dates. This is the deliberate repeated-risk-set design. Use as-of calendar year and coverage sensitivity analyses later.

## Wearable inputs — exact `modality_features/` lists

17 per-day features: activity `steps`, `lightly_active_minutes`, `fairly_active_minutes`, `very_active_minutes`; sleep `sleep_minutes`, `sleep_deep_pct`, `sleep_light_pct`, `sleep_rem_pct`, `sleep_wake_minutes`, `sleep_efficiency`; HR `hr_mean_bpm`, `hr_sd_bpm`, `hr_p10_bpm`, `hr_p90_bpm`; HR zones `hr_zone_fat_burn_minutes`, `hr_zone_cardio_minutes`, `hr_zone_peak_minutes`. Exactly the same 17 base physiology fields as the Elastic Net baseline, which aggregates each feature to mean and SD (34 wearable summary inputs).

QC: steps valid at 100–99,999/day (otherwise whole activity modality is masked); main sleep valid at 180–900 minutes asleep (otherwise sleep modality is masked); HR readings valid 35–210 BPM, aggregate to **one mean per minute**, HR day valid with >=180 distinct usable minutes. HR zones are taken from `heart_rate_summary` source, not inferred from mean HR; minutes are valid when a zone summary exists **and** the HR day is valid (with individual unknown zones left missing). Nighttime percentages are `100 × stage minutes / minutes asleep`; unavailable source means missing percentage. `sleep_wake_minutes` follows `minute_wake` in the original source (not the older LSTM's `minute_awake`). Sleep efficiency is stored as a **0–1 ratio**.

**Nine demographic groups** from `modality_features/demographics.txt`: age at index (derived from birth year), sex at birth, BMI, race, ethnicity, education, marital status, health insurance, and 100-cigarette smoking history. The latter five require `observation` / `measurement` extraction. All time-dependent values are calculated **strictly before the landmark date**. Unlike the older Elastic Net notebook's "latest answer at any date" fallback, this implementation **does not use future survey or BMI values** to avoid leakage. Continuous BMI missing values are filled with the **training-set mean only**. Categorical responses are grouped according to `demographic_groupings.json` and one-hot encoded using training-set vocabulary. Nine groups do not mean nine one-hot columns.

The LSTM concatenates 7 information channels per physiological feature: standardized value, participant-relative deviation, relative-deviation-valid flag, valid-observation mask, log(1+days since last valid), never-observed flag, and recorded flag. Thus `180 × (17 × 7 = 119)` temporal inputs and a separate demographic vector, followed by a 64-dimensional LSTM hidden state, dropout, and linear binary logit. The cumulative personal baseline uses only **earlier valid days within the window** (minimum 5), never later dates.

## Step 1 — upload and install in the SAME Workbench

```bash
cd ~
unzip MDD_Ever_MDD_Recurrent_LSTM_Workbench.zip
cd recurrent_mdd_lstm
python -m pip install -r requirements.txt
python synthetic_tests.py
python disk_cache_integration_test.py  # Requires pyarrow; exercises bounded Parquet/SQLite
```

The synthetic test only tests local model logic, never accesses patient data.

## Step 2 — preflight reuse of November 17 Parquet (no new 68M-row Fitbit extraction)

```bash
python rebuild_recurrent_mdd.py --mode check
```

Default source existing processed dataset:

```
gs://processed-data-wb-slick-seed-9602/fitbit_mdd_cvd/reprocessed_runs/20261117T085033Z_f987a0cb
```

**Reuses** the old `fitbit_daily/` instead of recomputing activity and most sleep/HR features. **Still makes new BigQuery scans** of intraday HR (to recover HR SD), main-sleep `minute_wake`, HR-zone summaries, clinical MDD/other diagnoses, demographic survey and body measurements. That can cost substantial BigQuery credits, particularly the intraday HR scan. Existing files remain untouched.

## Step 3 — rebuild recurrent labels, restored features, demographics and cohort audit

```bash
python rebuild_recurrent_mdd.py --mode run --event-separation-days 0
python rebuild_recurrent_mdd.py --mode status
```

Use **`--event-separation-days 90`** as a different analysis with fewer separated event dates. `run` starts a separate BigQuery server-side job; `status` reports state and safe aggregate counts. **Do not rerun `run` while a prior job is active**. Output is a fresh folder at:

```
gs://processed-data-wb-slick-seed-9602/fitbit_mdd_cvd/recurrent_runs/<new_run_id>/
   fitbit_daily/
   prediction_landmarks/
   mdd_participant_status/
```

`mdd_participant_status` includes MDD-coded-date and >90-day-separated event counts, first coded date, first Fitbit day, first eligible landmark, and whether MDD predates either Fitbit or first eligible landmark. `prediction_landmarks` includes `prior_mdd_at_landmark`, `next_mdd_event_rank`, and diagnosis-count audit fields; those **audit fields are NOT model predictors**.

## Step 4 — run LSTM (Tesla T4) and save participant split & aggregates

After status prints `EXPORT COMPLETED SUCCESSFULLY`:

```bash
./launch_recurrent_lstm.sh start
# Follow progress:
tail -f recurrent_mdd_lstm_180d_90d_v1.log
```

To restart after a stopped VM, with the same workspace and run folder:

```bash
./launch_recurrent_lstm.sh resume
```

The launcher selects the **new recurrent run root from `.last_recurrent_mdd_job.json`** automatically and uses `--daily-cache sqlite` to avoid the earlier RAM exhaustion. It stores `latest.pt` after each completed epoch; it also stores `cohort_stats.json` (aggregate-only), `participant_splits.parquet` (**protected participant-level file, remains in Workbench GCS**), `history.json`, `best_lstm.pt`, and `summary.json` under `<new_run>/lstm_model_runs/recurrent_mdd_lstm_180d_90d_v1/`.

Default training: 20 epochs, T4 GPU if present, BCEWithLogitsLoss (unweighted), AdamW, batch 128, early stopping on validation AUPRC. Train negatives are randomly sampled **only from the MDD patient cohort**, up to 10 negatives per positive, while validation/test retain **all eligible landmark windows**. Set `MDD_TRAIN_NEG_RATIO=-1` before `start` to use all training negatives; don't mix results with sampled training. Output sigmoid scores will require recalibration because of negative sampling.

## Cohort audit output and disclosure control

The BigQuery `status` prints aggregate metrics including:

- All MDD patients in accessible EHR; MDD patients with Fitbit; MDD patients with >=2 distinct MDD dates; MDD patients with >=2 MDD periods separated by >90 days.
- First MDD coded before first Fitbit day; before first eligible landmark; MDD patients with eligible histories.
- Total positive/negative 90-day windows; positives for second or later MDD-coded events; positive/negative windows occurring after prior MDD.
- In `cohort_stats.json`, patient-stratified train/val/test counts, diagnosis recurrence counts, and participants with both positive and negative windows.

**All of Us small-cell rules:** user-visible and exported aggregate results suppress nonzero 1–20 cells. Don't publish exact counts that could reveal a suppressed small cell, and never move protected person rows or split assignments outside authorized Workbench.

## Interpretation and caveats

- The 90-day outcome is **another EHR-recorded MDD code**, not proven symptom onset or clinical recurrence.
- Cohort membership depends on having an MDD code at *any date*, potentially in the future relative to an earlier anchor. **Do not describe these values as prospective general-population risks.**
- Negative landmarks after prior MDD may reflect treatment, remission, or simply gaps in healthcare encounters. Encounter frequency and source differences are possible confounders.
- Repeated windows overlap and are correlated. Keep participant-disjoint splits and use participant-clustered bootstrap for final confidence intervals.
- No observed patient metrics are included; everything in this ZIP is code and synthetic tests. Full BigQuery source/schema validation and real-data execution must occur inside Workbench.
