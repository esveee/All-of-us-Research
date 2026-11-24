-- AoU Registered Tier v9, recurrence-aware MDD landmark cohort.
-- Input `run_base_fitbit_daily` is a BigQuery external table configured by Python
-- against the November 17 processed Fitbit daily Parquet in the SAME workspace.
-- All data and outputs stay in Workbench GCS. No persistent BigQuery tables.
-- EVENT_SEPARATION_DAYS=0 (default): every DISTINCT recorded MDD date is an event.
-- EVENT_SEPARATION_DAYS>0: first record in each run separated by >N days from
-- the preceding MDD-coded date is an event. Does NOT establish clinical episodes.
-- Predictions use [index-180,index-1]; labels use (index,index+90].
DECLARE history_days INT64 DEFAULT 180;
DECLARE horizon_days INT64 DEFAULT 90;
DECLARE anchor_step_days INT64 DEFAULT 30;
DECLARE min_prior_ehr_days INT64 DEFAULT 365;
DECLARE min_recorded_days INT64 DEFAULT 14;
DECLARE event_separation_days INT64 DEFAULT {{EVENT_SEPARATION_DAYS}};
ASSERT event_separation_days >= 0 AS 'Event separation must be nonnegative';

-- 1. EHR phenotype concepts: exact source roots from the prior Elastic Net SQL.
CREATE TEMP TABLE phenotype_roots AS
WITH codes AS (
  SELECT 'MDD' AS outcome_type, '370143000' AS snomed UNION ALL
  SELECT 'BIPOLAR','13746004' UNION ALL
  SELECT 'SCHIZOPHRENIA','58214004' UNION ALL
  SELECT 'SCHIZOAFFECTIVE','68890003' UNION ALL
  SELECT 'FRACTURE','125605004' UNION ALL
  SELECT 'MI','22298006' UNION ALL
  SELECT 'STROKE_ANY','230690007' UNION ALL
  SELECT 'STROKE_ANY','422504002' UNION ALL
  SELECT 'STROKE_ANY','230706003' UNION ALL
  SELECT 'STROKE_ANY','230713003' UNION ALL
  SELECT 'TIA','266257000' UNION ALL
  SELECT 'HEART_FAILURE','84114007' UNION ALL
  SELECT 'CANCER','363346000'
)
SELECT DISTINCT c.outcome_type, v.concept_id AS root_concept_id
FROM codes c JOIN `{{CDR}}.concept` v ON v.concept_code=c.snomed
WHERE v.vocabulary_id='SNOMED' AND v.standard_concept='S'
  AND v.domain_id='Condition' AND v.invalid_reason IS NULL;
ASSERT (SELECT COUNT(DISTINCT outcome_type) FROM phenotype_roots)=10
  AS 'SNOMED phenotype root missing; inspect coding before processing';
CREATE TEMP TABLE phenotype_concepts AS
SELECT DISTINCT r.outcome_type, d.concept_id AS condition_concept_id
FROM phenotype_roots r
JOIN `{{CDR}}.concept_ancestor` a ON a.ancestor_concept_id=r.root_concept_id
JOIN `{{CDR}}.concept` d ON d.concept_id=a.descendant_concept_id
WHERE d.domain_id='Condition' AND d.standard_concept='S' AND d.invalid_reason IS NULL
UNION DISTINCT
SELECT outcome_type, root_concept_id FROM phenotype_roots;

-- 2. Keep ALL distinct MDD record dates, rather than MIN(date) per patient.
CREATE TEMP TABLE mdd_dates AS
SELECT DISTINCT co.person_id, co.condition_start_date AS event_date
FROM `{{CDR}}.condition_occurrence` co
JOIN phenotype_concepts p ON p.condition_concept_id=co.condition_concept_id
WHERE p.outcome_type='MDD' AND co.condition_start_date IS NOT NULL;
CREATE TEMP TABLE mdd_dated AS
SELECT person_id, event_date,
       LAG(event_date) OVER(PARTITION BY person_id ORDER BY event_date) AS previous_mdd_date
FROM mdd_dates;
CREATE TEMP TABLE mdd_ranked AS
SELECT person_id, event_date, previous_mdd_date,
  ROW_NUMBER() OVER(PARTITION BY person_id ORDER BY event_date) AS record_date_rank,
  SUM(IF(previous_mdd_date IS NULL OR
         DATE_DIFF(event_date,previous_mdd_date,DAY)>90,1,0))
       OVER(PARTITION BY person_id ORDER BY event_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
       AS episode_rank_90d,
  (previous_mdd_date IS NULL OR
   DATE_DIFF(event_date,previous_mdd_date,DAY)>event_separation_days) AS selected_event
FROM mdd_dated;
CREATE TEMP TABLE selected_mdd_events AS
SELECT person_id,event_date,
       ROW_NUMBER() OVER(PARTITION BY person_id ORDER BY event_date) AS event_rank
FROM mdd_ranked WHERE selected_event;
CREATE TEMP TABLE mdd_population AS
SELECT person_id, MIN(event_date) AS first_mdd_date,
  COUNT(*) AS n_mdd_recorded_dates,
  MAX(episode_rank_90d) AS n_mdd_episodes_90d
FROM mdd_ranked GROUP BY person_id;

-- 3. Select Fitbit only for EVER-MDD people. Base daily parquet is reused.
CREATE TEMP TABLE fitbit_base AS
SELECT b.* FROM run_base_fitbit_daily b JOIN mdd_population m USING(person_id);
CREATE TEMP TABLE fitbit_bounds AS
SELECT person_id,MIN(day) AS first_fitbit_day,MAX(day) AS last_fitbit_day,
       COUNT(*) AS n_fitbit_recorded_days
FROM fitbit_base GROUP BY person_id;

-- 4. Recover the 17 EXACT per-day wearable feature names from modality_features/.
-- Four activity columns & sleep minutes/stages already exist in base daily.
-- Missing fields to add: HR daily standard deviation, recorded wake-stage minutes,
-- and three Fitbit-provided heart-rate zone minute measures.
CREATE TEMP TABLE hr_minutes AS
SELECT h.person_id, CAST(h.datetime AS DATE) AS day,
       DATETIME_TRUNC(CAST(h.datetime AS DATETIME),MINUTE) AS minute_ts,
       AVG(SAFE_CAST(h.heart_rate_value AS FLOAT64)) AS bpm
FROM `{{CDR}}.heart_rate_intraday` h
JOIN fitbit_bounds b ON b.person_id=h.person_id
WHERE SAFE_CAST(h.heart_rate_value AS FLOAT64) BETWEEN 35 AND 210
  AND CAST(h.datetime AS DATE) BETWEEN b.first_fitbit_day AND b.last_fitbit_day
GROUP BY 1,2,3;
CREATE TEMP TABLE hr_sd_day AS
SELECT person_id, day, STDDEV_SAMP(bpm) AS hr_sd_bpm
FROM hr_minutes GROUP BY 1,2;
CREATE TEMP TABLE sleep_wake_day AS
SELECT s.person_id, CAST(s.sleep_date AS DATE) AS day,
       MAX(SAFE_CAST(s.minute_wake AS FLOAT64)) AS sleep_wake_minutes
FROM `{{CDR}}.sleep_daily_summary` s JOIN fitbit_bounds b ON b.person_id=s.person_id
WHERE LOWER(CAST(s.is_main_sleep AS STRING)) IN ('true','1')
  AND CAST(s.sleep_date AS DATE) BETWEEN b.first_fitbit_day AND b.last_fitbit_day
GROUP BY 1,2;
CREATE TEMP TABLE zones AS
SELECT z.person_id, CAST(z.date AS DATE) AS day,
  MAX(IF(LOWER(TRIM(z.zone_name))='fat burn',SAFE_CAST(z.minute_in_zone AS FLOAT64),NULL))
    AS hr_zone_fat_burn_minutes,
  MAX(IF(LOWER(TRIM(z.zone_name))='cardio',SAFE_CAST(z.minute_in_zone AS FLOAT64),NULL))
    AS hr_zone_cardio_minutes,
  MAX(IF(LOWER(TRIM(z.zone_name))='peak',SAFE_CAST(z.minute_in_zone AS FLOAT64),NULL))
    AS hr_zone_peak_minutes,
  COUNT(*) AS hr_zone_source_rows
FROM `{{CDR}}.heart_rate_summary` z JOIN fitbit_bounds b ON b.person_id=z.person_id
WHERE CAST(z.date AS DATE) BETWEEN b.first_fitbit_day AND b.last_fitbit_day
GROUP BY 1,2;
CREATE TEMP TABLE fitbit_daily AS
SELECT b.person_id,b.day,
       b.steps,b.lightly_active_minutes,b.fairly_active_minutes,b.very_active_minutes,
       b.sleep_minutes,b.sleep_deep_minutes,b.sleep_light_minutes,b.sleep_rem_minutes,
       w.sleep_wake_minutes,b.sleep_efficiency,
       b.hr_mean_bpm,h.hr_sd_bpm,b.hr_p10_bpm,b.hr_p90_bpm,
       z.hr_zone_fat_burn_minutes,z.hr_zone_cardio_minutes,z.hr_zone_peak_minutes,
       b.hr_minutes_observed,b.steps_valid,b.sleep_valid,b.hr_valid,
       b.steps_recorded,b.sleep_recorded,b.hr_recorded,
       IF(z.hr_zone_source_rows>0 AND b.hr_valid=1,1,0) AS hr_zones_valid,
       IF(z.hr_zone_source_rows>0,1,0) AS hr_zones_recorded
FROM fitbit_base b
LEFT JOIN hr_sd_day h USING(person_id,day)
LEFT JOIN sleep_wake_day w USING(person_id,day)
LEFT JOIN zones z USING(person_id,day);

-- 5. As-of-index exclusions: no future diagnoses enter eligibility.
CREATE TEMP TABLE first_exclusions AS
SELECT co.person_id, p.outcome_type,
       MIN(co.condition_start_date) AS first_diagnosis
FROM `{{CDR}}.condition_occurrence` co
JOIN phenotype_concepts p ON p.condition_concept_id=co.condition_concept_id
JOIN fitbit_bounds b ON b.person_id=co.person_id
WHERE p.outcome_type!='MDD' AND co.condition_start_date IS NOT NULL
GROUP BY 1,2;

-- 6. Monthly index dates for people with an MDD record ANYWHERE in EHR.
-- Dates after the first MDD are included. A person with pre-Fitbit MDD is eligible.
CREATE TEMP TABLE anchor_candidates AS
WITH indices AS (
 SELECT b.person_id, d AS index_date
 FROM fitbit_bounds b,
 UNNEST(GENERATE_DATE_ARRAY(
   DATE_ADD(b.first_fitbit_day,INTERVAL history_days DAY),
   DATE_ADD(b.last_fitbit_day,INTERVAL 1 DAY),
   INTERVAL anchor_step_days DAY)) d
), coverage AS (
 SELECT a.person_id,a.index_date,
   COUNT(f.day) AS recorded_days_180d,
   COUNTIF(f.day>=DATE_SUB(a.index_date,INTERVAL 90 DAY)) AS recorded_days_90d,
   COUNTIF(f.day>=DATE_SUB(a.index_date,INTERVAL 30 DAY)) AS recorded_days_30d,
   COUNTIF(f.steps_valid=1) AS activity_valid_days_180d,
   COUNTIF(f.sleep_valid=1) AS sleep_valid_days_180d,
   COUNTIF(f.hr_valid=1) AS hr_valid_days_180d,
   COUNTIF(f.hr_zones_valid=1) AS hr_zones_valid_days_180d
 FROM indices a LEFT JOIN fitbit_daily f ON f.person_id=a.person_id
  AND f.day>=DATE_SUB(a.index_date,INTERVAL history_days DAY) AND f.day<a.index_date
 GROUP BY 1,2
)
SELECT c.*,
       EXTRACT(YEAR FROM c.index_date)-p.year_of_birth AS age_at_index,
       p.year_of_birth,
       IFNULL(sx.concept_name,'Other or no answer') AS sex_at_birth,
       IF(LOWER(IFNULL(r.concept_name,'')) LIKE '%white%', 'White', 'Other or no answer') AS race,
       IF(LOWER(IFNULL(e.concept_name,'')) LIKE '%not hispanic%',
          'Not Hispanic or Latino', 'Other or no answer') AS ethnicity
FROM coverage c JOIN `{{CDR}}.person` p USING(person_id)
LEFT JOIN `{{CDR}}.concept` sx ON sx.concept_id=p.sex_at_birth_concept_id
LEFT JOIN `{{CDR}}.concept` r ON r.concept_id=p.race_concept_id
LEFT JOIN `{{CDR}}.concept` e ON e.concept_id=p.ethnicity_concept_id
WHERE c.recorded_days_180d>=min_recorded_days
  AND c.recorded_days_90d>=1 AND c.recorded_days_30d>=1
  AND p.year_of_birth IS NOT NULL
  AND EXTRACT(YEAR FROM c.index_date)-p.year_of_birth>=18;

-- 7. Continuous EHR observation period from >=365d before the landmark.
-- Positive events must be observable within that same period; negative requires
-- this period to reach through the entire 90-day outcome horizon.
CREATE TEMP TABLE ehr_anchors AS
SELECT a.*,o.observation_period_start_date AS op_start,
           o.observation_period_end_date AS op_end
FROM anchor_candidates a JOIN `{{CDR}}.observation_period` o
  ON o.person_id=a.person_id
 AND o.observation_period_start_date<=DATE_SUB(a.index_date, INTERVAL min_prior_ehr_days DAY)
 AND o.observation_period_end_date>=a.index_date
QUALIFY ROW_NUMBER() OVER(PARTITION BY a.person_id,a.index_date
                           ORDER BY o.observation_period_end_date DESC)=1;
CREATE TEMP TABLE eligible_anchors AS
SELECT a.* FROM ehr_anchors a
WHERE NOT EXISTS (
  SELECT 1 FROM first_exclusions ex WHERE ex.person_id=a.person_id AND
   ((ex.outcome_type IN ('BIPOLAR','SCHIZOPHRENIA','SCHIZOAFFECTIVE')
      AND ex.first_diagnosis<=a.index_date)
    OR
    (ex.outcome_type IN ('FRACTURE','MI','STROKE_ANY','TIA','HEART_FAILURE','CANCER')
     AND ex.first_diagnosis>=DATE_SUB(a.index_date,INTERVAL 365 DAY)
     AND ex.first_diagnosis<a.index_date))
);
CREATE TEMP TABLE next_events AS
SELECT a.person_id,a.index_date,MIN(e.event_date) AS next_mdd_date
FROM eligible_anchors a LEFT JOIN selected_mdd_events e
  ON e.person_id=a.person_id AND e.event_date>a.index_date
  AND e.event_date<=DATE_ADD(a.index_date,INTERVAL horizon_days DAY)
GROUP BY 1,2;

-- 8. Nine static demographic predictors, all AS OF each index date.
-- Mirrors modality_features/demographics.txt; no future-answer fallbacks.
CREATE TEMP TABLE survey_questions AS
SELECT * FROM UNNEST([
  STRUCT('education' AS feature, 1585940 AS concept_id),
  STRUCT('marital_status' AS feature,1585892 AS concept_id),
  STRUCT('health_insurance' AS feature,1585386 AS concept_id),
  STRUCT('smoke_100_cigs' AS feature,1585857 AS concept_id)
]);
CREATE TEMP TABLE raw_survey AS
SELECT o.person_id,q.feature,o.observation_date AS answer_date,
       ac.concept_name AS answer
FROM `{{CDR}}.observation` o
JOIN survey_questions q ON q.concept_id=o.observation_source_concept_id
JOIN fitbit_bounds c ON c.person_id=o.person_id
LEFT JOIN `{{CDR}}.concept` ac ON ac.concept_id=o.value_source_concept_id
WHERE o.observation_date IS NOT NULL AND ac.concept_name IS NOT NULL
  AND NOT STARTS_WITH(ac.concept_name,'PMI:')
  AND LOWER(ac.concept_name) NOT IN ('no matching concept','prefer not to answer');
CREATE TEMP TABLE survey_asof_long AS
SELECT a.person_id,a.index_date,s.feature,s.answer
FROM eligible_anchors a JOIN raw_survey s
  ON s.person_id=a.person_id AND s.answer_date<a.index_date
QUALIFY ROW_NUMBER() OVER(PARTITION BY a.person_id,a.index_date,s.feature
                            ORDER BY s.answer_date DESC,s.answer)=1;
CREATE TEMP TABLE survey_asof AS
SELECT person_id,index_date,
 MAX(IF(feature='education',answer,NULL)) AS education_raw,
 MAX(IF(feature='marital_status',answer,NULL)) AS marital_raw,
 MAX(IF(feature='health_insurance',answer,NULL)) AS insurance_raw,
 MAX(IF(feature='smoke_100_cigs',answer,NULL)) AS smoke_raw
FROM survey_asof_long GROUP BY 1,2;

-- Latest valid as-of body measurements; measured BMI preferred, else weight/height.
CREATE TEMP TABLE body_measurements AS
SELECT m.person_id,m.measurement_date AS day,
 CASE m.measurement_concept_id WHEN 3036277 THEN 'height'
      WHEN 3025315 THEN 'weight' WHEN 3038553 THEN 'bmi' END AS kind,
 CASE WHEN m.measurement_concept_id=3036277 AND m.unit_concept_id=9330
            THEN m.value_as_number*2.54
      WHEN m.measurement_concept_id=3025315 AND m.unit_concept_id=8739
            THEN m.value_as_number*0.45359237
      ELSE m.value_as_number END AS val
FROM `{{CDR}}.measurement` m JOIN fitbit_bounds b ON b.person_id=m.person_id
WHERE m.measurement_concept_id IN (3036277,3025315,3038553)
  AND m.measurement_date IS NOT NULL AND m.value_as_number IS NOT NULL;
CREATE TEMP TABLE clean_body AS
SELECT * FROM body_measurements
WHERE (kind='height' AND val BETWEEN 100 AND 230)
   OR (kind='weight' AND val BETWEEN 25 AND 350)
   OR (kind='bmi' AND val BETWEEN 10 AND 80);
CREATE TEMP TABLE body_latest AS
SELECT a.person_id,a.index_date,b.kind,b.val
FROM eligible_anchors a JOIN clean_body b
  ON b.person_id=a.person_id AND b.day<a.index_date
QUALIFY ROW_NUMBER() OVER(PARTITION BY a.person_id,a.index_date,b.kind
                            ORDER BY b.day DESC,b.val)=1;
CREATE TEMP TABLE body_asof AS
SELECT person_id,index_date,
  MAX(IF(kind='bmi',val,NULL)) AS bmi_measured,
  MAX(IF(kind='height',val,NULL)) AS height_cm,
  MAX(IF(kind='weight',val,NULL)) AS weight_kg
FROM body_latest GROUP BY 1,2;

CREATE TEMP TABLE prediction_landmarks AS
WITH labeled AS (
 SELECT a.*, n.next_mdd_date,m.first_mdd_date,m.n_mdd_recorded_dates,
        m.n_mdd_episodes_90d,b.first_fitbit_day,
        (m.first_mdd_date<b.first_fitbit_day) AS mdd_before_first_fitbit,
        (m.first_mdd_date<a.index_date) AS prior_mdd_at_landmark,
        CASE WHEN n.next_mdd_date IS NOT NULL AND n.next_mdd_date<=a.op_end THEN 1
             WHEN a.op_end>=DATE_ADD(a.index_date,INTERVAL horizon_days DAY) THEN 0
             ELSE NULL END AS label_90d
 FROM eligible_anchors a
 JOIN mdd_population m USING(person_id)
 JOIN fitbit_bounds b USING(person_id)
 LEFT JOIN next_events n USING(person_id,index_date)
)
SELECT l.* EXCEPT(op_start,op_end,next_mdd_date),
  IF(l.next_mdd_date IS NULL,NULL,e.event_rank) AS next_mdd_event_rank,
  'MDD' AS outcome_type,
  COALESCE(b.bmi_measured,
    IF(SAFE_DIVIDE(b.weight_kg,POW(b.height_cm/100,2)) BETWEEN 10 AND 80,
       SAFE_DIVIDE(b.weight_kg,POW(b.height_cm/100,2)),NULL)) AS bmi,
  CASE WHEN REGEXP_CONTAINS(LOWER(s.education_raw),r'college graduate|advanced degree')
           THEN 'College graduate or advanced degree'
       WHEN REGEXP_CONTAINS(LOWER(s.education_raw),r'college one to three')
           THEN 'Some college'
       ELSE 'High school or less / no answer' END AS education,
  CASE WHEN REGEXP_CONTAINS(LOWER(s.marital_raw),r'never married')
           THEN 'Never married or no answer'
       WHEN REGEXP_CONTAINS(LOWER(s.marital_raw),r'divorced|separated|widowed')
           THEN 'Divorced, separated or widowed'
       WHEN REGEXP_CONTAINS(LOWER(s.marital_raw),r'married|partner')
           THEN 'Married or partnered'
       ELSE 'Never married or no answer' END AS marital_status,
  CASE WHEN REGEXP_CONTAINS(LOWER(s.insurance_raw),r': yes$') THEN 'Yes'
       ELSE 'No or no answer' END AS health_insurance,
  CASE WHEN REGEXP_CONTAINS(LOWER(s.smoke_raw),r': yes$') THEN 'Yes'
       ELSE 'No or no answer' END AS smoke_100_cigs
FROM labeled l
LEFT JOIN selected_mdd_events e
  ON e.person_id=l.person_id AND e.event_date=l.next_mdd_date
LEFT JOIN survey_asof s
  ON s.person_id=l.person_id AND s.index_date=l.index_date
LEFT JOIN body_asof b
  ON b.person_id=l.person_id AND b.index_date=l.index_date;

-- 9. Participant audit: timing of MDD relative to Fitbit and first landmark.
CREATE TEMP TABLE mdd_participant_status AS
WITH first_anchor AS (
 SELECT person_id,MIN(index_date) AS first_eligible_landmark
 FROM prediction_landmarks WHERE label_90d IS NOT NULL GROUP BY person_id
)
SELECT p.person_id,p.first_mdd_date,p.n_mdd_recorded_dates,p.n_mdd_episodes_90d,
 b.first_fitbit_day,b.last_fitbit_day,f.first_eligible_landmark,
 (p.first_mdd_date<b.first_fitbit_day) AS mdd_before_first_fitbit,
 (p.first_mdd_date<f.first_eligible_landmark) AS mdd_before_first_landmark,
 (f.first_eligible_landmark IS NOT NULL) AS has_eligible_landmark
FROM mdd_population p
LEFT JOIN fitbit_bounds b USING(person_id)
LEFT JOIN first_anchor f USING(person_id);

-- 10. Protected participant-level exports; never copied to local computer.
EXPORT DATA OPTIONS(uri='{{GCS_OUTPUT}}/fitbit_daily/part-*.parquet',
 FORMAT='PARQUET',COMPRESSION='SNAPPY',OVERWRITE=false) AS
SELECT * FROM fitbit_daily;
EXPORT DATA OPTIONS(uri='{{GCS_OUTPUT}}/prediction_landmarks/part-*.parquet',
 FORMAT='PARQUET',COMPRESSION='SNAPPY',OVERWRITE=false) AS
SELECT * FROM prediction_landmarks WHERE label_90d IS NOT NULL;
EXPORT DATA OPTIONS(uri='{{GCS_OUTPUT}}/mdd_participant_status/part-*.parquet',
 FORMAT='PARQUET',COMPRESSION='SNAPPY',OVERWRITE=false) AS
SELECT * FROM mdd_participant_status;

-- 11. Aggregate counts ONLY; status CLI suppresses cells 1..20.
SELECT 'mdd_people_all_ehr' AS metric,COUNT(*) AS value FROM mdd_population
UNION ALL SELECT 'mdd_people_with_fitbit',COUNT(*) FROM fitbit_bounds
UNION ALL SELECT 'mdd_people_multiple_distinct_record_dates',COUNTIF(n_mdd_recorded_dates>=2) FROM mdd_population
UNION ALL SELECT 'mdd_people_multiple_90d_separated_episodes',COUNTIF(n_mdd_episodes_90d>=2) FROM mdd_population
UNION ALL SELECT 'mdd_people_before_fitbit',COUNTIF(mdd_before_first_fitbit) FROM mdd_participant_status
UNION ALL SELECT 'mdd_people_before_first_eligible_landmark',COUNTIF(mdd_before_first_landmark) FROM mdd_participant_status
UNION ALL SELECT 'mdd_people_with_eligible_landmark',COUNTIF(has_eligible_landmark) FROM mdd_participant_status
UNION ALL SELECT 'eligible_90d_windows',COUNT(*) FROM prediction_landmarks WHERE label_90d IS NOT NULL
UNION ALL SELECT 'positive_90d_windows',COUNTIF(label_90d=1) FROM prediction_landmarks WHERE label_90d IS NOT NULL
UNION ALL SELECT 'negative_90d_windows',COUNTIF(label_90d=0) FROM prediction_landmarks WHERE label_90d IS NOT NULL
UNION ALL SELECT 'positive_windows_following_prior_mdd',COUNTIF(label_90d=1 AND prior_mdd_at_landmark) FROM prediction_landmarks WHERE label_90d IS NOT NULL
UNION ALL SELECT 'negative_windows_following_prior_mdd',COUNTIF(label_90d=0 AND prior_mdd_at_landmark) FROM prediction_landmarks WHERE label_90d IS NOT NULL
UNION ALL SELECT 'positive_windows_for_second_or_later_selected_mdd_event',COUNTIF(label_90d=1 AND next_mdd_event_rank>=2) FROM prediction_landmarks WHERE label_90d IS NOT NULL
UNION ALL SELECT 'fitbit_daily_rows_mdd_people',COUNT(*) FROM fitbit_daily;
