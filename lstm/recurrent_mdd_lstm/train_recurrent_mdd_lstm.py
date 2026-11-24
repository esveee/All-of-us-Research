#!/usr/bin/env python3
"""Missingness-aware LSTM for first EHR-recorded MDD in All of Us Workbench.

Research code. Reads protected participant-level Parquet only INSIDE an authorized
Workbench (or a local synthetic test directory). Never transfers patient rows
outside the authorized environment. Default task: prospective 90d MDD landmarks.

No HR-zone features or heart-rate variability features are used.
"""
from __future__ import annotations

import argparse
import hashlib
import signal
import sys
import time
import traceback
import io
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Exact feature lists taken from the user-provided modality_features files.
FEATURES_DIR = Path(__file__).resolve().parent / 'modality_features'
def _list(name):
    return [x.strip() for x in (FEATURES_DIR / (name+'.txt')).read_text().splitlines()
            if x.strip() and not x.lstrip().startswith('#')]
ACTIVITY = _list('activity')
SLEEP = _list('sleep')
HR = _list('heart_rate')
HR_ZONES = _list('heart_rate_zones')
FEATURES = ACTIVITY + SLEEP + HR + HR_ZONES
assert len(FEATURES)==17 and len(set(FEATURES))==17, 'Expected EXACTLY 17 wearable source features'
QC_FIELDS = ['steps_valid','sleep_valid','hr_valid','hr_zones_valid']
REC_FIELDS = ['steps_recorded','sleep_recorded','hr_recorded','hr_zones_recorded']
RAW_FIELDS = (['person_id','day'] + ACTIVITY +
              ['sleep_minutes','sleep_deep_minutes','sleep_light_minutes',
               'sleep_rem_minutes','sleep_wake_minutes','sleep_efficiency'] +
              HR + HR_ZONES + QC_FIELDS + REC_FIELDS)
# The nine predictor GROUPS: age, sex-at-birth, BMI, race, ethnicity,
# education, marital status, health insurance, ever-smoked-100-cigarettes.
STATIC_NUMERIC = ['age_at_index','bmi']
STATIC_CATEGORICAL = ['sex_at_birth','race','ethnicity','education',
                      'marital_status','health_insurance','smoke_100_cigs']
AUDIT_COLUMNS = ['n_mdd_recorded_dates','n_mdd_episodes_90d',
                 'mdd_before_first_fitbit','prior_mdd_at_landmark',
                 'next_mdd_event_rank']


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_count(n: int) -> str:
    """Never display small nonzero participant/event counts in exported logs."""
    return "suppressed (1-20)" if 1 <= n <= 20 else str(n)


def dataset_from_uri(uri: str):
    """PyArrow works with Workbench ADC on gs:// paths; no local data copies."""
    try:
        import pyarrow as pa
        import pyarrow.dataset as ds
        import pyarrow.fs as pafs
    except ImportError as exc:
        raise RuntimeError("Install pyarrow in Workbench: %pip install pyarrow") from exc
    if uri.startswith("gs://"):
        try:
            fs, path = pafs.FileSystem.from_uri(uri)
        except Exception as exc:
            raise RuntimeError("Cannot access gs:// with Workbench credentials/permissions") from exc
        return ds.dataset(path, filesystem=fs, format="parquet")
    return ds.dataset(uri, format="parquet")


def read_landmarks(uri: str, horizon: int) -> pd.DataFrame:
    import pyarrow.dataset as ds
    source = dataset_from_uri(uri)
    label = f"label_{horizon}d"
    cols = ["person_id", "index_date", "outcome_type", label] + STATIC_NUMERIC + STATIC_CATEGORICAL + AUDIT_COLUMNS
    missing = [c for c in cols if c not in source.schema.names]
    if missing:
        raise ValueError(f"Missing landmark columns: {missing}. Available: {source.schema.names}")
    filt = (ds.field("outcome_type") == "MDD") & ds.field(label).is_valid()
    table = source.to_table(columns=cols, filter=filt)
    df = table.to_pandas()
    df = df.rename(columns={label: "y"})
    df["index_date"] = pd.to_datetime(df["index_date"], errors="coerce").dt.normalize()
    df["person_id"] = pd.to_numeric(df["person_id"], errors="raise").astype("int64")
    df["y"] = df["y"].astype("int8")
    assert df["y"].isin([0, 1]).all(), "Expected binary 0/1 labels"
    df = df.dropna(subset=["index_date"])
    if df.duplicated(["person_id", "index_date"]).any():
        raise ValueError("Duplicate MDD landmark (person_id, index_date) keys")
    # Every example must come from someone with at least one MDD-coded EHR date.
    if not (df['n_mdd_recorded_dates']>=1).all():
        raise AssertionError('Non-MDD participants unexpectedly entered recurrent-MDD cohort')
    return df.sort_values(["person_id", "index_date"]).reset_index(drop=True)


def patient_split(df: pd.DataFrame, seed: int, test_fraction: float = .15,
                  validation_fraction: float = .15) -> pd.DataFrame:
    """GROUP-based 70/15/15 split; stratify PEOPLE, not correlated windows.

    Primary strata: ever has a positive landmark; secondary strata when large
    enough: >=2 MDD-coded dates. Never stratify based on window labels alone.
    """
    info = df.groupby('person_id',sort=False).agg(
        has_positive=('y','max'),
        repeat_diagnosis=('n_mdd_recorded_dates',lambda x:int(x.iloc[0]>=2)))
    pids=info.index.to_numpy()
    pos=info['has_positive'].to_numpy(dtype=np.int8)
    repeat=info['repeat_diagnosis'].to_numpy(dtype=np.int8)
    if len(np.unique(pos))!=2: raise ValueError('Need positive and negative persons for stratification')
    combined=(pos.astype(int)*2+repeat.astype(int))
    _, frequencies=np.unique(combined,return_counts=True)
    # A rare compound subgroup cannot be split reliably twice.
    strata=combined if frequencies.min()>=25 else pos
    first,test=train_test_split(pids,test_size=test_fraction,random_state=seed,stratify=strata)
    s_map=dict(zip(pids,strata))
    train,val=train_test_split(first,test_size=validation_fraction/(1-test_fraction),
                              random_state=seed+1,
                              stratify=np.asarray([s_map[x] for x in first]))
    mapping={int(x):'train' for x in train}
    mapping.update({int(x):'val' for x in val})
    mapping.update({int(x):'test' for x in test})
    out=df.copy()
    out['split']=out.person_id.map(mapping)
    if out['split'].isna().any() or out.groupby('person_id').split.nunique().max()!=1:
        raise AssertionError('Participant leakage across splits')
    return out


def cohort_statistics(df: pd.DataFrame, status: pd.DataFrame | None = None):
    """Aggregate-only statistics: suppress cells of 1--20 for dissemination."""
    def sc(n):
        n=int(n)
        return 'suppressed (1-20)' if 1<=n<=20 else n
    person=df.groupby('person_id',sort=False).agg(
        n_mdd_dates=('n_mdd_recorded_dates','first'),
        n_episodes=('n_mdd_episodes_90d','first'),
        prior_fitbit=('mdd_before_first_fitbit','first'),
        n_positive=('y','sum'),
        n_windows=('y','size'))
    out={'people_with_eligible_landmarks':sc(len(person)),
         'participants_with_2plus_MDD_coded_dates':sc((person.n_mdd_dates>=2).sum()),
         'participants_with_2plus_90d_separated_diagnoses':sc((person.n_episodes>=2).sum()),
         'participants_MDD_before_first_fitbit':sc(person.prior_fitbit.fillna(False).sum()),
         'people_with_both_negative_and_positive_landmarks':sc(((person.n_positive>0)&(person.n_positive<person.n_windows)).sum()),
         'positive_windows_after_a_prior_MDD_date':sc(((df.y==1)&df.prior_mdd_at_landmark).sum()),
         'negative_windows_after_a_prior_MDD_date':sc(((df.y==0)&df.prior_mdd_at_landmark).sum()),
         'positive_windows_for_second_or_later_MDD_date':sc(((df.y==1)&(df.next_mdd_event_rank>=2)).sum()),
         'by_split':{}}
    for s,grp in df.groupby('split'):
        pat=grp.groupby('person_id').agg(pos=('y','max'),
            n_mdd_dates=('n_mdd_recorded_dates','first'))
        out['by_split'][s]={'participants':sc(len(pat)),
             'participants_with_positive_window':sc(pat.pos.sum()),
             'participants_with_2plus_MDD_dates':sc((pat.n_mdd_dates>=2).sum()),
             'all_windows_before_training_negative_sampling':sc(len(grp)),
             'positive_windows':sc(grp.y.sum()),
             'negative_windows':sc((grp.y==0).sum())}
    if status is not None:
        out['preprocessing_audit_over_all_ever_MDD_people']={
            'ever_MDD_people_in_EHR':sc(len(status)),
            'ever_MDD_people_with_fitbit':sc(status.first_fitbit_day.notna().sum()),
            'ever_MDD_people_with_2plus_dates':sc((status.n_mdd_recorded_dates>=2).sum()),
            'ever_MDD_people_with_2plus_90d_separated_episodes':sc((status.n_mdd_episodes_90d>=2).sum()),
            'MDD_before_first_Fitbit':sc(status.mdd_before_first_fitbit.fillna(False).sum()),
            'MDD_before_first_eligible_landmark':sc(status.mdd_before_first_landmark.fillna(False).sum()),
            'ever_MDD_people_with_eligible_landmark':sc(status.has_eligible_landmark.sum())}
    return out


def load_cohort_status(uri: str) -> pd.DataFrame:
    names=['person_id','first_fitbit_day','n_mdd_recorded_dates','n_mdd_episodes_90d',
           'mdd_before_first_fitbit','mdd_before_first_landmark','has_eligible_landmark']
    source=dataset_from_uri(uri)
    absent=set(names)-set(source.schema.names)
    if absent: raise ValueError('Missing MDD status columns: '+str(sorted(absent)))
    return source.to_table(columns=names).to_pandas()


def sample_training_landmarks(df: pd.DataFrame, neg_ratio: float | None,
                              seed: int) -> pd.DataFrame:
    """Retain all train positives, optionally sample negative anchors (train only).

    This is outcome-dependent sampling; training prevalence is not population risk.
    Validation/test should remain unsampled for publishable population metrics.
    """
    if neg_ratio is None:
        return df
    p = df[df.y == 1]
    n = df[df.y == 0]
    n_keep = min(len(n), int(math.ceil(len(p) * neg_ratio)))
    sampled = n.sample(n_keep, random_state=seed) if n_keep else n.iloc[:0]
    return pd.concat([p, sampled]).sort_values(["person_id", "index_date"]).reset_index(drop=True)


def cap_eval_for_debug(df: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Optional DEBUG-ONLY cap; preferentially retains positives, changes prevalence."""
    if cap is None or len(df) <= cap:
        return df
    p = df[df.y == 1]
    n = df[df.y == 0]
    if len(p) >= cap:
        raise ValueError("Debug cap smaller than the number of positive windows")
    n_sample = n.sample(n=cap - len(p), random_state=seed)
    return pd.concat([p, n_sample]).sort_values(["person_id", "index_date"]).reset_index(drop=True)


def load_daily_for_selected_participants(uri: str, ids: Iterable[int]) -> pd.DataFrame:
    """Stream Parquet from GCS and keep only selected persons in WORKBENCH RAM.

    This still scans input Parquet; it does not query expensive raw Fitbit tables.
    For a full-cohort run, you may want to materialize partitioned person-level
    daily Parquet in the authorized workspace to improve repeated scan cost.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    source = dataset_from_uri(uri)
    missing = [c for c in RAW_FIELDS if c not in source.schema.names]
    if missing:
        raise ValueError(f"Missing daily fields: {missing}")
    person_type = source.schema.field("person_id").type
    ids_array = pa.array(sorted(set(int(x) for x in ids)), type=person_type)
    tables = []
    scanner = source.scanner(columns=RAW_FIELDS, batch_size=65536, use_threads=True)
    for batch in scanner.to_batches():
        keep = pc.is_in(batch.column(batch.schema.get_field_index("person_id")), value_set=ids_array)
        filtered = batch.filter(keep)
        if filtered.num_rows:
            tables.append(pa.Table.from_batches([filtered]))
    if not tables:
        raise RuntimeError("No selected participant-days found in fitbit_daily")
    df = pa.concat_tables(tables).to_pandas()
    df["person_id"] = pd.to_numeric(df.person_id).astype("int64")
    df["day"] = pd.to_datetime(df.day, errors="coerce").dt.normalize()
    if df.duplicated(["person_id", "day"]).any():
        raise ValueError("fitbit_daily has duplicate person-day rows; resolve before training")
    return df.sort_values(["person_id", "day"]).reset_index(drop=True)


# Disk-backed alternative to keeping 68 million Fitbit rows in Pandas RAM.
# Reproducible, lossless for selected physiological float32 features and QC flags.
# Must only be used inside an authorized All of Us Workbench environment.
def build_disk_daily_index(uri: str, ids: Iterable[int], cache_dir: str,
                           rebuild: bool = False):
    import hashlib
    import shutil
    import sqlite3
    import pyarrow as pa
    import pyarrow.compute as pc
    import time as _time

    cache_path = Path(cache_dir).expanduser()
    cache_path.mkdir(parents=True, exist_ok=True)
    selected = sorted(set(int(x) for x in ids))
    if not selected:
        raise ValueError('No participants selected')
    h = hashlib.sha256()
    h.update(uri.encode('utf-8'))
    h.update(np.asarray(selected, dtype='<i8').tobytes())
    h.update('|'.join(FEATURES).encode('utf-8'))
    cache = cache_path / ('fitbit_selected_' + h.hexdigest()[:18] + '.sqlite')
    tmp = cache.with_suffix('.sqlite.partial')
    if cache.exists() and not rebuild:
        import sqlite3 as _sqlite3
        with _sqlite3.connect(f'file:{cache}?mode=ro', uri=True) as conn:
            meta = dict(conn.execute('SELECT key, val FROM meta').fetchall())
        if (meta.get('dataset_uri') != uri or meta.get('key_hash') != h.hexdigest()
                or meta.get('features') != json.dumps(FEATURES)):
            raise RuntimeError('Existing cache metadata mismatch; refuse to load it')
        print('Disk-backed Fitbit cache reused:', cache, flush=True)
        return SqliteDailyIndex(str(cache))
    if rebuild and cache.exists():
        print('Rebuilding cache in a new temp file; original cache is untouched until success',flush=True)
    disk = shutil.disk_usage(cache_path)
    print(f'Disk-backed cache: free={disk.free/1024**3:.1f} GiB, location={cache_path}',flush=True)
    if disk.free < 20*1024**3:
        raise RuntimeError('Less than 20 GiB free on Workbench disk; enlarge attached disk or choose an authorized larger cache directory')
    if tmp.exists():
        print('Removing incomplete previous cache:', tmp, flush=True)
        tmp.unlink()
    source = dataset_from_uri(uri)
    missing = [c for c in RAW_FIELDS if c not in source.schema.names]
    if missing:
        raise ValueError(f'Parquet daily fields missing: {missing}')
    pid_type = source.schema.field('person_id').type
    selected_arrow = pa.array(selected, type=pid_type)
    conn = sqlite3.connect(str(tmp))
    try:
        # This cache is only a reproducible temporary copy of source exports.
        # Turning off sync/journal keeps ingestion practical; a crash discards .partial.
        conn.execute('PRAGMA journal_mode=OFF')
        conn.execute('PRAGMA synchronous=OFF')
        conn.execute('PRAGMA temp_store=FILE')
        conn.execute('PRAGMA cache_size=-32768')
        conn.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, val TEXT)')
        conn.execute('CREATE TABLE daily (person_id INTEGER NOT NULL, day INTEGER NOT NULL, x BLOB NOT NULL, recorded INTEGER NOT NULL, PRIMARY KEY(person_id, day)) WITHOUT ROWID')
        scanner = source.scanner(columns=RAW_FIELDS, batch_size=32768,
                                 use_threads=False, batch_readahead=1,
                                 fragment_readahead=1)
        scanned = inserted = 0
        began = _time.monotonic()
        bits = np.left_shift(np.uint32(1), np.arange(len(FEATURES), dtype=np.uint32))
        for batch in scanner.to_batches():
            scanned += batch.num_rows
            mask = pc.is_in(batch.column(batch.schema.get_field_index('person_id')),
                            value_set=selected_arrow)
            filtered = batch.filter(mask)
            if filtered.num_rows:
                # Only one 32K-row batch lives in Pandas at a time.
                df = derive_clean_daily(filtered.to_pandas())
                x = np.ascontiguousarray(df[FEATURES].to_numpy(dtype='<f4'))
                rec = np.empty((len(df),len(FEATURES)),dtype=np.uint8)
                for f, name in enumerate(FEATURES):
                    field = ('steps_recorded' if name in ACTIVITY else
                             'sleep_recorded' if name in SLEEP else
                             'hr_recorded' if name in HR else 'hr_zones_recorded')
                    rec[:,f] = df[field].to_numpy(dtype=np.uint8)
                packed = np.sum(rec.astype(np.uint32) * bits[None,:],axis=1)
                days = df['day'].to_numpy(dtype='datetime64[D]').astype('int64')
                pids = df['person_id'].to_numpy(dtype='int64')
                try:
                    conn.executemany('INSERT INTO daily(person_id,day,x,recorded) VALUES(?,?,?,?)',
                        ((int(pid),int(day),sqlite3.Binary(row.tobytes()),int(flags))
                          for pid,day,row,flags in zip(pids,days,x,packed)))
                except sqlite3.IntegrityError as exc:
                    raise RuntimeError('Duplicate person-day found in exported Fitbit data') from exc
                inserted += len(df)
                del df, x, rec, packed
            if scanned and (scanned // 5_000_000 != (scanned - batch.num_rows) // 5_000_000):
                conn.commit()
                free_now = shutil.disk_usage(cache_path).free
                if free_now < 5*1024**3:
                    raise RuntimeError('Cache build stopped: less than 5 GiB free on Workbench disk; free space or increase the persistent disk and rerun')
                elapsed = (_time.monotonic()-began)/60
                print(f'CACHE BUILD: scanned {scanned:,} daily rows, selected {inserted:,}; {elapsed:.1f} min; disk_free={free_now/1024**3:.1f} GiB',flush=True)
        if inserted == 0:
            raise RuntimeError('No selected Fitbit daily rows in exported data')
        conn.executemany('INSERT INTO meta(key,val) VALUES (?,?)', [
            ('dataset_uri',uri),('key_hash',h.hexdigest()),
            ('features',json.dumps(FEATURES)),('record_count',str(inserted))])
        conn.commit()
    except BaseException:
        conn.close()
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    else:
        conn.close()
    tmp.replace(cache)
    print(f'CACHE READY: {inserted:,} selected daily rows; size={cache.stat().st_size/1024**3:.1f} GiB, elapsed={(_time.monotonic()-began)/60:.1f} min', flush=True)
    return SqliteDailyIndex(str(cache))


class SqliteDailyIndex:
    '''Query indexed local Fitbit data one 180-day history at a time.

    Connections are opened lazily, separately in each DataLoader worker process.
    The local cache remains inside the protected Workbench environment.
    '''
    def __init__(self, db_path: str):
        self.path = str(db_path)
        self.conn = None
        self.pid = None
        self._last_key = None
        self._last_result = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['conn'] = None
        state['pid'] = None
        state['_last_key'] = None
        state['_last_result'] = None
        return state

    def _get_conn(self):
        import sqlite3
        pid = os.getpid()
        if self.conn is None or self.pid != pid:
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:
                    pass
            self.conn = sqlite3.connect(f'file:{self.path}?mode=ro',uri=True,
                                        check_same_thread=False)
            self.conn.execute('PRAGMA cache_size=-8192')
            self.pid = pid
        return self.conn

    def _fetch(self, person_id: int, anchor, W: int):
        from datetime import date
        anchor_day = np.datetime64(pd.Timestamp(anchor).date(),'D').astype('int64').item()
        first = anchor_day - W
        key = (os.getpid(), int(person_id), int(anchor_day), int(W))
        if key == self._last_key:
            return self._last_result
        x = np.full((W,len(FEATURES)),np.nan,dtype=np.float32)
        recorded = np.zeros_like(x,dtype=np.float32)
        conn = self._get_conn()
        query = ('SELECT day,x,recorded FROM daily WHERE person_id=? '
                 'AND day>=? AND day<? ORDER BY day')
        feature_bits = np.arange(len(FEATURES),dtype=np.uint32)
        for day, blob, flags in conn.execute(query,(int(person_id),int(first),int(anchor_day))):
            idx = int(day-first)
            x[idx] = np.frombuffer(blob,dtype='<f4',count=len(FEATURES))
            recorded[idx] = ((int(flags) >> feature_bits) & 1).astype(np.float32)
        # LandmarkDataset requests values then recorded flags for the same
        # person/date. Cache that one tiny window to avoid a second disk read.
        self._last_key = key
        self._last_result = (x, recorded)
        return x, recorded

    def window(self, person_id: int, anchor, W: int):
        x,_ = self._fetch(person_id,anchor,W)
        return x, np.isfinite(x).astype(np.float32)

    def recorded_window(self, person_id: int, anchor, W: int):
        _,recorded = self._fetch(person_id,anchor,W)
        return recorded


def derive_clean_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Exact Elastic Net modality fields and independent QC masks per feature.

    Activity: 100<=steps<=99,999. Sleep main session: 180..900 minutes.
    HR: minute-level valid 35..210bpm, >=180 distinct usable minutes/day.
    HR zones: observed zone row AND a valid HR day, each missing zone stays NaN.
    """
    out = df.copy()
    for field in ACTIVITY + ['sleep_minutes','sleep_deep_minutes',
                             'sleep_light_minutes','sleep_rem_minutes',
                             'sleep_wake_minutes','sleep_efficiency'] + HR + HR_ZONES:
        out[field] = pd.to_numeric(out[field],errors='coerce')
    for field in QC_FIELDS + REC_FIELDS:
        out[field] = pd.to_numeric(out[field],errors='coerce').fillna(0).eq(1)
    for numerator,name in [('sleep_deep_minutes','sleep_deep_pct'),
                           ('sleep_light_minutes','sleep_light_pct'),
                           ('sleep_rem_minutes','sleep_rem_pct')]:
        den=out['sleep_minutes'].replace(0,np.nan)
        out[name]=100*out[numerator]/den
        out.loc[~out[name].between(0,100),name]=np.nan
    out.loc[~out.steps_valid, ACTIVITY]=np.nan
    out.loc[~out.sleep_valid, SLEEP]=np.nan
    out.loc[~out.hr_valid, HR]=np.nan
    out.loc[~out.hr_zones_valid, HR_ZONES]=np.nan
    # Guard improbable reported percentages/minutes; zero is valid for zones.
    out.loc[~out.sleep_efficiency.between(0,1),'sleep_efficiency']=np.nan
    for zone in HR_ZONES:
        out.loc[~out[zone].between(0,1440),zone]=np.nan
    for feature in FEATURES:
        out[feature]=out[feature].replace([np.inf,-np.inf],np.nan).astype('float32')
    return out


class DailyIndex:
    """Per-participant sparse rows, with dense calendar windows created on demand."""
    def __init__(self, daily: pd.DataFrame):
        self.by_pid: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for pid, group in daily.groupby("person_id", sort=False):
            days = group["day"].to_numpy(dtype="datetime64[D]").astype("int64")
            x = group[FEATURES].to_numpy(dtype="float32", copy=True)
            recorded = np.empty_like(x, dtype=np.float32)
            for f_idx, feature in enumerate(FEATURES):
                flag = "steps_recorded" if feature in ACTIVITY else ("sleep_recorded" if feature in SLEEP else "hr_recorded")
                recorded[:,f_idx] = group[flag].to_numpy(dtype=np.float32)
            self.by_pid[int(pid)] = (days, x, recorded)

    def window(self, person_id: int, anchor, W: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return [W,F] NaN-valued physiology, [W,F] masks; index date excluded."""
        x = np.full((W, len(FEATURES)), np.nan, dtype=np.float32)
        item = self.by_pid.get(int(person_id))
        if item is None:
            return x, np.zeros_like(x, dtype=np.float32)
        days, values, _ = item
        anchor_day = np.datetime64(pd.Timestamp(anchor).date(), "D").astype("int64")
        first = anchor_day - W
        start, stop = np.searchsorted(days, [first, anchor_day])
        local_idx = (days[start:stop] - first).astype("int64")
        assert np.all((local_idx >= 0) & (local_idx < W))
        x[local_idx] = values[start:stop]
        return x, np.isfinite(x).astype(np.float32)


    def recorded_window(self, person_id: int, anchor, W: int) -> np.ndarray:
        """Recorded indicators distinguish no row from recorded-but-QC-failed."""
        recorded = np.zeros((W,len(FEATURES)), dtype=np.float32)
        item = self.by_pid.get(int(person_id))
        if item is None:
            return recorded
        days, _, flags = item
        anchor_day = np.datetime64(pd.Timestamp(anchor).date(), "D").astype("int64")
        first = anchor_day - W
        start, stop = np.searchsorted(days, [first, anchor_day])
        recorded[(days[start:stop] - first).astype(int)] = flags[start:stop]
        return recorded


def recency_and_never(mask: np.ndarray, W: int) -> Tuple[np.ndarray, np.ndarray]:
    """Days since last valid per feature, never-observed indicator.

    Missing after a valid day increments 1; observed day has gap 0.
    Pre-first-observation gaps use an arbitrary clipped counter and MUST be
    paired with never-observed mask to avoid confusing it with a real delay.
    """
    delta = np.zeros_like(mask, dtype=np.float32)
    never = np.zeros_like(mask, dtype=np.float32)
    last = np.full(mask.shape[1], -1, dtype=np.int32)
    for t in range(W):
        found = mask[t] > 0
        last[found] = t
        missing = last < 0
        never[t] = missing.astype(np.float32)
        delta[t] = np.where(found, 0, np.where(missing, t + 1, t - last))
    return np.log1p(np.clip(delta, 0, W)), never


def participant_relative(x: np.ndarray, mask: np.ndarray,
                         train_sd: np.ndarray, min_history: int = 5):
    """Causal *within-window* prefix mean: no future-day leakage.

    Missing relative values = 0, with dedicated relative validity mask.
    Denominator is population TRAINING SD, not a fragile subject-level SD.
    """
    W, F = x.shape
    rel = np.zeros((W, F), dtype=np.float32)
    rel_mask = np.zeros((W, F), dtype=np.float32)
    count = np.zeros(F, dtype=np.int32)
    total = np.zeros(F, dtype=np.float64)
    for t in range(W):
        valid = mask[t].astype(bool)
        eligible = valid & (count >= min_history)
        if np.any(eligible):
            rel[t, eligible] = ((x[t, eligible] - total[eligible] / count[eligible])
                                / train_sd[eligible])
            rel_mask[t, eligible] = 1.
        total[valid] += x[t, valid]
        count[valid] += 1
    return rel, rel_mask


def build_input(x: np.ndarray, mask: np.ndarray, mean: np.ndarray, sd: np.ndarray,
                mode: str, min_baseline_days: int, recorded: np.ndarray | None = None):
    normalized = np.where(mask > 0, (x - mean) / sd, 0).astype(np.float32)
    normalized[~np.isfinite(normalized)] = 0.0
    if mode == "values":
        return normalized
    if mode == "masks":
        return mask.astype(np.float32)
    if mode == "values_masks":
        return np.concatenate([normalized, mask], axis=1)
    delta, never = recency_and_never(mask, len(mask))
    if mode == "values_masks_gaps":
        return np.concatenate([normalized, mask, delta, never], axis=1)
    if mode in ("values_masks_gaps_relative", "values_masks_gaps_relative_recorded"):
        relative, rmask = participant_relative(x, mask, sd, min_baseline_days)
        parts = [normalized, relative, rmask, mask, delta, never]
        if mode.endswith("_recorded"):
            if recorded is None:
                raise ValueError("Recorded flags are required for QC-aware input mode")
            parts.append(recorded.astype(np.float32))
        return np.concatenate(parts, axis=1)
    raise ValueError(f"Unknown input mode {mode}")


def summarize_train_scaler(rows: pd.DataFrame, daily: DailyIndex, W: int):
    """Fit train-only observed-value means/SDs; never fit on test persons."""
    sums = np.zeros(len(FEATURES), dtype="float64")
    sums2 = np.zeros(len(FEATURES), dtype="float64")
    counts = np.zeros(len(FEATURES), dtype="float64")
    for row in rows.itertuples(index=False):
        x, m = daily.window(row.person_id, row.index_date, W)
        arr = np.where(m > 0, x, 0.0)
        sums += arr.sum(0, dtype=np.float64)
        sums2 += (arr.astype(np.float64)**2).sum(0)
        counts += m.sum(0, dtype=np.float64)
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts>0)
    vari = np.maximum(np.divide(sums2, counts, out=np.zeros_like(sums2), where=counts>0) - mean**2, 0)
    sd = np.sqrt(vari)
    sd[sd < 1e-5] = 1.0
    return mean.astype(np.float32), sd.astype(np.float32), counts


def make_static_matrices(dfs: Dict[str,pd.DataFrame]):
    """Nine demographic feature groups, fit encoders/scalers on TRAIN only."""
    train=dfs['train']
    numeric_stats={}
    for col in STATIC_NUMERIC:
        arr=pd.to_numeric(train[col],errors='coerce')
        mu=float(arr.dropna().mean()) if arr.notna().any() else 0.
        sd=float(arr.dropna().std()) if arr.notna().sum()>1 else 1.
        if not np.isfinite(sd) or sd<1e-6: sd=1.
        numeric_stats[col]={'mean':mu,'std':sd}
    levels={}
    for col in STATIC_CATEGORICAL:
        vocabulary=sorted(train[col].fillna('missing').astype(str).unique().tolist())
        for extra in ('missing','unknown'):
            if extra not in vocabulary: vocabulary.append(extra)
        levels[col]=vocabulary
    out={}
    for split,df in dfs.items():
        parts=[]
        for col in STATIC_NUMERIC:
            stat=numeric_stats[col]
            x=pd.to_numeric(df[col],errors='coerce').fillna(stat['mean'])
            parts.append(((x.to_numpy(dtype=np.float32)-stat['mean'])/stat['std'])[:,None])
        for col in STATIC_CATEGORICAL:
            v=df[col].fillna('missing').astype(str)
            v=v.where(v.isin(levels[col]),'unknown')
            parts.append(np.column_stack([(v==lvl).to_numpy(dtype=np.float32)
                                          for lvl in levels[col]]))
        out[split]=np.concatenate(parts,axis=1).astype('float32')
    return out, {'numerics':numeric_stats,'categories':levels}


class LandmarkDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, daily: DailyIndex, demographics: np.ndarray,
                 W: int, mean: np.ndarray, sd: np.ndarray, mode: str,
                 min_baseline_days: int, min_coverage: float = 0.0):
        self.rows = rows.reset_index(drop=True)
        self.demographics = demographics
        self.daily = daily
        self.W = W
        self.mean = mean
        self.sd = sd
        self.mode = mode
        self.min_baseline_days = min_baseline_days
        # Evaluate coverage before constructing Dataset indices. This is computed
        # using history only, not future labels. Same filter in all splits.
        if min_coverage > 0:
            keep = []
            for row in self.rows.itertuples(index=False):
                _, m = daily.window(row.person_id, row.index_date, W)
                coverage = [m[:, [FEATURES.index(v) for v in group]].any(axis=1).mean()
                            for group in (ACTIVITY, SLEEP, HR, HR_ZONES)]
                keep.append(min(coverage) >= min_coverage)
            keep = np.asarray(keep, dtype=bool)
            self.rows = self.rows.loc[keep].reset_index(drop=True)
            self.demographics = demographics[keep]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        x, mask = self.daily.window(int(row.person_id), row.index_date, self.W)
        rec = (self.daily.recorded_window(int(row.person_id),row.index_date,self.W)
               if self.mode.endswith("_recorded") else None)
        input_ = build_input(x, mask, self.mean, self.sd, self.mode,
                             self.min_baseline_days,recorded=rec)
        return (torch.from_numpy(input_), torch.from_numpy(self.demographics[idx]),
                torch.tensor(float(row.y), dtype=torch.float32))


class MissingnessAwareLSTM(nn.Module):
    def __init__(self, feature_dim: int, static_dim: int, hidden: int = 64,
                 dropout: float = .20):
        super().__init__()
        self.lstm = nn.LSTM(feature_dim, hidden, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout),
                                        nn.Linear(hidden + static_dim, 1))

    def forward(self, daily, static):
        _, (hidden, _) = self.lstm(daily)
        joined = torch.cat([hidden[-1], static], dim=-1)
        return self.classifier(joined).squeeze(-1)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Aggregate performance; caller must not disseminate small-cell metrics."""
    if len(y) == 0:
        return {"auroc":None,"auprc":None,"brier":None,"observed_prevalence":None}
    unique = np.unique(y)
    result = {"auroc":float(roc_auc_score(y,p)) if len(unique)==2 else None,
              "auprc":float(average_precision_score(y,p)) if len(unique)==2 else None,
              "brier":float(brier_score_loss(y,p)),
              "observed_prevalence":float(y.mean())}
    return result


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    labels, probs = [], []
    for x, static, y in loader:
        p = torch.sigmoid(model(x.to(device), static.to(device))).cpu().numpy()
        labels.extend(y.numpy().tolist())
        probs.extend(p.tolist())
    y = np.asarray(labels, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    return safe_metrics(y,p)


def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch=1, log_every=100, stop_state=None):
    model.train()
    running, count = 0.0, 0
    started = time.monotonic()
    for step, (x, static, y) in enumerate(loader, start=1):
        if stop_state is not None and stop_state.get("requested"):
            return None
        x, static, y = x.to(device), static.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, static)
        loss = loss_fn(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(loss.item())*len(y)
        count += len(y)
        if log_every > 0 and step % log_every == 0:
            print(f"epoch={epoch:02d} step={step:,}/{len(loader):,} "
                  f"loss_so_far={running / max(1, count):.5f} elapsed_min={(time.monotonic()-started)/60:.1f}",
                  flush=True)
    return running / max(count, 1)


def save_cloud_bytes(uri: str, data: bytes):
    if uri.startswith("gs://"):
        try:
            import gcsfs
        except ImportError as exc:
            raise RuntimeError("Install gcsfs in Workbench") from exc
        with gcsfs.GCSFileSystem().open(uri, "wb") as f:
            f.write(data)
    else:
        dst = Path(uri)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)




def read_cloud_bytes(uri: str) -> bytes:
    if uri.startswith("gs://"):
        import gcsfs
        with gcsfs.GCSFileSystem().open(uri, "rb") as f:
            return f.read()
    return Path(uri).read_bytes()


def cloud_exists(uri: str) -> bool:
    if uri.startswith("gs://"):
        import gcsfs
        return gcsfs.GCSFileSystem().exists(uri)
    return Path(uri).exists()


def save_json(uri: str, obj: dict):
    save_cloud_bytes(uri, (json.dumps(obj, indent=2, default=str) + "\n").encode())


def save_training_checkpoint(uri: str, *, epoch: int, model, optimizer, best_state,
                             best_score: float, best_epoch: int, stale: int,
                             history: list, args, mean, sd, static_schema,
                             input_dim: int, static_dim: int, train_generator,
                             status: str = "running"):
    # Checkpoint is protected derived research data: store ONLY in Workbench GCS.
    data = {
        "checkpoint_version": 2,
        "status": status,
        "epoch": epoch,
        "model_state": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "best_state": best_state,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "stale": stale,
        "history": history,
        "config": {
            "root": args.root,
            "daily_uri": args.daily_uri,
            "landmarks_uri": args.landmarks_uri,
            "horizon": args.horizon,
            "window": args.window,
            "input_mode": args.input_mode,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "seed": args.seed,
            "train_neg_ratio": args.train_neg_ratio,
            "min_coverage": args.min_coverage,
            "min_baseline_days": args.min_baseline_days,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "pos_weight": args.pos_weight,
            "val_every": args.val_every,
        },
        "mean": mean,
        "sd": sd,
        "static_schema": static_schema,
        "input_dim": input_dim,
        "static_dim": static_dim,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
        "rng_loader": train_generator.get_state(),
    }
    buf = io.BytesIO()
    torch.save(data, buf)
    save_cloud_bytes(uri, buf.getvalue())
    print(f"Checkpoint saved: {uri} (epoch={epoch}, status={status})", flush=True)


def restore_training_checkpoint(uri, *, model, optimizer, args,
                                mean, sd, static_schema, input_dim, static_dim,
                                train_generator):
    # Only restore a checkpoint that THIS SCRIPT saved in YOUR authorized bucket.
    old = torch.load(io.BytesIO(read_cloud_bytes(uri)), map_location="cpu", weights_only=False)
    if old.get("checkpoint_version") != 2:
        raise RuntimeError("Checkpoint incompatible with this overnight script")
    current = {
        "root": args.root, "daily_uri": args.daily_uri, "landmarks_uri": args.landmarks_uri,
        "horizon": args.horizon, "window": args.window,
        "input_mode": args.input_mode, "hidden": args.hidden,
        "dropout": args.dropout, "seed": args.seed,
        "train_neg_ratio": args.train_neg_ratio, "min_coverage": args.min_coverage,
        "min_baseline_days": args.min_baseline_days, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "pos_weight": args.pos_weight, "val_every": args.val_every,
    }
    if current != old["config"]:
        differences = {k:(old["config"].get(k),v)
                       for k,v in current.items() if old["config"].get(k) != v}
        raise ValueError(f"Cannot resume with changed configuration: {differences}")
    if input_dim != old["input_dim"] or static_dim != old["static_dim"]:
        raise ValueError("Mismatch in input/demographic dimensions on resume")
    if not np.allclose(mean, old["mean"], atol=1e-6) or not np.allclose(sd,old["sd"],atol=1e-6):
        raise ValueError("Train-set scaler changed; source data or split may have changed")
    if static_schema != old["static_schema"]:
        raise ValueError("Demographic category schema changed; refusing unsafe resume")
    model.load_state_dict(old["model_state"])
    optimizer.load_state_dict(old["optimizer_state"])
    torch.set_rng_state(old["rng_torch"])
    if torch.cuda.is_available() and old["rng_cuda"] is not None:
        torch.cuda.set_rng_state_all(old["rng_cuda"])
    np.random.set_state(old["rng_numpy"])
    random.setstate(old["rng_python"])
    train_generator.set_state(old["rng_loader"])
    print(f"RESTORED checkpoint: completed epoch={old['epoch']}; best epoch={old['best_epoch']}",flush=True)
    return old


def preflight(args, root, output_root):
    from pyarrow import dataset as ds
    landmarks_uri = args.landmarks_uri or f"{root}/prediction_landmarks"
    daily_uri = args.daily_uri or f"{root}/fitbit_daily"
    print("Preflight: checking previously exported Parquet schemas and GCS permissions",flush=True)
    landmarks = dataset_from_uri(landmarks_uri)
    daily = dataset_from_uri(daily_uri)
    needs_lm = ["person_id","index_date","outcome_type",f"label_{args.horizon}d"]+STATIC_NUMERIC+STATIC_CATEGORICAL+AUDIT_COLUMNS
    needs_d = RAW_FIELDS
    lm_missing = [c for c in needs_lm if c not in landmarks.schema.names]
    d_missing = [c for c in needs_d if c not in daily.schema.names]
    if lm_missing or d_missing:
        raise ValueError(f"Parquet columns missing. landmarks={lm_missing}; daily={d_missing}. "
                         "The BigQuery connection alone does NOT create these processed Parquet exports.")
    test_uri = output_root + "/preflight.json"
    save_json(test_uri, {"result":"ok", "horizon_days":args.horizon,
                        "timestamp_utc":datetime.now(timezone.utc).isoformat(),
                        "daily_features":FEATURES})
    print("PREFLIGHT PASSED: schema readable and output GCS writable",flush=True)
    print("RESULTS PREFIX:",output_root,flush=True)

def global_gradientshap(model, train_data: LandmarkDataset,
                        test_data: LandmarkDataset, args, device):
    """Optional population-level value attributions, no participant-level export.

    - 1 test window per participant to prevent over-weighting frequent wearers.
    - Baseline sequences are sampled from TRAIN ONLY.
    - Masks, gaps, relative deviations and demographics stay FIXED for the
      target while attributing the standardized measured-value channels.
    - Naive interpolation of binary masks is deliberately avoided.
    - Attributions are predictive associations, not causal effects.
    """
    try:
        from captum.attr import GradientShap
    except ImportError as exc:
        raise RuntimeError("Install captum for --explain-gradshap") from exc
    if args.input_mode in ("values", "masks"):
        raise ValueError("GradientSHAP requires values + masks (+ optional other channels)")
    f = len(FEATURES)
    # Select a single landmark for each unique person, then a deterministic
    # subset, so repeated landmarks do not dominate interpretation.
    selected = (test_data.rows.reset_index().groupby("person_id",sort=False)
                .head(1)["index"].to_numpy(dtype=int))
    rng = np.random.default_rng(args.seed)
    if len(selected) > args.explain_persons:
        selected = rng.choice(selected,size=args.explain_persons,replace=False)
    if len(selected) <= 20:
        print("GradientSHAP skipped: <=20 independent participants selected")
        return None
    n_ref = min(args.explain_baselines, len(train_data))
    refidx = rng.choice(len(train_data),size=n_ref,replace=False)
    baselines = torch.stack([train_data[int(i)][0][:,:f] for i in refidx]).to(device)

    def value_forward(values, other_channels, target_mask, static):
        # Keep unavailable physiology at zero even during interpolations.
        return model(torch.cat([values * target_mask, other_channels],dim=-1),static)

    shap = GradientShap(value_forward)
    attr_sum = np.zeros((args.window,f),dtype=np.float64)
    n_done=0
    model.eval()
    for start in range(0,len(selected),args.explain_batch_size):
        idxs=selected[start:start+args.explain_batch_size]
        data=[test_data[int(i)] for i in idxs]
        arr=torch.stack([d[0] for d in data]).to(device)
        static=torch.stack([d[1] for d in data]).to(device)
        mask_start = (3*f if "relative" in args.input_mode else f)
        mask = arr[:,:,mask_start:mask_start+f]
        attribution = shap.attribute(
            arr[:,:,:f], baselines=baselines,
            additional_forward_args=(arr[:,:,f:],mask,static),
            n_samples=args.explain_n_samples,stdevs=args.explain_noise)
        # Magnitude averaged over participants; do NOT publish per-row results.
        attr_sum += attribution.detach().abs().cpu().numpy().sum(axis=0)
        n_done += len(idxs)
    daily = (attr_sum / n_done).astype(np.float32)
    global_feat = daily.mean(axis=0)
    return {"n_distinct_subjects":n_done,"feature_names":FEATURES,
            "mean_absolute_by_feature":global_feat.tolist(),
            "mean_absolute_by_day_and_feature":daily.tolist(),
            "reference_distribution":"sampled TRAIN windows; target binary masks fixed",
            "interpretation":"noncausal expected-gradient attribution to values only"}

def train(args):
    seed_everything(args.seed)
    began = time.monotonic()
    stop_state = {"requested": False}
    def _request_stop(signum, frame):
        stop_state["requested"] = True
        print(f"Received signal {signum}; stopping after current batch. "
              "Only fully completed epochs can be resumed.", flush=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _request_stop)

    device = get_device()
    print("PyTorch:",torch.__version__, "device:",device,flush=True)
    if device.type == 'cuda':
        print("GPU:",torch.cuda.get_device_name(0),flush=True)
    print("CPU cores:",os.cpu_count(),flush=True)
    root = args.root.rstrip("/")
    landmarks_uri = args.landmarks_uri or f"{root}/prediction_landmarks"
    daily_uri = args.daily_uri or f"{root}/fitbit_daily"
    output_root = args.output.rstrip("/") + "/" + args.run_id
    ckpt_uri = output_root + "/latest.pt"
    if args.preflight_only:
        preflight(args,root,output_root)
        return {"preflight":"ok"}
    preflight(args,root,output_root)
    if not args.resume and cloud_exists(ckpt_uri):
        raise RuntimeError(f"Checkpoint already exists at {ckpt_uri}. "
                           "Pass --resume to continue, or use another --run-id. "
                           "Refusing to overwrite your previous run.")
    if args.resume and not cloud_exists(ckpt_uri):
        raise RuntimeError(f"--resume set, but checkpoint not found: {ckpt_uri}")
    print("Loading EVER-MDD patients only; recurrent diagnosis labels, uncapped val/test",flush=True)
    landmarks = read_landmarks(landmarks_uri,args.horizon)
    frames = patient_split(landmarks,args.seed)
    # Keep protected patient-level split assignments in the authorized GCS bucket
    # so Elastic Net and Transformer can reuse exactly the same person splits.
    patients=(frames.groupby('person_id',as_index=False)
              .agg(split=('split','first'),positive_any=('y','max'),
                   n_MDD_dates=('n_mdd_recorded_dates','first')))
    buffer=io.BytesIO()
    patients.to_parquet(buffer,index=False)
    save_cloud_bytes(output_root+'/participant_splits.parquet',buffer.getvalue())
    source_status=load_cohort_status(root+'/mdd_participant_status')
    stats=cohort_statistics(frames,source_status)
    save_json(output_root+'/cohort_stats.json',stats)
    print('COHORT STATISTICS (small cells suppressed):',json.dumps(stats,indent=2),flush=True)
    split_frames={k: frames.loc[frames.split.eq(k)].reset_index(drop=True)
                  for k in ('train','val','test')}
    split_frames['train']=sample_training_landmarks(split_frames['train'],args.train_neg_ratio,args.seed)
    debug_eval = args.max_eval_landmarks is not None
    for k in ('val','test'):
        split_frames[k]=cap_eval_for_debug(split_frames[k],args.max_eval_landmarks,
                                            args.seed+(1 if k=='val' else 2))
    selected=set().union(*(set(d.person_id.tolist()) for d in split_frames.values()))
    if args.daily_cache == "sqlite":
        print("Creating / reusing disk-backed daily index. Fitbit data is NOT loaded into RAM.",flush=True)
        index = build_disk_daily_index(daily_uri,selected,args.cache_dir,rebuild=args.rebuild_cache)
    else:
        print("WARNING: RAM mode may exceed Workbench memory with 68M Fitbit rows",flush=True)
        daily_df=derive_clean_daily(load_daily_for_selected_participants(daily_uri,selected))
        index=DailyIndex(daily_df)
        del daily_df
    mean,sd,counts=summarize_train_scaler(split_frames['train'],index,args.window)
    if np.any(counts==0):
        absent=[FEATURES[i] for i in np.where(counts==0)[0]]
        raise ValueError(f"No valid train values for: {absent}")
    static_matrices,static_schema=make_static_matrices(split_frames)
    datasets={k: LandmarkDataset(df,index,static_matrices[k],args.window,mean,sd,
                                   args.input_mode,args.min_baseline_days,args.min_coverage)
              for k,df in split_frames.items()}
    if any(len(d)==0 for d in datasets.values()):
        raise ValueError("A data split is empty after coverage filtering")
    if any(d.rows.y.nunique()<2 for d in datasets.values()):
        raise ValueError("Each split needs positive and negative labels")
    for name,ds_ in datasets.items():
        print(f"{name}: {len(ds_):,} windows, "
              f"participants={safe_count(ds_.rows.person_id.nunique())}, "
              f"positive windows={safe_count(int(ds_.rows.y.sum()))}",flush=True)
    generator=torch.Generator().manual_seed(args.seed)
    loaders={}
    for name,ds_ in datasets.items():
        opts={"batch_size":args.batch_size,"shuffle":name=='train',
              "num_workers":args.num_workers,"pin_memory":device.type=='cuda'}
        if name=='train':
            opts['generator']=generator
        if args.num_workers:
            opts['persistent_workers']=True
            opts['prefetch_factor']=2
        loaders[name]=DataLoader(ds_,**opts)
    input_dim=datasets['train'][0][0].shape[1]
    static_dim=static_matrices['train'].shape[1]
    model=MissingnessAwareLSTM(input_dim,static_dim,
                               hidden=args.hidden,dropout=args.dropout).to(device)
    pos=int(datasets['train'].rows.y.sum())
    neg=len(datasets['train'])-pos
    weight=(neg/pos) if args.pos_weight=='auto' else float(args.pos_weight)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight],device=device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    history=[]; best_score=-np.inf; best_epoch=0; best_state=None; stale=0; last_epoch=0
    if args.resume:
        old=restore_training_checkpoint(ckpt_uri,model=model,optimizer=optimizer,args=args,
                 mean=mean,sd=sd,static_schema=static_schema,input_dim=input_dim,
                 static_dim=static_dim,train_generator=generator)
        last_epoch=old['epoch']; best_score=old['best_score']
        best_epoch=old['best_epoch']; best_state=old['best_state']
        history=old['history']; stale=old['stale']
    else:
        # Save BEFORE epoch one, so prep/first-run config is discoverable.
        save_training_checkpoint(ckpt_uri,epoch=0,model=model,optimizer=optimizer,
             best_state=best_state,best_score=best_score,best_epoch=best_epoch,stale=stale,
             history=history,args=args,mean=mean,sd=sd,static_schema=static_schema,
             input_dim=input_dim,static_dim=static_dim,train_generator=generator,
             status='initialised')
    if last_epoch>=args.epochs:
        print(f"Last checkpoint completed {last_epoch} epochs, "
              f"which meets --epochs={args.epochs}",flush=True)
    for epoch in range(last_epoch+1,args.epochs+1):
        if stop_state['requested']:
            break
        if args.max_hours is not None and (time.monotonic()-began)/3600 >= args.max_hours:
            print("Reached --max-hours before starting a new epoch; safely exiting",flush=True)
            break
        start=time.monotonic()
        train_loss=train_one_epoch(model,loaders['train'],loss_fn,optimizer,device,
                                   epoch=epoch,log_every=args.log_every,
                                   stop_state=stop_state)
        if train_loss is None:
            print("Interrupted mid-epoch. Last FULL epoch remains in GCS checkpoint.",flush=True)
            return {"status":"interrupted_mid_epoch","checkpoint":ckpt_uri}
        # Always validate first epoch, then every N epochs, and final epoch.
        do_val=(epoch==1 or epoch % args.val_every==0 or epoch==args.epochs)
        val=evaluate(model,loaders['val'],device) if do_val else None
        score=val['auprc'] if val else None
        if score is not None:
            if score>best_score+args.min_delta:
                best_score=score;best_epoch=epoch
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                stale=0
            else:
                stale+=1
        elapsed=time.monotonic()-start
        record={"epoch":epoch,"train_loss":round(train_loss,6),
                "val_AUPRC":None if not val else val['auprc'],
                "val_AUROC":None if not val else val['auroc'],
                "epoch_minutes":round(elapsed/60,2),"best_epoch":best_epoch}
        history.append(record)
        print("EPOCH SUMMARY:",json.dumps(record),flush=True)
        save_training_checkpoint(ckpt_uri,epoch=epoch,model=model,optimizer=optimizer,
             best_state=best_state,best_score=best_score,best_epoch=best_epoch,stale=stale,
             history=history,args=args,mean=mean,sd=sd,static_schema=static_schema,
             input_dim=input_dim,static_dim=static_dim,train_generator=generator)
        save_json(output_root+'/history.json',{"run_id":args.run_id,"epochs":history,
                              "updated_utc":datetime.now(timezone.utc).isoformat(),
                              "debug_eval_capped":debug_eval})
        if val is not None and stale>=args.patience:
            print('Early stopping: validation AUPRC failed to improve',flush=True)
            break
        if stop_state['requested']:
            break
    if best_state is None:
        print("No validated epoch yet. Resume with --resume.",flush=True)
        return {"status":"partial","checkpoint":ckpt_uri}
    # If the requested time budget expires, do NOT do a long final test inference.
    if args.max_hours is not None and (time.monotonic()-began)/3600 >= args.max_hours:
        print("Time budget reached: best weights saved in latest.pt. "
              "Resume to complete testing.",flush=True)
        return {"status":"partial","checkpoint":ckpt_uri}
    if stop_state['requested']:
        print("Stop requested: checkpoint saved, resume later.",flush=True)
        return {"status":"partial","checkpoint":ckpt_uri}
    model.load_state_dict(best_state)
    print(f"Evaluating BEST epoch={best_epoch} on complete val/test",flush=True)
    val_metrics=evaluate(model,loaders['val'],device)
    test_metrics=evaluate(model,loaders['test'],device)
    report={
        "study":"All of Us Fitbit, recurrent MDD-coded diagnosis within horizon; ever-MDD patient cohort",
        "root":root,"run_id":args.run_id,"window_days":args.window,"horizon_days":args.horizon,
        "feature_names":FEATURES,"input_mode":args.input_mode,
        "train_negative_sampling_ratio":args.train_neg_ratio,
        "debug_evaluation_capped":debug_eval,
        "warning":"Cohort is conditioned on ever having MDD in accessible EHR: performance does NOT generalize to undiagnosed or general population. "
                   "Repeated records need not be separate episodes. Training negative sampling affects calibration. All protected outputs stay in Workbench.",
        "best_epoch":best_epoch,"validation":val_metrics,"test":test_metrics,
        "n_train_windows":len(datasets['train']),"n_val_windows":len(datasets['val']),
        "n_test_windows":len(datasets['test']),
        "config":vars(args),"history":history,
    }
    buf=io.BytesIO()
    torch.save({"state_dict":best_state,"model_input_dim":input_dim,
                "static_schema":static_schema,"feature_mean":mean,
                "feature_sd":sd,"features":FEATURES,"args":vars(args)},buf)
    save_cloud_bytes(output_root+'/best_lstm.pt',buf.getvalue())
    if args.explain_gradshap:
        explanation=global_gradientshap(model,datasets['train'],datasets['test'],args,device)
        if explanation is not None:
            save_json(output_root+'/gradshap_global.json',explanation)
            print("Aggregated GradientSHAP saved",flush=True)
    save_json(output_root+'/summary.json',report)
    save_json(output_root+'/status.json',{"status":"complete","best_epoch":best_epoch,
               "finished_utc":datetime.now(timezone.utc).isoformat(),
               "test":test_metrics,"debug_eval_capped":debug_eval})
    print("FINISHED: aggregate metrics",json.dumps(test_metrics,indent=2),flush=True)
    print("OUTPUT:",output_root,flush=True)
    if debug_eval:
        print("WARNING: capped evaluation cannot be reported as representative results",flush=True)
    return report

def get_parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--root",default=os.environ.get("MDD_PARQUET_ROOT", ""),help="Required: recurrent MDD new-run GCS root")
    p.add_argument("--daily-uri",default=None)
    p.add_argument("--landmarks-uri",default=None)
    p.add_argument("--output",default=None,help="Workbench GCS prefix; never use personal laptop")
    p.add_argument("--run-id",default="recurrent_mdd_lstm_180d_90d_v1",help="Independent run ID for recurrent cohort; do not overwrite first-MDD run")
    p.add_argument("--preflight-only",action="store_true",help="Check GCS Parquet schemas and output access without loading participant rows")
    p.add_argument("--resume",action="store_true",help="Resume previous run from output/run-id/latest.pt")
    p.add_argument("--window",type=int,default=180,choices=[30,60,90,120,180])
    p.add_argument("--horizon",type=int,default=90,choices=[90],help="SQL rebuild currently exports label_90d only")
    p.add_argument("--input-mode",default="values_masks_gaps_relative_recorded",
        choices=["values","masks","values_masks","values_masks_gaps",
                 "values_masks_gaps_relative","values_masks_gaps_relative_recorded"])
    p.add_argument("--min-baseline-days",type=int,default=5)
    p.add_argument("--min-coverage",type=float,default=0.)
    p.add_argument("--train-neg-ratio",type=float,default=10.,help="Training-only negative:positive sampling ratio; -1 keeps all negatives")
    p.add_argument("--max-eval-landmarks",type=int,default=None,help="DEBUG ONLY: changes prevalence, not for publication")
    p.add_argument("--daily-cache",choices=["sqlite","ram"],default="sqlite",
        help="Disk-backed SQLite daily cache avoids loading tens of millions of daily rows into Pandas RAM")
    p.add_argument("--cache-dir",default=os.environ.get("MDD_CACHE_DIR","/home/jupyter/mdd_lstm_cache"),
        help="Protected Workbench-local disk directory, requires sufficient free disk space")
    p.add_argument("--rebuild-cache",action="store_true",help="Rebuild an existing SQLite cache for troubleshooting")
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--patience",type=int,default=4,help="Number of validation checks without improvement")
    p.add_argument("--val-every",type=int,default=2,help="Full validation every N epochs (first epoch also)")
    p.add_argument("--min-delta",type=float,default=0.0001)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--log-every",type=int,default=100,help="Training batch progress print frequency; 0 disables")
    p.add_argument("--max-hours",type=float,default=None,help="Gracefully stop after this runtime at epoch boundary; use --resume later")
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--weight-decay",type=float,default=.0001)
    p.add_argument("--dropout",type=float,default=.2)
    p.add_argument("--pos-weight",default="1.0")
    p.add_argument("--explain-gradshap",action="store_true")
    p.add_argument("--explain-persons",type=int,default=128)
    p.add_argument("--explain-baselines",type=int,default=12)
    p.add_argument("--explain-batch-size",type=int,default=8)
    p.add_argument("--explain-n-samples",type=int,default=8)
    p.add_argument("--explain-noise",type=float,default=.01)
    p.add_argument("--seed",type=int,default=42)
    return p


def main():
    p=get_parser()
    args=p.parse_args()
    if args.train_neg_ratio < 0:
        args.train_neg_ratio=None
    if not args.root.startswith('gs://'):
        p.error('Pass --root gs://.../fitbit_mdd_cvd/recurrent_runs/<new_run_id>; old cohort is incompatible')
    if args.output is None:
        args.output=args.root.rstrip('/')+'/lstm_model_runs' 
    if not 0<=args.min_coverage<=1:
        p.error('--min-coverage must lie between 0 and 1')
    if args.val_every<1 or args.num_workers<0 or args.batch_size<1:
        p.error('val-every>=1, num-workers>=0, batch-size>=1 required')
    if args.run_id in ('','.','..') or '/' in args.run_id:
        p.error('--run-id must be a simple folder name without /')
    if args.resume and args.preflight_only:
        p.error('Cannot combine --resume with --preflight-only')
    if args.max_hours is not None and args.max_hours <= 0:
        p.error('--max-hours must be positive')
    if not args.output.startswith('gs://'):
        print('WARNING: output is not gs://. Only use local output inside authorized Workbench.',flush=True)
    train(args)

if __name__ == "__main__":
    main()
