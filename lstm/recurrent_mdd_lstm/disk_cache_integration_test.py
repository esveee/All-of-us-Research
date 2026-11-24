"""END-TO-END synthetic Parquet -> disk-cache -> model input test.

Requires pyarrow, sqlite3. Creates only synthetic records under tempdir.
No BigQuery or participant data. Run within authorized Workbench.
"""
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from train_recurrent_mdd_lstm import (
    FEATURES,ACTIVITY,SLEEP,HR,HR_ZONES,RAW_FIELDS,
    build_disk_daily_index,build_input)


def main():
    with tempfile.TemporaryDirectory(prefix='synthetic_recurrent_') as td:
        t=Path(td)
        parquet=t/'synthetic_fitbit_daily'
        parquet.mkdir()
        records=[]
        for pid in (9990001,9990002):
            for day in range(16):
                if day in (3,4):continue  # two absent calendar days
                rec={name:None for name in RAW_FIELDS}
                rec.update({'person_id':pid,'day':pd.Timestamp('2024-01-01')+pd.Timedelta(days=day)})
                rec.update({'steps_valid':int(day>=6),'sleep_valid':1,
                    'hr_valid':int(day>=6),'hr_zones_valid':int(day>=6),
                    'steps_recorded':1,'sleep_recorded':1,
                    'hr_recorded':1,'hr_zones_recorded':1,
                    'sleep_minutes':420.0,'sleep_deep_minutes':80.,
                    'sleep_light_minutes':240.,'sleep_rem_minutes':100.,
                    'sleep_wake_minutes':40.,'sleep_efficiency':.9})
                for f in ACTIVITY:rec[f]=[7000.,200.,20.,10.][ACTIVITY.index(f)]
                for f in HR:rec[f]=[74.,10.,59.,88.][HR.index(f)]
                for f in HR_ZONES:rec[f]=[25.,15.,0.][HR_ZONES.index(f)]
                records.append(rec)
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(records),preserve_index=False),
                       parquet/'part-0000.parquet')
        idx=build_disk_daily_index(str(parquet),ids=[9990001],cache_dir=str(t/'index'))
        x,mask=idx.window(9990001,pd.Timestamp('2024-01-17'),16)
        assert x.shape==(16,17),x.shape
        assert np.all(mask[3]==0) and np.all(mask[4]==0)
        assert not np.isfinite(x[5,FEATURES.index('hr_mean_bpm')])
        assert np.isfinite(x[6,FEATURES.index('hr_mean_bpm')])
        assert x[6,FEATURES.index('sleep_rem_pct')]==100/420*100
        assert np.isfinite(x[6,FEATURES.index('hr_zone_peak_minutes')])
        r=idx.recorded_window(9990001,pd.Timestamp('2024-01-17'),16)
        assert r[5,FEATURES.index('hr_sd_bpm')]==1  # recorded, but QC-failed
        assert r[3,FEATURES.index('hr_sd_bpm')]==0  # absent date
        s=build_input(x,mask,np.zeros(17,dtype=np.float32),
            np.ones(17,dtype=np.float32),'values_masks_gaps_relative_recorded',5,recorded=r)
        assert s.shape==(16,119)
        again=build_disk_daily_index(str(parquet),ids=[9990001],cache_dir=str(t/'index'))
        assert np.array_equal(again.window(9990001,pd.Timestamp('2024-01-17'),16)[1],mask)
    print('END-TO-END SYNTHETIC PARQUET/CACHE/LSTM INPUT TEST PASSED')

if __name__=='__main__': main()
