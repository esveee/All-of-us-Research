"""Synthetic, no All of Us participant data. Run within Workbench before extraction."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_recurrent_mdd_lstm import (
 FEATURES,ACTIVITY,SLEEP,HR,HR_ZONES,STATIC_NUMERIC,STATIC_CATEGORICAL,
 derive_clean_daily,patient_split,cohort_statistics,make_static_matrices,
 build_input,MissingnessAwareLSTM)

def main():
    assert len(FEATURES)==17
    assert len(ACTIVITY)==4 and len(SLEEP)==6 and len(HR)==4 and len(HR_ZONES)==3
    assert len(STATIC_NUMERIC)+len(STATIC_CATEGORICAL)==9
    # Test QC and missing derived stage when denominator missing.
    rows=pd.DataFrame([{'steps':500,'lightly_active_minutes':22,'fairly_active_minutes':15,
      'very_active_minutes':9,'sleep_minutes':400,'sleep_deep_minutes':80,
      'sleep_light_minutes':200,'sleep_rem_minutes':100,'sleep_wake_minutes':20,
      'sleep_efficiency':.85,'hr_mean_bpm':75,'hr_sd_bpm':8,'hr_p10_bpm':65,
      'hr_p90_bpm':90,'hr_zone_fat_burn_minutes':35,'hr_zone_cardio_minutes':15,
      'hr_zone_peak_minutes':0,'steps_valid':1,'sleep_valid':1,'hr_valid':1,
      'hr_zones_valid':1,'steps_recorded':1,'sleep_recorded':1,
      'hr_recorded':1,'hr_zones_recorded':1},
      {'steps':50,'lightly_active_minutes':22,'fairly_active_minutes':15,
      'very_active_minutes':9,'sleep_minutes':100,'sleep_deep_minutes':80,
      'sleep_light_minutes':200,'sleep_rem_minutes':100,'sleep_wake_minutes':20,
      'sleep_efficiency':.85,'hr_mean_bpm':75,'hr_sd_bpm':8,'hr_p10_bpm':65,
      'hr_p90_bpm':90,'hr_zone_fat_burn_minutes':35,'hr_zone_cardio_minutes':15,
      'hr_zone_peak_minutes':0,'steps_valid':0,'sleep_valid':0,'hr_valid':0,
      'hr_zones_valid':0,'steps_recorded':1,'sleep_recorded':1,
      'hr_recorded':1,'hr_zones_recorded':1}])
    cleaned=derive_clean_daily(rows)
    assert cleaned.loc[0,'sleep_rem_pct']==25
    assert np.isnan(cleaned.loc[1,'steps']) and np.isnan(cleaned.loc[1,'sleep_minutes'])
    assert np.isnan(cleaned.loc[1,'hr_sd_bpm']) and np.isnan(cleaned.loc[1,'hr_zone_cardio_minutes'])
    assert cleaned.loc[0,'hr_zone_peak_minutes']==0
    # Synthetic participants, 5 landmarks per person, never split participants.
    rng=np.random.default_rng(3); data=[]
    for pid in range(300):
        positive=(pid%3!=0)
        for dt in range(5):
            row={'person_id':pid+100000,'index_date':pd.Timestamp('2024-01-01')+pd.Timedelta(days=dt*30),
              'y':int(positive and dt>=3),'n_mdd_recorded_dates':1+(pid%4==0),
              'n_mdd_episodes_90d':1+(pid%6==0),
              'mdd_before_first_fitbit':pid%5==0,'prior_mdd_at_landmark':pid%2==0,
              'next_mdd_event_rank':2 if pid%4==0 and dt>=3 else 1,
              'age_at_index':30+pid%40,'bmi':None if pid%8==0 else 20+pid%12}
            for c in STATIC_CATEGORICAL:row[c]=['Group A','Group B'][pid%2]
            data.append(row)
    d=pd.DataFrame(data)
    s=patient_split(d,seed=42)
    assert s.groupby('person_id').split.nunique().max()==1
    stats=cohort_statistics(s)
    print('Synthetic group split stats:', stats['by_split'])
    split={k:s[s.split.eq(k)].reset_index(drop=True) for k in ['train','val','test']}
    mats,schema=make_static_matrices(split)
    assert mats['train'].shape[1]>9
    F=len(FEATURES); W=30
    x=rng.normal(size=(W,F)).astype(np.float32);mask=np.ones((W,F),dtype=np.float32)
    mask[7:14,2]=0;x[7:14,2]=np.nan
    rec=np.ones((W,F),dtype=np.float32)
    inp=build_input(x,mask,np.zeros(F,dtype=np.float32),np.ones(F,dtype=np.float32),
        'values_masks_gaps_relative_recorded',5,recorded=rec)
    assert inp.shape==(W,F*7),inp.shape
    model=MissingnessAwareLSTM(F*7,mats['train'].shape[1],hidden=64)
    optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
    loss=torch.nn.BCEWithLogitsLoss()
    pred=model(torch.from_numpy(inp[None,:,:]),torch.from_numpy(mats['train'][:1]))
    lossval=loss(pred,torch.tensor([1.0]));lossval.backward();optim.step()
    print('PASS: source features, QC, nine demographics, grouped stratification, 119-channel daily input, LSTM backprop')

if __name__=='__main__':main()
