#!/usr/bin/env python3
"""Rebuild recurrent-MDD-only (case-only) 90-day landmark dataset in All of Us Workbench.

CLI:
  python rebuild_recurrent_mdd.py --mode check
  python rebuild_recurrent_mdd.py --mode run --event-separation-days 0
  python rebuild_recurrent_mdd.py --mode status

Read-only: source processed Fitbit Parquet in the current workspace;
protected participant rows: new workspace GCS. Outputs never leave Workbench.
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(__file__).with_name('.last_recurrent_mdd_job.json')
DEFAULT_BASE_RUN='20261117T085033Z_f987a0cb'

TABLES={
 'concept':{'concept_id','concept_name','concept_code','domain_id','standard_concept','vocabulary_id','invalid_reason'},
 'concept_ancestor':{'ancestor_concept_id','descendant_concept_id'},
 'condition_occurrence':{'person_id','condition_concept_id','condition_start_date'},
 'observation_period':{'person_id','observation_period_start_date','observation_period_end_date'},
 'person':{'person_id','year_of_birth','sex_at_birth_concept_id','race_concept_id','ethnicity_concept_id'},
 'sleep_daily_summary':{'person_id','sleep_date','is_main_sleep','minute_wake'},
 'heart_rate_summary':{'person_id','date','zone_name','minute_in_zone'},
 'heart_rate_intraday':{'person_id','datetime','heart_rate_value'},
 'observation':{'person_id','observation_date','observation_source_concept_id','value_source_concept_id'},
 'measurement':{'person_id','measurement_date','measurement_concept_id','unit_concept_id','value_as_number'}
}
BASE_COLUMNS={'person_id','day','steps','lightly_active_minutes','fairly_active_minutes',
 'very_active_minutes','sleep_minutes','sleep_deep_minutes','sleep_light_minutes',
 'sleep_rem_minutes','sleep_efficiency','hr_mean_bpm','hr_p10_bpm','hr_p90_bpm',
 'hr_minutes_observed','steps_valid','sleep_valid','hr_valid',
 'steps_recorded','sleep_recorded','hr_recorded'}


def resolve(rid, bq=False):
    cmd=['wb','resource','resolve',f'--id={rid}']
    if bq: cmd.append('--bq-path=FULL_PATH')
    p=subprocess.run(cmd,capture_output=True,text=True,check=True)
    ans=p.stdout.strip().strip('`').removeprefix('bq://')
    if not ans or '\n' in ans: raise RuntimeError('Unexpected Workbench resource: '+repr(ans))
    return ans


def config(args):
    cdr=args.cdr or resolve('R2025Q4R6',bq=True)
    bucket=(args.bucket or resolve('processed_data')).rstrip('/')
    if not re.fullmatch(r'[a-z][a-z0-9-]*\.[A-Za-z0-9_]+',cdr):
        raise ValueError('Expected CDR project.dataset, got '+repr(cdr))
    if not re.fullmatch(r'gs://[a-z0-9][a-z0-9_.-]+',bucket):
        raise ValueError('Expected protected gs:// bucket, got '+repr(bucket))
    project=args.project or bucket.split('/')[-1].removeprefix('processed-data-')
    if not re.fullmatch(r'[a-z][a-z0-9-]+',project): raise ValueError('Invalid project '+project)
    base=args.base_root or f'{bucket}/fitbit_mdd_cvd/reprocessed_runs/{DEFAULT_BASE_RUN}'
    if not base.startswith(bucket+'/'):
        raise ValueError('Source Parquet must be inside the current Workbench processed_data bucket')
    return cdr,bucket,project,base.rstrip('/')


def external_config(base):
    from google.cloud import bigquery
    ext=bigquery.ExternalConfig('PARQUET')
    ext.autodetect=True
    ext.source_uris=[base+'/fitbit_daily/part-*.parquet']
    return bigquery.QueryJobConfig(table_definitions={'run_base_fitbit_daily':ext},use_legacy_sql=False)


def preflight(client,location,cdr,bucket,base):
    from google.cloud import storage
    print('CDR:',cdr,'location:',location,flush=True)
    print('Current Workbench storage:',bucket,'existing base:',base,flush=True)
    gcs=storage.Client(project=client.project)
    name,prefix=base[len('gs://'):].split('/',1)
    if not any(gcs.list_blobs(name,prefix=prefix+'/fitbit_daily/',max_results=1)):
        raise RuntimeError('Existing processed Parquet is missing or unreadable: '+base+'/fitbit_daily/')
    for table,required in TABLES.items():
        schema={f.name for f in client.get_table(f'{cdr}.{table}').schema}
        if missing:=required-schema: raise RuntimeError(f'Schema for {table} missing: {sorted(missing)}')
        print('Schema OK:',table,flush=True)
    q='SELECT * FROM run_base_fitbit_daily LIMIT 0'
    job=client.query(q,job_config=external_config(base),location=location)
    fields={f.name for f in job.result().schema}
    if missing:=BASE_COLUMNS-fields:
        raise RuntimeError('Processed base Parquet missing: '+repr(sorted(missing)))
    print('Base parquet feature schema OK',flush=True)
    # Only a synthetic test write, not a participant-level operation.
    sub='fitbit_mdd_cvd/_preflight/recurrent_'+uuid.uuid4().hex[:9]
    uri=bucket+'/'+sub+'/part-*.parquet'
    query=("EXPORT DATA OPTIONS(uri='"+uri+"',FORMAT='PARQUET',OVERWRITE=false) AS "
           "SELECT 1 AS synthetic_value")
    client.query(query,location=location).result()
    print('GCS synthetic write OK; preflight passed',flush=True)


def safe_count(metric,val):
    if val is not None and 0<int(val)<=20:
        return f'{metric}: suppressed (1-20)'
    return f'{metric}: {val}'


def status(client,record):
    from google.cloud import storage
    job=client.get_job(record['job_id'],location=record['location'])
    print('Job:',record['job_id'],'state:',job.state,flush=True)
    print('New dataset:',record['output_root'],flush=True)
    if job.state!='DONE':
        print('The BigQuery job is still executing. Do not start training.',flush=True)
        return
    if job.error_result:
        print('FAILED:',job.error_result,flush=True)
        raise SystemExit(1)
    print('EXPORT COMPLETED SUCCESSFULLY',flush=True)
    for row in job.result():
        print(safe_count(row['metric'],row['value']),flush=True)
    uri=record['output_root'][len('gs://'):]
    bucket,prefix=uri.split('/',1)
    gcs=storage.Client(project=record['project'])
    for folder in ('fitbit_daily','prediction_landmarks','mdd_participant_status'):
        found=any(gcs.list_blobs(bucket,prefix=prefix+'/'+folder+'/',max_results=1))
        print('Export present:',folder,found,flush=True)
        if not found: raise RuntimeError('Missing output folder '+folder)
    print('MDD_PARQUET_ROOT='+record['output_root'],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['check','run','status'],default='check')
    ap.add_argument('--event-separation-days',type=int,default=0,
                    help='0=all distinct MDD-coded dates; 90=first date after >90-day coded gap')
    ap.add_argument('--base-root',default=None,help='Prior processed run GCS root (same workspace)')
    ap.add_argument('--cdr',default=None)
    ap.add_argument('--bucket',default=None)
    ap.add_argument('--project',default=None)
    ap.add_argument('--run-id',default=None)
    ap.add_argument('--wait',action='store_true')
    args=ap.parse_args()
    from google.cloud import bigquery
    if args.mode=='status':
        if not STATE.exists(): ap.error('No local job metadata: '+str(STATE))
        record=json.loads(STATE.read_text())
        client=bigquery.Client(project=record['project'])
        status(client,record)
        return
    cdr,bucket,project,base=config(args)
    client=bigquery.Client(project=project)
    location=client.get_dataset(cdr).location
    preflight(client,location,cdr,bucket,base)
    if args.mode=='check':
        print('CHECK COMPLETE; only synthetic GCS write performed',flush=True)
        return
    if args.event_separation_days<0: ap.error('Negative episode gap is not allowed')
    run_id=args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    if not re.fullmatch(r'[A-Za-z0-9_-]+',run_id): ap.error('Invalid run ID')
    root=f'{bucket}/fitbit_mdd_cvd/recurrent_runs/{run_id}'
    src=Path(__file__).with_name('rebuild_recurrent_mdd.sql').read_text()
    sql=src.replace('{{CDR}}',cdr).replace('{{GCS_OUTPUT}}',root).replace(
        '{{EVENT_SEPARATION_DAYS}}',str(args.event_separation_days))
    if '{{' in sql: raise RuntimeError('Unresolved SQL placeholders')
    print('NOTICE: Intraday HR scan for SD can be expensive; no previous output is overwritten.',flush=True)
    print('MDD label:', 'all distinct diagnosis dates' if args.event_separation_days==0 else
          f'distinct code clusters with >{args.event_separation_days}-day gaps',flush=True)
    job=client.query(sql,job_config=external_config(base),location=location)
    record={'job_id':job.job_id,'location':location,'cdr':cdr,'project':project,
            'base_root':base,'output_root':root,'event_separation_days':args.event_separation_days,
            'submitted_at':datetime.now(timezone.utc).isoformat()}
    STATE.write_text(json.dumps(record,indent=2))
    print('SUBMITTED:',job.job_id,'output:',root,flush=True)
    if args.wait:
        job.result()
        status(client,record)
    else:
        print('Check progress with: python rebuild_recurrent_mdd.py --mode status',flush=True)

if __name__=='__main__': main()
