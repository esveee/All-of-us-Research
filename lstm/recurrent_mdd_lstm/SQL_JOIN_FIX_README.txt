Fix for BigQuery invalidQuery at [320:31]: ambiguous USING(person_id,index_date) after joining selected_mdd_events e by ON. Replaces both subsequent USING clauses with explicit ON against labeled l.

After applying, submit a NEW run: python rebuild_recurrent_mdd.py --mode run --event-separation-days 0
Then: python rebuild_recurrent_mdd.py --mode status

Note: previous failed job is not resumable. This SQL patch was checked statically, not executed against private BigQuery.
