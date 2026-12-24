-- one fact sheet per run: a case's checks are planned once, so there is no second round. of a run that had one, the
-- later sheet stays

delete from agent.fact_sheets s using agent.fact_sheets later
 where later.case_id = s.case_id and later.fence = s.fence and later.round > s.round;
alter table agent.fact_sheets drop constraint fact_sheets_pkey;
alter table agent.fact_sheets drop column round;
alter table agent.fact_sheets add primary key (case_id, fence);
