-- hivemind's side: an action the business did not confirm (no answer after its tries), kept when its case moves to
-- PENDING_SYSTEM, so the sweep can send it again under the same key and tell the customer what was done.
-- `fence`: the lease of the last run that held the case for it; a run of the case since takes it over.
-- `message_seq`: the customer's message that run answered; a refused try works the case again for it.

create table agent.unconfirmed_actions (
  case_id text primary key,
  conversation_id text not null references agent.conversations,
  message_seq int,
  operation text not null check (operation in ('refund', 'wallet_credit', 'cancel')),
  key text not null,
  body jsonb not null,
  parts jsonb not null default '[]',
  fence bigint not null,
  created_at timestamptz not null,
  tries int not null default 0,
  tried_at timestamptz,
  made jsonb,
  finished_at timestamptz,
  outcome text check (outcome in ('told', 'refused', 'taken_over'))
);
create index on agent.unconfirmed_actions (created_at) where finished_at is null;

grant select, insert, update, delete on agent.unconfirmed_actions to hm_agent;
grant select on agent.unconfirmed_actions to hm_eval;
