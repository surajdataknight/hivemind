-- phase 5: tickets for the customer care executive, the executive's approvals, and the order of the outbox, which
-- hivemind reads to learn that an executive decided or a refund settled.

-- one ticket per case (001 made the table): why it was opened, the case file as hivemind handed it over, and the
-- executive's decision
alter table support.tickets add column reason text not null default '';
alter table support.tickets add column handoff jsonb not null default '{}';
alter table support.tickets add column risk_explanation text;
alter table support.tickets add column decision jsonb;
alter table support.tickets add column decided_by text;

-- the ticket's history in the order it happened (the business's clock can stand still)
alter table support.ticket_events add column seq bigint generated always as identity;
alter table support.ticket_events add column by_whom text not null default 'hivemind';
create index on support.ticket_events (ticket_id, seq);

-- an executive's approval: what support may then do on the case, once, before it expires
alter table actions.approvals add column ticket_id text;
alter table actions.approvals add column parts jsonb not null default '[]';
alter table actions.approvals add column used_at timestamptz;
create index on actions.approvals (case_id);

-- a refund an executive approved has its own basis
alter table refunds_wallet.refund_parts drop constraint refund_parts_basis_check;
alter table refunds_wallet.refund_parts add constraint refund_parts_basis_check
  check (basis in ('proven', 'benefit_of_doubt', 'payment_error', 'order_cancelled', 'approved_by_person'));

-- events are read in the order they were written
alter table notifications.notifications_outbox add column seq bigint generated always as identity;
create unique index outbox_seq on notifications.notifications_outbox (seq);

-- hivemind's side: which chat a case was raised in (a reply written later goes there), and how far its relay has
-- read the business's events
create table agent.case_chats (
  case_id text primary key,
  conversation_id text not null references agent.conversations,
  created_at timestamptz not null
);

create table agent.relay (
  only_row boolean primary key default true check (only_row),
  after_seq bigint not null
);

grant select, insert, update, delete on agent.case_chats, agent.relay to hm_agent;
grant select on agent.case_chats, agent.relay to hm_eval;
