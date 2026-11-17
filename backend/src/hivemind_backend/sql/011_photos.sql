-- photos a customer sends with a claim (blueprint c13). the business keeps them: cleaned of everything but their
-- pixels (a jpeg made again), with a fingerprint (dhash) that finds the same picture sent with another claim. a photo
-- belongs to its customer, and to one case once the case takes it.
create table support.attachments (
  attachment_id text primary key check (attachment_id ~ '^ATT-[0-9A-F]{12}$'),
  customer_id text not null,
  case_id text references support.cases,
  content_type text not null check (content_type = 'image/jpeg'),
  data bytea not null,
  sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
  dhash text check (dhash ~ '^[0-9a-f]{64}$'),  -- none: too plain (dark, blurred) to tell apart
  width int not null check (width > 0),
  height int not null check (height > 0),
  uploaded_at timestamptz not null
);
create index on support.attachments (customer_id, uploaded_at);
create index on support.attachments (case_id);

grant select, insert, update, delete on support.attachments to hm_backend;
grant select on support.attachments to hm_eval;
