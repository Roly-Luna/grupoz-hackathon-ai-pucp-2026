-- Prediction storage (Supabase Postgres). Idempotent: applied by the service at startup.
-- RLS is enabled without policies, so the public Data API (anon / publishable key) cannot read or write;
-- the service connects with the database role.

create table if not exists public.prediction_requests (
    id            uuid primary key,
    created_at    timestamptz not null default now(),
    model_name    text        not null,
    model_version text        not null,
    valid_times   timestamptz[] not null,
    cell_count    integer     not null check (cell_count > 0),
    latency_ms    real        not null
);

create table if not exists public.predictions (
    request_id uuid        not null references public.prediction_requests (id) on delete cascade,
    id         text        not null,  -- submission id 'YYYYMMDDHH_row_col'
    valid_time timestamptz not null,
    grid_row   smallint    not null,
    grid_col   smallint    not null,
    rh         double precision not null,
    t          double precision not null,
    u          double precision not null,
    v          double precision not null,
    primary key (request_id, id)
);

create index if not exists predictions_valid_time_idx on public.predictions (valid_time);

alter table public.prediction_requests enable row level security;
alter table public.predictions enable row level security;
