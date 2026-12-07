-- Forecast storage (Supabase Postgres). Idempotent: the service applies it at startup.
-- RLS is enabled without policies, so the public Data API (anon / publishable key) cannot read or write;
-- the service connects with the database role. Old tables are removed by sql/drop_legacy.sql (run by hand).

create table if not exists public.forecasts (
    id               uuid          primary key,
    created_at       timestamptz   not null default now(),
    model_name       text          not null,
    model_version    text          not null,
    client_reference text,
    input_start      timestamptz   not null,                 -- valid time of the first GFS frame
    input_hours      integer       not null check (input_hours > 0),
    target_times     timestamptz[] not null check (cardinality(target_times) > 0),
    latency_ms       real          not null
);

-- One row per predicted hour: the four 70 x 35 WRF maps, row-major (row 0 = south, column 0 = west).
create table if not exists public.forecast_maps (
    forecast_id uuid        not null references public.forecasts (id) on delete cascade,
    valid_time  timestamptz not null,
    rh          real[]      not null check (cardinality(rh) = 2450),  -- %
    t           real[]      not null check (cardinality(t) = 2450),   -- K
    u           real[]      not null check (cardinality(u) = 2450),   -- m/s
    v           real[]      not null check (cardinality(v) = 2450),   -- m/s
    primary key (forecast_id, valid_time)
);

-- Inference mode of the forecast (added after the first release; rows created before it are full forecasts).
alter table public.forecasts
    add column if not exists mode text not null default 'full' check (mode in ('full', 'fast'));

create index if not exists forecasts_created_at_idx on public.forecasts (created_at desc);

alter table public.forecasts enable row level security;
alter table public.forecast_maps enable row level security;
