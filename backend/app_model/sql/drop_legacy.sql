-- Removes what the previous versions of the API left in the database. Not run by the service:
-- apply it by hand once the new tables are in use, e.g.  psql "$DATABASE_URL" -f sql/drop_legacy.sql
drop table if exists public.predictions;              -- old API: one row per cell
drop table if exists public.prediction_requests;      -- old API: one row per request
drop index if exists public.forecast_maps_valid_time_idx;  -- unused: maps are read by forecast_id (primary key)
