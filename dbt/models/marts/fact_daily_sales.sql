-- Grain: one row per store per calendar day, closed days included. Keys join
-- to dim_store.store_id and dim_date.date_day.
--
-- Incremental, with partition-overwrite semantics: every run deletes the dates
-- it processes and inserts them again, so rerunning a day, or reloading a
-- corrected partition, replaces it instead of duplicating rows. unique_key is
-- the date, not (store, date), so a store that disappears from a corrected
-- partition disappears from the fact too.
--
-- Which dates a run processes:
--   --vars '{start_date: ..., end_date: ...}'  exactly that range (Airflow
--                                              passes the run's logical date)
--   no vars, table exists                      the last `lookback_days` days
--                                              again plus anything newer,
--                                              to pick up late corrections
--   --full-refresh / first run                 everything
{{
    config(
        materialized='incremental',
        unique_key='sales_date',
        incremental_strategy='delete+insert',
        on_schema_change='fail',
    )
}}

{%- set start_date = var('start_date', none) -%}
{%- set end_date = var('end_date', none) -%}

select
    s.store_id,
    s.sales_date,
    s.sales,
    s.customers,
    case when s.customers > 0 then s.sales * 1.0 / s.customers end as sales_per_customer,
    s.is_open,
    s.is_promo,
    s.state_holiday_code,
    s.state_holiday_code <> '0'                                    as is_state_holiday,
    s.is_school_holiday,
    s.loaded_at
from {{ ref('stg_sales') }} as s
{% if start_date is not none and end_date is not none %}
where s.sales_date between cast('{{ start_date }}' as date) and cast('{{ end_date }}' as date)
{% elif is_incremental() %}
where s.sales_date >= (
    select cast(max(sales_date) - interval '{{ var("lookback_days", 3) }} days' as date)
    from {{ this }}
)
{% endif %}
