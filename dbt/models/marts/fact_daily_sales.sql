-- Grain: one row per store per calendar day, closed days included. Keys join
-- to dim_store.store_id and dim_date.date_day.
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
    s.is_school_holiday
from {{ ref('stg_sales') }} as s
