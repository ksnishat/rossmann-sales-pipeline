-- Calendar dimension covering every day in the sales history. Built from the
-- dates present in the data, which the Kaggle export records for every store
-- on every day; tests/assert_dim_date_has_no_gaps.sql fails the build if a day
-- is ever missing.
with days as (
    select distinct sales_date as date_day
    from {{ ref('stg_sales') }}
)

select
    date_day,
    cast(extract(year from date_day) as integer)    as year,
    cast(extract(quarter from date_day) as integer) as quarter,
    cast(extract(month from date_day) as integer)   as month,
    cast(extract(week from date_day) as integer)    as iso_week,
    cast(extract(day from date_day) as integer)     as day_of_month,
    cast(extract(isodow from date_day) as integer)  as iso_day_of_week,
    extract(isodow from date_day) in (6, 7)         as is_weekend
from days
