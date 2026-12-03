-- One row per store per day, typed and renamed. No filtering: closed days stay
-- in, so downstream models decide what "a sale" means. Reads the incrementally
-- loaded landing table; see src/scripts/incremental.py.
with source as (
    select * from {{ source('landing', 'daily_sales') }}
)

select
    cast(cast("Store" as double precision) as integer)         as store_id,
    cast("Date" as date)                                       as sales_date,
    cast(cast("DayOfWeek" as double precision) as integer)     as day_of_week,
    cast(cast("Sales" as double precision) as integer)         as sales,
    cast(cast("Customers" as double precision) as integer)     as customers,
    cast(cast("Open" as double precision) as integer) = 1      as is_open,
    cast(cast("Promo" as double precision) as integer) = 1     as is_promo,
    -- Raw values are 0 (sometimes unquoted), a, b, c.
    cast("StateHoliday" as varchar)                            as state_holiday_code,
    cast(cast("SchoolHoliday" as double precision) as integer) = 1 as is_school_holiday,
    _partition_date                                            as partition_date,
    _loaded_at                                                 as loaded_at
from source
