-- One row per store, typed and renamed. Integer columns are cast through
-- double precision because the Postgres raw table stores them as floats
-- (pandas writes NaN-able integers that way) while DuckDB reads text.
with source as (
    select * from {{ source('raw', 'store') }}
)

select
    cast(cast("Store" as double precision) as integer)                     as store_id,
    cast("StoreType" as varchar)                                           as store_type,
    cast("Assortment" as varchar)                                          as assortment,
    cast("CompetitionDistance" as double precision)                        as competition_distance_m,
    cast(cast("CompetitionOpenSinceMonth" as double precision) as integer) as competition_open_since_month,
    cast(cast("CompetitionOpenSinceYear" as double precision) as integer)  as competition_open_since_year,
    cast(cast("Promo2" as double precision) as integer) = 1                as has_promo2,
    cast(cast("Promo2SinceWeek" as double precision) as integer)           as promo2_since_week,
    cast(cast("Promo2SinceYear" as double precision) as integer)           as promo2_since_year,
    nullif(trim(cast("PromoInterval" as varchar)), '')                     as promo2_interval
from source
