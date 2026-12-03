-- The model's training table, built from the marts. It reproduces what
-- src/scripts/build_feature_store.py wrote, column for column, so
-- train_model.py reads it unchanged:
--   * only open days with positive sales (closed days have nothing to predict)
--   * Kaggle's original column names
--   * flags as 0/1 integers
--   * CompetitionDistance NULL ("no competitor in range") filled with twice the
--     largest observed distance. A 0 fill would claim a competitor next door.
with sales as (
    select
        f.store_id,
        d.iso_day_of_week,  -- equals Kaggle DayOfWeek; see tests/assert_day_of_week_is_iso.sql
        f.sales_date,
        f.sales,
        f.customers,
        f.is_open,
        f.is_promo,
        f.state_holiday_code,
        f.is_school_holiday,
        st.store_type,
        st.assortment,
        st.competition_distance_m,
        st.has_promo2
    from {{ ref('fact_daily_sales') }} as f
    join {{ ref('dim_store') }} as st on st.store_id = f.store_id
    join {{ ref('dim_date') }}  as d  on d.date_day = f.sales_date
    where f.is_open and f.sales > 0
),

sentinel as (
    select max(competition_distance_m) * 2 as no_competitor_distance
    from sales
)

select
    sales.store_id                                         as "Store",
    sales.iso_day_of_week                                  as "DayOfWeek",
    sales.sales_date                                       as "Date",
    sales.sales                                            as "Sales",
    sales.customers                                        as "Customers",
    case when sales.is_open then 1 else 0 end              as "Open",
    case when sales.is_promo then 1 else 0 end             as "Promo",
    sales.state_holiday_code                               as "StateHoliday",
    case when sales.is_school_holiday then 1 else 0 end    as "SchoolHoliday",
    sales.store_type                                       as "StoreType",
    sales.assortment                                       as "Assortment",
    coalesce(sales.competition_distance_m, sentinel.no_competitor_distance) as "CompetitionDistance",
    case when sales.has_promo2 then 1 else 0 end           as "Promo2"
from sales
cross join sentinel
