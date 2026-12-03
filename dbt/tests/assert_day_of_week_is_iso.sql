-- Kaggle's DayOfWeek must be the ISO weekday (1 = Monday ... 7 = Sunday).
-- train_cleaned takes DayOfWeek from dim_date, so a mismatch here would
-- silently change a model feature.
select store_id, sales_date, day_of_week
from {{ ref('stg_sales') }}
where day_of_week <> cast(extract(isodow from sales_date) as integer)
