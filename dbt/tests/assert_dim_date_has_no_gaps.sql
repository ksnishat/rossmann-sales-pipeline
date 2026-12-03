-- The calendar must contain every day between its first and last date.
-- dim_date is built from the dates present in the sales data, so a day missing
-- from the source would otherwise silently vanish from the dimension.
select min(date_day) as first_day, max(date_day) as last_day, count(*) as n_days
from {{ ref('dim_date') }}
having count(*) <> (max(date_day) - min(date_day)) + 1
