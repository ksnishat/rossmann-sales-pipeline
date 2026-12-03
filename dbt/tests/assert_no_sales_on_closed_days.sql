-- A closed store cannot sell. Rows that say otherwise are corrupt input.
select store_id, sales_date, sales
from {{ ref('fact_daily_sales') }}
where not is_open and sales > 0
