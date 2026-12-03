-- train_cleaned must hold exactly the fact rows for open days with sales: the
-- joins to the dimensions must neither drop nor duplicate any.
with expected as (
    select count(*) as n from {{ ref('fact_daily_sales') }} where is_open and sales > 0
),
actual as (
    select count(*) as n from {{ ref('train_cleaned') }}
)
select expected.n as expected_rows, actual.n as actual_rows
from expected cross join actual
where expected.n <> actual.n
