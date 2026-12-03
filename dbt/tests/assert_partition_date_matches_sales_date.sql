-- A partition may only hold rows for its own day. The loader checks this before
-- inserting; this test catches a file loaded under the wrong partition anyway.
select store_id, sales_date, partition_date
from {{ ref('stg_sales') }}
where sales_date <> partition_date
