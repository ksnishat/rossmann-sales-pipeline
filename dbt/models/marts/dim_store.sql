-- Store dimension. Missing competition data is kept as NULL here, with an
-- explicit flag; the sentinel fill the model needs lives in the ML layer, so
-- analysts are not misled by a fake distance.
select
    store_id,
    store_type,
    assortment,
    competition_distance_m,
    competition_distance_m is not null                       as has_nearby_competitor,
    case
        when competition_open_since_year is not null
         and competition_open_since_month is not null
        then make_date(competition_open_since_year, competition_open_since_month, 1)
    end                                                      as competition_open_since,
    has_promo2,
    promo2_since_week,
    promo2_since_year,
    promo2_interval
from {{ ref('stg_stores') }}
