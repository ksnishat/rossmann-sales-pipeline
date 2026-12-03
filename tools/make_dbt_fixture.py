#!/usr/bin/env python3
"""Write a small synthetic Rossmann dataset for CI.

The Kaggle data is not redistributable, so CI builds the dbt project against
this fixture instead. It is generated, not sampled, and deliberately covers the
awkward parts of the real files:

* StateHoliday written both as unquoted ``0`` and quoted ``"0"``/``"a"``
* closed days with zero sales, and a public holiday
* a store with no competition data (NULL distance and dates)
* Promo2 stores with a quoted, comma-separated PromoInterval

Run from the repository root:  python tools/make_dbt_fixture.py
"""

import datetime as dt
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "dbt" / "fixtures" / "raw"
START = dt.date(2015, 1, 1)
DAYS = 70

STORES = [
    # store, type, assortment, distance, open_month, open_year, promo2, week, year, interval
    (1, "c", "a", "1270", "9", "2008", "0", "", "", ""),
    (2, "a", "a", "570", "11", "2007", "1", "13", "2010", "Jan,Apr,Jul,Oct"),
    (3, "a", "c", "14130", "12", "2006", "1", "14", "2011", "Jan,Apr,Jul,Oct"),
    (4, "b", "b", "620", "9", "2009", "0", "", "", ""),
    (5, "d", "c", "", "", "", "0", "", "", ""),  # no competitor recorded
    (6, "a", "a", "29910", "4", "2015", "1", "40", "2014", "Feb,May,Aug,Nov"),
]


def write_store(path: Path) -> None:
    header = ["Store", "StoreType", "Assortment", "CompetitionDistance",
              "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear", "Promo2",
              "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]
    with path.open("w", newline="") as fh:
        fh.write(",".join(f'"{h}"' for h in header) + "\n")
        for s in STORES:
            # Kaggle quotes the text columns, including empty PromoInterval.
            fh.write(f'{s[0]},"{s[1]}","{s[2]}",{s[3]},{s[4]},{s[5]},{s[6]},{s[7]},{s[8]},"{s[9]}"\n')


def write_train(path: Path) -> None:
    rng = random.Random(42)
    header = ["Store", "DayOfWeek", "Date", "Sales", "Customers", "Open",
              "Promo", "StateHoliday", "SchoolHoliday"]
    with path.open("w", newline="") as fh:
        fh.write(",".join(f'"{h}"' for h in header) + "\n")
        for offset in range(DAYS):
            day = START + dt.timedelta(days=offset)
            dow = day.isoweekday()
            holiday = "a" if day == dt.date(2015, 1, 1) else "0"
            promo = 1 if (offset // 7) % 2 == 0 and dow <= 5 else 0
            school = 1 if 5 <= offset < 12 else 0
            for store, *_ in STORES:
                is_open = 0 if dow == 7 or holiday != "0" else 1
                customers = rng.randint(300, 900) if is_open else 0
                sales = int(customers * rng.uniform(7.5, 11.0) * (1.15 if promo else 1.0)) if is_open else 0
                # The real file mixes an unquoted 0 with quoted "0"; reproduce both.
                hol = holiday if holiday != "0" else rng.choice(["0", '"0"'])
                hol = f'"{hol}"' if hol == "a" else hol
                fh.write(f'{store},{dow},{day.isoformat()},{sales},{customers},'
                         f'{is_open},{promo},{hol},"{school}"\n')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_store(OUT / "store.csv")
    write_train(OUT / "train.csv")
    print(f"Wrote {OUT / 'store.csv'} and {OUT / 'train.csv'}")


if __name__ == "__main__":
    main()
