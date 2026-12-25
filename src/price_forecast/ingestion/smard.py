"""Day-ahead prices for DE-LU from SMARD.de (Bundesnetzagentur), the backup for Energy-Charts.

`energy_charts.ingest_month` calls this when Energy-Charts is unavailable. SMARD is where
Energy-Charts takes the DE-LU prices from, so the values are the same. No API key is needed.

SMARD serves one JSON file per local week (Monday 00:00 Europe/Berlin):

    {SMARD_URL}/{filter}/{region}/index_{resolution}.json          {"timestamps": [ms, ...]}
    {SMARD_URL}/{filter}/{region}/{filter}_{region}_{resolution}_{ms}.json
                                                                   {"series": [[ms, price], ...]}

Hours without a published price are null. The quarter-hourly series also covers the time before
15-minute products existed, with each hourly price repeated four times, so hourly prices are read
from the hourly series up to `QUARTER_HOURLY_FROM`. The hourly series after it holds averages.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx

from price_forecast import config
from price_forecast.ingestion.energy_charts import get_json

SOURCE = "smard"

# Market code -> (SMARD filter id of its day-ahead price, region).
SERIES: dict[str, tuple[int, str]] = {"de_lu": (4169, "DE-LU")}

# Start of delivery day 2025-10-01 (Europe/Berlin) in UTC: the first 15-minute products.
QUARTER_HOURLY_FROM = datetime(2025, 9, 30, 22)


def _ms(ts: datetime) -> int:
    return int(ts.replace(tzinfo=UTC).timestamp() * 1000)


def _get(client: httpx.Client, url: str) -> dict[str, Any]:
    response = get_json(client, url, {})
    response.raise_for_status()
    return response.json()


def _fetch_series(
    client: httpx.Client, market: str, resolution: str, start: datetime, end: datetime
) -> list[tuple[int, float | None]]:
    """(unix seconds, price) for [start, end) UTC, from every weekly file that overlaps it."""
    if start >= end:
        return []
    filter_id, region = SERIES[market]
    base = f"{config.SMARD_URL}/{filter_id}/{region}"
    first, last = _ms(start), _ms(end)
    weeks = sorted(_get(client, f"{base}/index_{resolution}.json")["timestamps"])
    rows: list[tuple[int, float | None]] = []
    for week, next_week in zip(weeks, [*weeks[1:], None], strict=True):
        if week >= last or (next_week is not None and next_week <= first):
            continue
        url = f"{base}/{filter_id}_{region}_{resolution}_{week}.json"
        rows += [
            (ms // 1000, price) for ms, price in _get(client, url)["series"] if first <= ms < last
        ]
    return rows


def fetch_prices(
    client: httpx.Client, market: str, start: datetime, end: datetime
) -> dict[str, Any]:
    """Prices for [start, end) UTC in the shape of an Energy-Charts response."""
    rows = _fetch_series(client, market, "hour", start, min(end, QUARTER_HOURLY_FROM))
    rows += _fetch_series(client, market, "quarterhour", max(start, QUARTER_HOURLY_FROM), end)
    return {"unix_seconds": [t for t, _ in rows], "price": [p for _, p in rows]}
