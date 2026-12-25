from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd
import pytest
import respx

from price_forecast import config
from price_forecast.ingestion import energy_charts

BASE = f"{config.SMARD_URL}/4169/DE-LU"
# Local Mondays 00:00 Europe/Berlin around the switch to 15-minute products, in UTC.
WEEKS = [datetime(2025, 9, 21, 22), datetime(2025, 9, 28, 22), datetime(2025, 10, 5, 22)]
STEP = {"hour": timedelta(hours=1), "quarterhour": timedelta(minutes=15)}


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PRICES_RAW_DIR", tmp_path / "prices")
    monkeypatch.setattr(energy_charts, "_sleep", lambda seconds: None)


def ms(ts: datetime) -> int:
    return int(ts.replace(tzinfo=UTC).timestamp() * 1000)


def mock_smard(published_until: datetime = datetime(2025, 10, 12, 22)) -> dict[str, respx.Route]:
    """Weekly files whose price is the UTC day of month; null from `published_until` on."""
    routes = {}
    for resolution, step in STEP.items():
        respx.get(f"{BASE}/index_{resolution}.json").respond(
            json={"timestamps": [ms(w) for w in WEEKS]}
        )
        for week in WEEKS:
            times = [week + i * step for i in range(int(timedelta(days=7) / step))]
            series = [[ms(t), float(t.day) if t < published_until else None] for t in times]
            routes[f"{resolution} {week:%m-%d}"] = respx.get(
                f"{BASE}/4169_DE-LU_{resolution}_{ms(week)}.json"
            ).respond(json={"meta_data": {}, "series": series})
    return routes


@respx.mock
def test_smard_replaces_an_unavailable_energy_charts():
    primary = respx.get(config.ENERGY_CHARTS_URL).respond(503)
    mock_smard(published_until=datetime(2025, 10, 9, 22))

    df = pd.read_parquet(energy_charts.ingest_month("2025-10"))

    assert primary.call_count == energy_charts.MAX_ATTEMPTS
    assert set(df["source"]) == {"smard"}
    assert (df["resolution_minutes"] == 15).all()
    assert df["delivery_start"].min() == pd.Timestamp("2025-10-01 00:00")
    # Unpublished (null) prices are left out.
    assert df["delivery_start"].max() == pd.Timestamp("2025-10-09 21:45")
    assert df["delivery_start"].diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    assert (df["price"] == df["delivery_start"].dt.day).all()
    assert (df["price"] == df["price_eur"]).all()


@respx.mock
def test_switchover_month_reads_hourly_prices_from_the_hourly_series():
    respx.get(config.ENERGY_CHARTS_URL).mock(side_effect=httpx.ConnectTimeout("timed out"))
    routes = mock_smard()

    df = pd.read_parquet(energy_charts.ingest_month("2025-09"))

    quarter = df[df["resolution_minutes"] == 15]
    assert quarter["delivery_start"].min() == pd.Timestamp("2025-09-30 22:00")
    assert len(quarter) == 8
    assert df["delivery_start"].is_unique
    # Only the weekly files that overlap the wanted range are downloaded.
    assert {name for name, route in routes.items() if route.called} == {
        "hour 09-21",
        "hour 09-28",
        "quarterhour 09-28",
    }


@respx.mock
def test_smard_is_not_used_when_energy_charts_answers():
    respx.get(config.ENERGY_CHARTS_URL).respond(404, json={"detail": "No data"})

    # Any SMARD request would fail the test: respx has no route for it.
    assert energy_charts.ingest_month("2025-10") is None
