"""The data store: listing-first loads from the archive that equal the judge's panel."""
from datetime import date, timedelta

import pandas as pd
import pytest

from agent import store
from fake_archive import Coin, FakeArchive, install
from judge import data as judge_data

START = date(2025, 6, 1)  # the store's first day (an agent's data_start)
FAR = date(2027, 1, 1)


def market(today: date) -> FakeArchive:
    fa = FakeArchive(today)
    # Trading the whole time, with a row missing inside a monthly zip (forward-filled).
    fa.add(Coin("AAAUSDT", date(2024, 6, 1), FAR, drop=frozenset({date(2025, 8, 14)})))
    # Listed inside the window: its months before September 2025 do not exist.
    fa.add(Coin("BBBUSDT", date(2025, 9, 17), FAR))
    # Delisted inside the window.
    fa.add(Coin("CCCUSDT", date(2024, 3, 1), date(2025, 10, 11)))
    # Delisted before the window: listed, but skipped.
    fa.add(Coin("DDDUSDT", date(2023, 1, 1), date(2024, 2, 10)))
    return fa


def jan10(monkeypatch) -> FakeArchive:
    fa = install(monkeypatch, market(date(2026, 1, 10)))
    fa.publish(monthly_through=date(2025, 12, 1), daily_from=date(2025, 12, 1),
               daily_through=date(2026, 1, 9), funding_through=date(2025, 12, 1))
    return fa


def judge_panel(tmp_path, end: date):
    cache = tmp_path / "judge_cache"
    return judge_data.panel(judge_data.list_symbols("um"), "um", START, end, cache)


def assert_same(store_dir, judge_frames):
    close, qv, funding, meta = store.load(store_dir)
    jc, jq, jf = judge_frames
    for ours, theirs in ((close, jc), (qv, jq), (funding, jf)):
        pd.testing.assert_frame_equal(ours, theirs, check_exact=True)
    assert close.attrs["last_date"] == jc.attrs["last_date"]
    assert close.attrs["skipped"] == jc.attrs["skipped"]
    return meta


def test_build_equals_the_judge_panel_on_monthly_files(monkeypatch, tmp_path):
    fa = jan10(monkeypatch)
    end = date(2025, 12, 28)
    store.build(tmp_path / "s", START, end, workers=4)
    assert fa.fapi == [] and fa.missing == []  # the store, before the judge's loader runs
    meta = assert_same(tmp_path / "s", judge_panel(tmp_path, end))
    assert meta["end"] == end.isoformat()
    assert meta["skipped"] == ["DDDUSDT"]
    assert meta["listed_symbols"] == ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
    assert meta["provisional_funding"] == {}
    close, _, funding, _ = store.load(tmp_path / "s")
    # The gap inside AAA's August zip is forward-filled, as the judge does.
    assert close.loc["2025-08-14", "AAAUSDT"] == close.loc["2025-08-13", "AAAUSDT"]
    assert pd.isna(close.loc["2025-10-12", "CCCUSDT"]) and pd.isna(funding.loc["2025-10-12", "CCCUSDT"])


def test_build_equals_the_judge_panel_with_daily_files(monkeypatch, tmp_path):
    jan10(monkeypatch)
    store.build(tmp_path / "s", START, date(2026, 1, 9), workers=4)
    # The judge asks the live API for January's funding; the fake returns no
    # rows, so its January funding is 0, which is the store's provisional value.
    meta = assert_same(tmp_path / "s", judge_panel(tmp_path, date(2026, 1, 9)))
    assert meta["end"] == "2026-01-09"


def test_build_never_requests_a_file_the_listing_lacks(monkeypatch, tmp_path):
    fa = jan10(monkeypatch)
    store.build(tmp_path / "s", START, date(2026, 1, 9), workers=4)
    assert fa.missing == []  # no 404s: leading months, delisted months, unpublished files
    assert fa.fapi == []  # never the live API
    for url in fa.archive_fetches():
        assert url[len(judge_data.ARCHIVE) + 1:] in fa.objects
    bbb = [u for u in fa.archive_fetches() if "BBBUSDT" in u]
    assert bbb and not any(f"BBBUSDT-1d-2025-0{m}" in u for u in bbb for m in (6, 7, 8))
    assert not any("DDDUSDT" in u for u in fa.archive_fetches())
    # The judge's own loader, for contrast, asks for every month from the start.
    fa.missing.clear()
    judge_panel(tmp_path, date(2026, 1, 9))
    assert any("BBBUSDT-1d-2025-06" in u for u in fa.missing)


def test_update_appends_only_the_new_days(monkeypatch, tmp_path):
    fa = jan10(monkeypatch)
    store.build(tmp_path / "s", START, date(2026, 1, 9), workers=4)
    fa.today = date(2026, 1, 13)
    for sym in fa.coins:
        for d in (date(2026, 1, 10), date(2026, 1, 11), date(2026, 1, 12)):
            fa.publish_daily(sym, d)
    fa.requests.clear()

    assert store.update(tmp_path / "s", date(2026, 1, 13), workers=4) is True

    fetched = sorted(fa.archive_fetches())
    expected = sorted(
        f"{judge_data.ARCHIVE}/data/futures/um/daily/klines/{s}/1d/{s}-1d-2026-01-{d}.zip{x}"
        for s in ("AAAUSDT", "BBBUSDT") for d in (10, 11, 12) for x in ("", ".CHECKSUM")
    )
    assert fetched == expected
    assert fa.missing == [] and fa.fapi == []
    meta = assert_same(tmp_path / "s", judge_panel(tmp_path, date(2026, 1, 12)))
    assert meta["end"] == "2026-01-12"
    assert meta["last_date"]["AAAUSDT"] == "2026-01-12"


def test_update_with_nothing_new_changes_nothing(monkeypatch, tmp_path):
    fa = jan10(monkeypatch)
    store.build(tmp_path / "s", START, date(2026, 1, 9), workers=4)
    before = {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()}
    fa.requests.clear()
    assert store.update(tmp_path / "s", date(2026, 1, 10), workers=4) is False
    assert fa.archive_fetches() == []
    assert {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()} == before


def test_unpublished_funding_is_provisional_until_its_zip_lands(monkeypatch, tmp_path):
    fa = jan10(monkeypatch)
    store.build(tmp_path / "s", START, date(2026, 1, 9), workers=4)
    _, _, funding, meta = store.load(tmp_path / "s")
    assert meta["provisional_funding"] == {"2026-01": ["AAAUSDT", "BBBUSDT"]}
    assert (funding.loc["2026-01-01":"2026-01-09", ["AAAUSDT", "BBBUSDT"]] == 0.0).all().all()

    # February 2nd: January's funding zip is out; January's monthly kline zip
    # is not yet, so January's last days come from daily zips. (From the 3rd
    # on, the judge's own loader stops falling back to daily zips and raises;
    # the store keeps reading them. The judge is compared on the 2nd.)
    fa.today = date(2026, 2, 2)
    d = date(2026, 1, 10)
    while d <= date(2026, 2, 1):
        for sym in fa.coins:
            fa.publish_daily(sym, d)
        d += timedelta(days=1)
    for sym in fa.coins:
        fa.publish_funding(sym, date(2026, 1, 1))
    fa.requests.clear()

    assert store.update(tmp_path / "s", date(2026, 2, 2), workers=4) is True
    assert fa.missing == [] and fa.fapi == []
    meta = assert_same(tmp_path / "s", judge_panel(tmp_path, date(2026, 2, 1)))
    assert meta["provisional_funding"] == {"2026-02": ["AAAUSDT", "BBBUSDT"]}
    _, _, funding, _ = store.load(tmp_path / "s")
    coin = fa.coins["AAAUSDT"]
    for day in (date(2026, 1, 1), date(2026, 1, 9), date(2026, 1, 31)):
        assert funding.loc[pd.Timestamp(day), "AAAUSDT"] == pytest.approx(coin.daily_funding_sum(day), abs=1e-15)
    assert (funding.loc["2026-02-01", ["AAAUSDT", "BBBUSDT"]] == 0.0).all()


def test_provisional_days(monkeypatch, tmp_path):
    jan10(monkeypatch)
    store.build(tmp_path / "s", START, date(2026, 1, 9), workers=4)
    _, _, _, meta = store.load(tmp_path / "s")
    assert store.provisional_days(meta, date(2025, 12, 30), date(2026, 1, 9)) == (
        [date(2026, 1, 1) + timedelta(days=i) for i in range(9)]
    )
    assert store.provisional_days(meta, date(2025, 12, 1), date(2025, 12, 31)) == []
