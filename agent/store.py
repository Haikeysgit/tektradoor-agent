"""The data store: the judge's daily panel, kept on disk and extended each day.

``data_store/`` (gitignored) holds

* ``close.csv.gz``, ``quote_volume.csv.gz``, ``funding.csv.gz``: dates x
  symbols, the frames ``judge.judge._load_data`` returns for the same window
  (``judge.data.panel`` over every listed symbol);
* ``meta.json``: the window, the listed symbols, each kept symbol's first and
  last date, the skipped symbols, the months whose funding is provisional and
  the last update time.

Data comes from Binance's public archive (data.binance.vision) only, never the
trading API (fapi), which refuses US addresses:

* **Listing first.** Before loading a symbol the store lists which of its
  archive files exist (one S3 listing per prefix, the listing
  ``judge.data.list_symbols`` uses), then asks the judge's loaders only for
  months and days that exist. A file the listing lacks is never requested.
* **The judge's loaders.** Klines come from ``judge.data.daily_klines`` over
  runs of months it will load from existing files (monthly zips, and daily
  zips for the current month), with the start clipped to the symbol's first
  file; the judge skips leading missing files anyway, so the output is the
  same. A just-ended month whose monthly zip is not out yet is read from its
  daily zips with the judge's ``fetch_file`` and ``_parse_kline_zip``.
  Funding comes from ``judge.data.daily_funding`` one month at a time, for
  months whose zip exists. Pieces join with the judge's rules: a missing file
  between existing ones is an error, a gap inside files is forward-filled
  (volume 0).
* **Provisional funding.** The archive publishes funding once a month, after
  the month ends; the judge would ask fapi for a month without a zip. Here
  such a month counts as 0 and is recorded as provisional (for months from
  the symbol's first data on). Each update re-reads provisional months whose
  zip has since appeared, which makes those days exact.
* **Updates are incremental.** ``update`` reads only days after each symbol's
  last date and monthly zips it has not read, plus the provisional months
  that landed. Downloads go to a temporary directory; only the parsed panel
  is kept.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from judge import data as judge_data

log = logging.getLogger(__name__)

MARKET = "um"
WORKERS = 32
META_VERSION = 1
FRAMES = ("close", "quote_volume", "funding")
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data_store"

KLINES_MONTHLY = "data/futures/um/monthly/klines/{sym}/1d/"
KLINES_DAILY = "data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{ym}-"
FUNDING_MONTHLY = "data/futures/um/monthly/fundingRate/{sym}/"


class StoreError(Exception):
    """The store cannot be built or updated from the archive."""


# ---------------------------------------------------------------- dates

def _month(d: date) -> date:
    return date(d.year, d.month, 1)


def _next_month(m: date) -> date:
    return date(m.year + (m.month == 12), m.month % 12 + 1, 1)


def _month_end(m: date) -> date:
    return _next_month(m) - timedelta(days=1)


def _months(lo: date, hi: date) -> list[date]:
    out, m = [], _month(lo)
    while m <= hi:
        out.append(m)
        m = _next_month(m)
    return out


def _index(lo: date, hi: date) -> pd.DatetimeIndex:
    """Daily index lo..hi, built as the judge's panel builds it (same dtype)."""
    return pd.date_range(pd.Timestamp(lo), pd.Timestamp(hi), freq="D", name="date")


def _ym(m: date) -> str:
    return f"{m.year:04d}-{m.month:02d}"


def _days(lo: date, hi: date) -> list[date]:
    return [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]


# ---------------------------------------------------------------- listing

def list_keys(prefix: str) -> list[str]:
    """Every archive object key under ``prefix`` (the S3 listing judge.data.list_symbols uses)."""
    base = f"{judge_data.S3_LIST}?prefix={prefix}&delimiter=/"
    keys: list[str] = []
    marker = ""
    while True:
        url = base + (f"&marker={marker}" if marker else "")
        tree = ET.fromstring(judge_data._http_get(url).content)
        ns = tree.tag.split("}")[0] + "}" if tree.tag.startswith("{") else ""
        last = ""
        for c in tree.findall(f"{ns}Contents"):
            last = c.find(f"{ns}Key").text
            keys.append(last)
        for cp in tree.findall(f"{ns}CommonPrefixes"):
            last = max(last, cp.find(f"{ns}Prefix").text)
        trunc = tree.find(f"{ns}IsTruncated")
        if trunc is None or trunc.text.strip().lower() != "true":
            break
        nxt = tree.find(f"{ns}NextMarker")
        marker = nxt.text if nxt is not None and nxt.text else last
        if not marker:
            raise StoreError(f"truncated listing without a marker: {url}")
    return keys


def _published(keys: list[str]) -> list[str]:
    """Zip names (no directory) whose .CHECKSUM is listed too (fetch_file needs both)."""
    have = set(keys)
    return [k.rsplit("/", 1)[-1] for k in keys if k.endswith(".zip") and k + ".CHECKSUM" in have]


def _monthly_kline_months(sym: str) -> set[date]:
    out = set()
    for name in _published(list_keys(KLINES_MONTHLY.format(sym=sym))):
        stamp = name[len(f"{sym}-1d-"):-len(".zip")]
        out.add(date.fromisoformat(stamp + "-01"))
    return out


def _daily_kline_days(sym: str, m: date) -> set[date]:
    out = set()
    for name in _published(list_keys(KLINES_DAILY.format(sym=sym, ym=_ym(m)))):
        out.add(date.fromisoformat(name[len(f"{sym}-1d-"):-len(".zip")]))
    return out


def _funding_months(sym: str) -> set[date]:
    out = set()
    for name in _published(list_keys(FUNDING_MONTHLY.format(sym=sym))):
        stamp = name[len(f"{sym}-fundingRate-"):-len(".zip")]
        out.add(date.fromisoformat(stamp + "-01"))
    return out


# ---------------------------------------------------------------- per symbol

@dataclass
class _Plan:
    """What the listing says about one symbol for the days a..cap."""

    sym: str
    a: date
    state: dict | None  # the symbol's meta entry (first, last, monthly_through), None if new
    monthly: set[date] = field(default_factory=set)
    daily: dict[date, set[date]] = field(default_factory=dict)  # month -> listed days
    available: date | None = None  # the latest day the listing shows data for


@dataclass
class _Loaded:
    sym: str
    obs: pd.DataFrame | None  # close, quote_volume for new days (None: nothing new)
    monthly_through: date | None
    funding: dict[date, tuple[pd.Series, bool]]  # month -> (daily sums for its segment, provisional)


def _state_date(state: dict | None, key: str) -> date | None:
    v = (state or {}).get(key)
    return date.fromisoformat(v) if v else None


def _monthly_through(state: dict | None) -> date | None:
    v = (state or {}).get("monthly_through")
    return date.fromisoformat(v + "-01") if v else None


def _plan(sym: str, a: date, cap: date, state: dict | None, current: date) -> _Plan:
    """List the symbol's kline files for a..cap (listing calls only)."""
    plan = _Plan(sym, a, state)
    last = _state_date(state, "last")
    plan.available = last
    if a > cap:
        return plan
    months = _months(a, cap)
    read = _monthly_through(state)
    if any(m != current and (read is None or m > read) for m in months):
        plan.monthly = {m for m in _monthly_kline_months(sym) if a <= _month_end(m) and m <= cap}
    prev = _month(current - timedelta(days=1))  # the month that just ended
    for m in months:
        if m == current or (m == prev and m not in plan.monthly):
            days = {d for d in _daily_kline_days(sym, m) if a <= d <= cap}
            if days:
                plan.daily[m] = days
    candidates = [min(_month_end(m), cap) for m in plan.monthly]
    candidates += [max(ds) for ds in plan.daily.values()]
    if last is not None:
        candidates.append(last)
    plan.available = max(candidates) if candidates else None
    return plan


def _units(plan: _Plan, end: date, current: date):
    """The archive files covering plan.a..end, in order: (kind, month or day, exists)."""
    read = _monthly_through(plan.state)
    units = []
    for m in _months(plan.a, end):
        lo, hi = max(plan.a, m), min(end, _month_end(m))
        if read is not None and m <= read:
            continue  # this monthly zip was read in full already
        if m != current and m in plan.monthly:
            units.append(("monthly", m, True))
        elif m == current or m in plan.daily:
            listed = plan.daily.get(m, set())
            kind = "current" if m == current else "daily"
            units += [(kind, d, d in listed) for d in _days(lo, hi)]
        else:
            units.append(("monthly", m, False))
    return units


def _load_klines(plan: _Plan, end: date, current: date, raw: Path) -> tuple[pd.DataFrame | None, date | None]:
    """New kline rows for plan.a..end (the judge's loaders, existing files only)."""
    sym = plan.sym
    units = _units(plan, end, current)
    have = [i for i, u in enumerate(units) if u[2]]
    if not have:
        return None, None
    first = 0 if plan.state is not None else have[0]  # a known symbol has data before plan.a
    for kind, when, exists in units[first:have[-1] + 1]:
        if not exists:
            raise judge_data.MissingArchiveFile(
                f"{sym}: missing archive file between existing files: {kind} {when.isoformat()}"
            )
    units = units[have[0]:have[-1] + 1]
    pieces: list[pd.DataFrame] = []
    monthly_read = None
    i = 0
    while i < len(units):
        kind = units[i][0]
        j = i
        if kind == "daily":
            while j + 1 < len(units) and units[j + 1][0] == "daily":
                j += 1
            frames = []
            for _, day, _ in units[i:j + 1]:
                url = judge_data._kline_url(MARKET, sym, "daily", day.isoformat())
                frames.append(judge_data._parse_kline_zip(judge_data.fetch_file(url, raw)))
            pieces.append(pd.concat(frames))
        else:
            while j + 1 < len(units) and units[j + 1][0] != "daily":
                j += 1
            lo = max(plan.a, units[i][1])
            hi = units[j][1] if units[j][0] == "current" else min(end, _month_end(units[j][1]))
            try:
                pieces.append(judge_data.daily_klines(sym, MARKET, lo, hi, raw))
            except judge_data.NoDataInWindow:
                pass
            for k, m, _ in units[i:j + 1]:
                if k == "monthly":
                    monthly_read = m if monthly_read is None else max(monthly_read, m)
        i = j + 1
    if not pieces:
        return None, monthly_read
    obs = pd.concat(pieces)[["close", "quote_volume"]]
    if obs.index.has_duplicates:
        dups = sorted({d.date().isoformat() for d in obs.index[obs.index.duplicated()]})
        raise judge_data.DataIntegrityError(f"{sym}: duplicate dates across files {dups}")
    obs = obs.sort_index().loc[pd.Timestamp(plan.a):pd.Timestamp(end)]
    return (obs if len(obs) else None), monthly_read


def _load_funding(sym: str, months: list[date], start: date, last: date, first: date,
                  current: date, raw: Path) -> dict[date, tuple[pd.Series, bool]]:
    """Daily funding for each month's days in start..last: the judge's daily_funding
    for months whose zip exists, else 0 (provisional from the symbol's first month)."""
    out: dict[date, tuple[pd.Series, bool]] = {}
    listed: set[date] | None = None
    for m in months:
        lo, hi = max(start, m), min(last, _month_end(m))
        if lo > hi:
            continue
        if listed is None and m != current:
            listed = _funding_months(sym)  # the current month's zip cannot exist yet
        if listed and m in listed:
            out[m] = (judge_data.daily_funding(sym, lo, hi, raw), False)
        else:
            days = pd.date_range(pd.Timestamp(lo), pd.Timestamp(hi), freq="D", name="date")
            out[m] = (pd.Series(0.0, index=days, name=sym), m >= _month(first))
    return out


def _load_symbol(plan: _Plan, end: date, start: date, provisional: list[date], current: date,
                 raw: Path) -> _Loaded:
    obs, monthly_read = _load_klines(plan, end, current, raw)
    prev_last = _state_date(plan.state, "last")
    first = _state_date(plan.state, "first")
    last = prev_last
    if obs is not None:
        first = first or obs.index[0].date()
        last = max(last or obs.index[-1].date(), obs.index[-1].date())
    funding: dict[date, tuple[pd.Series, bool]] = {}
    if last is not None:
        months = set(provisional)
        if obs is not None:
            months |= set(_months(plan.a if plan.state is not None else start, last))
        funding = _load_funding(plan.sym, sorted(months), start, last, first, current, raw)
    return _Loaded(plan.sym, obs, monthly_read, funding)


# ---------------------------------------------------------------- disk

def _paths(store_dir: Path) -> dict[str, Path]:
    d = Path(store_dir)
    return {**{n: d / f"{n}.csv.gz" for n in FRAMES}, "meta": d / "meta.json"}


def exists(store_dir: Path) -> bool:
    return _paths(store_dir)["meta"].exists()


def _read_frame(path: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=[0], float_precision="round_trip")
    df = df.astype("float64")
    if not df.index.equals(days):
        raise StoreError(f"{path}: dates do not match the store window")
    df.index = days
    df.columns = pd.Index([str(c) for c in df.columns])  # the dtype pandas infers for the panel's list of names
    return df


def read_meta(store_dir: Path) -> dict:
    meta = json.loads(_paths(store_dir)["meta"].read_text(encoding="utf-8"))
    if meta.get("version") != META_VERSION:
        raise StoreError(f"unsupported store version {meta.get('version')!r}")
    return meta


def load(store_dir: Path = DEFAULT_DIR):
    """(close, quote_volume, funding, meta), with the judge panel's attrs on close."""
    p = _paths(store_dir)
    meta = read_meta(store_dir)
    days = _index(date.fromisoformat(meta["start"]), date.fromisoformat(meta["end"]))
    close, qv, funding = (_read_frame(p[n], days) for n in FRAMES)
    close.attrs["last_date"] = {s: pd.Timestamp(date.fromisoformat(v)) for s, v in meta["last_date"].items()}
    close.attrs["skipped"] = list(meta["skipped"])
    close.attrs["listed_symbols"] = list(meta["listed_symbols"])
    return close, qv, funding, meta


def _save(store_dir: Path, frames: dict[str, pd.DataFrame], meta: dict) -> None:
    p = _paths(store_dir)
    Path(store_dir).mkdir(parents=True, exist_ok=True)
    for n in FRAMES:
        tmp = p[n].with_name(p[n].name + ".part")
        frames[n].to_csv(tmp, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        os.replace(tmp, p[n])
    tmp = p["meta"].with_name("meta.json.part")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, p["meta"])


# ---------------------------------------------------------------- build / update

def _empty_meta(start: date) -> dict:
    return {"version": META_VERSION, "start": start.isoformat(), "end": None, "listed_symbols": [],
            "skipped": [], "symbols": {}, "last_date": {}, "provisional_funding": {}, "updated_at": None}


def _run(store_dir: Path, meta: dict, frames: dict[str, pd.DataFrame] | None, cap: date,
         workers: int, *, require_new: bool) -> bool:
    start = date.fromisoformat(meta["start"])
    old_end = date.fromisoformat(meta["end"]) if meta["end"] else None
    current = _month(judge_data._today_utc())
    listed = judge_data.list_symbols(MARKET)
    states = meta["symbols"]
    provisional: dict[str, list[date]] = {}
    for ym, syms in meta["provisional_funding"].items():
        for s in syms:
            provisional.setdefault(s, []).append(date.fromisoformat(ym + "-01"))

    def first_day(sym: str) -> date:
        last = _state_date(states.get(sym), "last")
        return last + timedelta(days=1) if last else start

    with ThreadPoolExecutor(max_workers=workers) as pool:
        plans = list(pool.map(lambda s: _plan(s, first_day(s), cap, states.get(s), current), listed))
        avail = [p.available for p in plans if p.available is not None]
        if not avail:
            raise StoreError(f"the archive has no data for any symbol from {start} to {cap}")
        end = max(avail)
        if old_end is not None and end <= old_end:
            if require_new:
                return False
            end = old_end
        with tempfile.TemporaryDirectory(prefix="tektradoor-raw-") as raw:
            loaded = list(pool.map(
                lambda p: _load_symbol(p, end, start, provisional.get(p.sym, []), current, Path(raw)), plans))

    days = _index(start, end)
    kept = [r.sym for r in loaded if r.obs is not None or states.get(r.sym)]
    out = {}
    for n in FRAMES:
        f = frames[n] if frames is not None else pd.DataFrame(index=days[:0], dtype="float64")
        out[n] = f.reindex(index=days, columns=kept).astype("float64")
    new_states, new_prov = {}, {}
    for r in loaded:
        if r.sym not in kept:
            continue
        st = dict(states.get(r.sym) or {})
        if r.obs is not None:
            o_first = r.obs.index[0]
            first = pd.Timestamp(st["first"]) if st.get("first") else o_first
            prev_last = pd.Timestamp(st["last"]) if st.get("last") else None
            o_last = r.obs.index[-1]
            # Join the stored series and the new rows with the judge's rules:
            # forward-fill closes over gaps inside files, volume 0 there.
            span = pd.date_range(first, max(o_last, prev_last or o_last), freq="D", name="date")
            c = out["close"][r.sym].copy()
            v = out["quote_volume"][r.sym].copy()
            c.loc[r.obs.index] = r.obs["close"].to_numpy()
            v.loc[r.obs.index] = r.obs["quote_volume"].to_numpy()
            out["close"][r.sym] = c.loc[span].ffill().reindex(days)
            out["quote_volume"][r.sym] = v.loc[span].fillna(0.0).reindex(days)
            st["first"] = first.date().isoformat()
            st["last"] = max(o_last, prev_last or o_last).date().isoformat()
        if r.monthly_through is not None:
            old = _monthly_through(st)
            st["monthly_through"] = _ym(max(r.monthly_through, old) if old else r.monthly_through)
        st.setdefault("monthly_through", None)
        for m, (series, prov) in r.funding.items():
            out["funding"].loc[series.index, r.sym] = series.to_numpy()
        # Before the first data the judge's funding is 0, after the last NaN.
        first, last = pd.Timestamp(st["first"]), pd.Timestamp(st["last"])
        col = out["funding"][r.sym].copy()
        col.loc[:first - pd.Timedelta(days=1)] = 0.0
        col.loc[last + pd.Timedelta(days=1):] = float("nan")
        out["funding"][r.sym] = col
        months = {m: p for m, (_, p) in r.funding.items()}
        for m in provisional.get(r.sym, []):
            months.setdefault(m, True)
        for m, prov in months.items():
            if prov:
                new_prov.setdefault(_ym(m), []).append(r.sym)
        new_states[r.sym] = st

    meta = {
        "version": META_VERSION,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "listed_symbols": list(listed),
        "skipped": [s for s in listed if s not in kept],
        "symbols": new_states,
        "last_date": {s: new_states[s]["last"] for s in kept},
        "provisional_funding": {k: sorted(v) for k, v in sorted(new_prov.items())},
        "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    _save(store_dir, out, meta)
    return True


def build(store_dir: Path, start: date, end: date, workers: int = WORKERS) -> dict:
    """Bootstrap the store from the archive: start .. the latest published day up to end."""
    _run(Path(store_dir), _empty_meta(start), None, end, workers, require_new=False)
    return read_meta(store_dir)


def update(store_dir: Path, today: date, workers: int = WORKERS) -> bool:
    """Append the days published since the last update (up to today - 1).

    Also re-reads provisional funding months whose zip has appeared and adds
    newly listed symbols. Returns False, changing nothing, if the archive has
    no day after the store's end.
    """
    close, qv, funding, meta = load(store_dir)
    frames = {"close": close, "quote_volume": qv, "funding": funding}
    return _run(Path(store_dir), meta, frames, today - timedelta(days=1), workers, require_new=True)


def provisional_days(meta: dict, lo: date, hi: date) -> list[date]:
    """Days in lo..hi whose funding is provisional for at least one symbol."""
    out = []
    for ym in meta.get("provisional_funding", {}):
        m = date.fromisoformat(ym + "-01")
        out += _days(max(lo, m), min(hi, _month_end(m)))
    return sorted(set(out))
