"""A fake Binance public archive for the store tests (no network).

It serves the three things the store and the judge's loader request through
``judge.data._http_get``:

* the S3 listing (``S3_LIST?prefix=...&delimiter=/[&marker=...]``), paged
  ``page_size`` entries at a time, as ListBucketResult XML;
* archive files (``ARCHIVE/data/...``): kline and funding zips and their
  ``.CHECKSUM`` sidecars, only once published; anything else is a 404;
* the live funding API (``FAPI_FUNDING``), which returns no rows.

Every request is recorded, and every 404 and API call separately, so tests
can count them. Coin data is deterministic per symbol.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

import numpy as np

from judge import data as judge_data

NS = "http://s3.amazonaws.com/doc/2006-03-01/"
KLINE_HEADER = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                "taker_buy_volume,taker_buy_quote_volume,ignore")
FUNDING_HEADER = "calc_time,funding_interval_hours,last_funding_rate"


def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def month_end(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1) - timedelta(days=1)


def _ms(d: date, hour: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, hour, tzinfo=timezone.utc).timestamp() * 1000)


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, text)
    return buf.getvalue()


@dataclass
class Coin:
    symbol: str
    first: date
    last: date
    drop: frozenset = frozenset()  # days left out of the monthly zip (gaps inside a file)
    close: dict = field(default_factory=dict)
    quote_volume: dict = field(default_factory=dict)
    funding: dict = field(default_factory=dict)  # date -> [(ms, rate)] at 00, 08, 16 UTC

    def __post_init__(self):
        seed = int(hashlib.sha256(self.symbol.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        n = (self.last - self.first).days + 1
        closes = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, n)))
        vols = rng.uniform(1e6, 5e7, n)
        rates = rng.normal(1e-4, 2e-4, (n, 3))
        for i in range(n):
            d = self.first + timedelta(days=i)
            self.close[d] = float(closes[i])
            self.quote_volume[d] = float(vols[i])
            self.funding[d] = [(_ms(d, h), float(rates[i, j])) for j, h in enumerate((0, 8, 16))]

    def days(self, lo: date, hi: date) -> list[date]:
        lo, hi = max(lo, self.first), min(hi, self.last)
        return [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]

    def kline_csv(self, days) -> str:
        rows = [KLINE_HEADER]
        for d in days:
            c, v = self.close[d], self.quote_volume[d]
            rows.append(f"{_ms(d)},{c!r},{c!r},{c!r},{c!r},1.0,{_ms(d) + 86_399_999},{v!r},1,0.5,{v / 2!r},0")
        return "\n".join(rows) + "\n"

    def funding_csv(self, days) -> str:
        rows = [FUNDING_HEADER]
        for d in days:
            rows += [f"{t},8,{r!r}" for t, r in self.funding[d]]
        return "\n".join(rows) + "\n"

    def daily_funding_sum(self, d: date) -> float:
        return float(sum(r for _, r in self.funding[d]))


class FakeArchive:
    def __init__(self, today: date, page_size: int = 7):
        self.today = today
        self.page_size = page_size
        self.coins: dict[str, Coin] = {}
        self.objects: dict[str, bytes] = {}
        self.requests: list[str] = []
        self.missing: list[str] = []
        self.fapi: list[dict] = []

    # ------------------------------------------------------------ content

    def add(self, coin: Coin) -> Coin:
        self.coins[coin.symbol] = coin
        return coin

    def _put(self, key: str, blob: bytes) -> None:
        name = key.rsplit("/", 1)[-1]
        self.objects[key] = blob
        self.objects[key + ".CHECKSUM"] = f"{hashlib.sha256(blob).hexdigest()}  {name}\n".encode()

    def publish_monthly(self, sym: str, m: date) -> None:
        coin = self.coins[sym]
        days = [d for d in coin.days(month_start(m), month_end(m)) if d not in coin.drop]
        if days:
            stamp = f"{m.year:04d}-{m.month:02d}"
            name = f"{sym}-1d-{stamp}"
            self._put(f"data/futures/um/monthly/klines/{sym}/1d/{name}.zip", _zip(name + ".csv", coin.kline_csv(days)))

    def publish_daily(self, sym: str, d: date) -> None:
        coin = self.coins[sym]
        if coin.first <= d <= coin.last:
            name = f"{sym}-1d-{d.isoformat()}"
            self._put(f"data/futures/um/daily/klines/{sym}/1d/{name}.zip", _zip(name + ".csv", coin.kline_csv([d])))

    def publish_funding(self, sym: str, m: date) -> None:
        coin = self.coins[sym]
        days = coin.days(month_start(m), month_end(m))
        if days:
            name = f"{sym}-fundingRate-{m.year:04d}-{m.month:02d}"
            self._put(f"data/futures/um/monthly/fundingRate/{sym}/{name}.zip", _zip(name + ".csv", coin.funding_csv(days)))

    def publish(self, monthly_through: date, daily_from: date, daily_through: date, funding_through: date) -> None:
        """Monthly klines and funding for every month up to the given ones; daily zips from..through."""
        for sym, coin in self.coins.items():
            m = month_start(coin.first)
            while m <= month_start(max(monthly_through, funding_through)):
                if m <= monthly_through:
                    self.publish_monthly(sym, m)
                if m <= funding_through:
                    self.publish_funding(sym, m)
                m = month_start(month_end(m) + timedelta(days=1))
            d = daily_from
            while d <= daily_through:
                self.publish_daily(sym, d)
                d += timedelta(days=1)

    # ------------------------------------------------------------ HTTP

    def archive_fetches(self) -> list[str]:
        """Archive file requests (zips and checksums), not listings or API calls."""
        return [u for u in self.requests if u.startswith(judge_data.ARCHIVE + "/")]

    def http_get(self, url: str, params: dict | None = None, allow_404: bool = False):
        self.requests.append(url)
        if url.startswith(judge_data.S3_LIST):
            return _Resp(self._listing(url).encode())
        if url == judge_data.FAPI_FUNDING:
            self.fapi.append(dict(params or {}))
            return _Resp(b"[]", payload=[])
        if url.startswith(judge_data.ARCHIVE + "/"):
            key = url[len(judge_data.ARCHIVE) + 1:]
            if key in self.objects:
                return _Resp(self.objects[key])
            self.missing.append(url)
            raise judge_data.MissingArchiveFile(f"404 not found: {url}")
        raise AssertionError(f"unexpected URL {url}")

    def _listing(self, url: str) -> str:
        q = parse_qs(urlsplit(url).query, keep_blank_values=True)
        prefix = q.get("prefix", [""])[0]
        delim = q.get("delimiter", [""])[0]
        marker = q.get("marker", [""])[0]
        entries: dict[str, str] = {}
        for key in self.objects:
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix):]
            if delim and delim in rest:
                p = prefix + rest[: rest.index(delim) + len(delim)]
                entries[p] = "prefix"
            else:
                entries[key] = "key"
        names = [n for n in sorted(entries) if n > marker]
        page, truncated = names[: self.page_size], len(names) > self.page_size
        parts = [f'<?xml version="1.0" encoding="UTF-8"?>\n<ListBucketResult xmlns="{NS}">',
                 f"<Name>data.binance.vision</Name><Prefix>{prefix}</Prefix><Marker>{marker}</Marker>",
                 f"<MaxKeys>{self.page_size}</MaxKeys><Delimiter>{delim}</Delimiter>",
                 f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"]
        if truncated and delim:
            parts.append(f"<NextMarker>{page[-1]}</NextMarker>")
        for n in page:
            if entries[n] == "key":
                parts.append(f"<Contents><Key>{n}</Key><Size>{len(self.objects[n])}</Size></Contents>")
            else:
                parts.append(f"<CommonPrefixes><Prefix>{n}</Prefix></CommonPrefixes>")
        parts.append("</ListBucketResult>")
        return "".join(parts)


class _Resp:
    status_code = 200

    def __init__(self, content: bytes, payload=None):
        self.content = content
        self._payload = payload

    @property
    def text(self) -> str:
        return self.content.decode("utf-8")

    def json(self):
        return self._payload


def install(monkeypatch, archive: FakeArchive) -> FakeArchive:
    """Route the judge's HTTP layer to the fake and pin the judge's 'today'."""
    monkeypatch.setattr(judge_data, "_http_get", archive.http_get)
    monkeypatch.setattr(judge_data, "_today_utc", lambda: archive.today)

    def no_network(*a, **k):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(judge_data.requests, "get", no_network)
    return archive
