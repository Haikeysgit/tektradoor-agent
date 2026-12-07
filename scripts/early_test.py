"""Early test of the registered agents, run before any announcement post.

This is NOT the judge's official Test run: it skips the judge's gates (the
announcement post among them) and writes nothing to the judge's results/.
Everything after the gates is the judge's own code, in the same order as
judge.judge.run(): load, universe, exclusions, portfolio_weights,
net_returns, benchmark, diagnostics, verdict, luck odds.

Data: Binance's public archive (data.binance.vision), through the judge's own
loaders. Each coin's existing archive files are listed first, so no request
is made for a month Binance does not have.

    python scripts/early_test.py [--out DIR] [--threads N] [--skip-luck]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent.judge_link import J, load_prereg  # noqa: E402
from judge import data, diagnostics  # noqa: E402
from judge.costs import net_returns  # noqa: E402
from judge.strategies.donchian import portfolio_weights  # noqa: E402

logging.basicConfig(level=logging.ERROR)
PRE = ROOT / "vendor/tektradoor-judge/prereg"
NAMES = ("01-zarattini-long", "02-zarattini-long-short")
CACHE = ROOT / "data_cache"
FUNDING_UNAVAILABLE: list[str] = []  # coin-months whose funding could not be fetched (counted as 0)


def months_listed(prefix: str) -> list[date]:
    """Months of the .zip files under an archive prefix."""
    out, marker = [], ""
    while True:
        url = f"{data.S3_LIST}?prefix={prefix}&delimiter=/" + (f"&marker={marker}" if marker else "")
        tree = ET.fromstring(data._http_get(url).content)
        ns = tree.tag.split("}")[0] + "}" if tree.tag.startswith("{") else ""
        keys = [c.find(f"{ns}Key").text for c in tree.findall(f"{ns}Contents")]
        for k in keys:
            m = re.search(r"-(\d{4})-(\d{2})\.zip$", k)
            if m:
                out.append(date(int(m[1]), int(m[2]), 1))
        if (tree.findtext(f"{ns}IsTruncated") or "").lower() != "true" or not keys:
            break
        marker = keys[-1]
    return sorted(set(out))


def month_end(m: date) -> date:
    return date(m.year + (m.month == 12), m.month % 12 + 1, 1) - timedelta(days=1)


def funding_month(sym: str, s: date, e: date) -> pd.Series:
    try:
        return data.daily_funding(sym, s, e, CACHE)
    except data.ArchiveFetchError:
        # No archive zip and the funding API refused (it blocks some regions).
        FUNDING_UNAVAILABLE.append(f"{sym} {s:%Y-%m}")
        days = pd.date_range(pd.Timestamp(s), pd.Timestamp(e), freq="D", name="date")
        return pd.Series(0.0, index=days, name=sym)


def one(sym: str, start: date, end: date):
    for attempt in range(5):
        try:
            km = [m for m in months_listed(f"data/futures/um/monthly/klines/{sym}/1d/")
                  if month_end(m) >= start and m <= end]
            if not km:
                return sym, None, None
            k = data.daily_klines(sym, "um", max(start, km[0]), min(end, month_end(km[-1])), CACHE)
            last = k.attrs["last_date"].date()
            parts = [funding_month(sym, max(start, m), min(end, last, month_end(m)))
                     for m in data._month_starts(max(start, km[0]), min(end, last))]
            return sym, k, (pd.concat(parts) if parts else pd.Series(dtype=float))
        except data.NoDataInWindow:
            return sym, None, None
        except Exception as exc:  # transient network errors
            if attempt == 4:
                raise
            print(f"retry {sym}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))


def load(start: date, end: date, threads: int):
    symbols = data.list_symbols("um")
    print(f"{len(symbols)} listed coins; loading {start}..{end}", flush=True)
    res, t = {}, time.time()
    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(one, s, start, end) for s in symbols]
        for i, fu in enumerate(as_completed(futs), 1):
            sym, k, f = fu.result()
            res[sym] = (k, f)
            if i % 100 == 0:
                print(f"{i}/{len(symbols)} coins loaded ({time.time() - t:.0f}s)", flush=True)
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D", name="date")
    kept = [s for s in symbols if res[s][0] is not None]
    close = pd.DataFrame({s: res[s][0]["close"] for s in kept}, columns=kept).reindex(days)
    vol = pd.DataFrame({s: res[s][0]["quote_volume"] for s in kept}, columns=kept).reindex(days)
    fund = pd.DataFrame({s: res[s][1] for s in kept}, columns=kept).reindex(days)
    for s in kept:  # as the judge's panel: funding is 0 (not missing) up to the coin's last day
        last = res[s][0].attrs["last_date"]
        fund.loc[:last, s] = fund.loc[:last, s].fillna(0.0)
    close.attrs["last_date"] = {s: res[s][0].attrs["last_date"] for s in kept}
    close.attrs["skipped"] = [s for s in symbols if s not in kept]
    close.attrs["listed_symbols"] = list(symbols)
    return close, vol, fund


def run_one(name: str, close, qv, funding, out: Path, skip_luck: bool) -> dict:
    reg = load_prereg(PRE / f"{name}.json")
    p = reg.rules
    win = J.window("test", p, None)
    universe = J._monthly_universe(close, qv, J.JUDGING["universe_size"])
    ever = set().union(*universe.values())
    members = [c for c in close.columns if c in ever]
    close, qv = close[members], qv[members]
    funding = funding.reindex(columns=members)
    excluded = J._daily_exclusions(close, qv, win)
    long_short = p["long_short"]
    lookbacks = tuple(p["lookbacks"])
    vol_target, vol_window = float(p["vol_target"]), int(p["vol_window"])
    per_coin_cap = float(p["per_coin_cap_repro"])
    gross_cap = float(J.JUDGING["gross_cap"])
    cost = float(J.JUDGING["cost_per_side"])
    threshold = float(J.JUDGING["rebalance_threshold"])
    weights, changed = portfolio_weights(close, universe, long_short, per_coin_cap, gross_cap, excluded,
                                         lookbacks=lookbacks, vol_target=vol_target, vol_window=vol_window)
    strat = J.window_slice(net_returns(J.start_flat(weights, win), changed, close, funding, cost, threshold), win)
    bench = J.benchmark_returns(close, funding, universe, cost, excluded=excluded, window=win)
    diag = diagnostics.strategy_diagnostics(
        J.start_flat(weights, win), close, funding, cost, win, strat, gross_cap=gross_cap,
        member=J._universe_mask(close.index, list(close.columns), universe),
        excluded=J._excluded_mask(close.index, list(close.columns), excluded),
        rebalance_threshold=threshold, changed=changed, bench=bench,
    )
    v = J.verdict(strat, bench, "test")
    result = {
        "candidate_id": p["candidate_id"],
        "early_test_not_official": True,
        "prereg_sha256": reg.sha256,
        "judge_tree_hash": reg.judge_tree_hash,
        "window": [win[0].isoformat(), win[1].isoformat()],
        "passed": v["passed"],
        "verdict": v,
        "total_return": J._total_return(strat),
        "bench_total_return": J._total_return(bench),
        "diagnostics": diag,
        "universe_by_month": {d.isoformat(): c for d, c in sorted(universe.items())},
        "strategy_daily": {d.strftime("%Y-%m-%d"): float(x) for d, x in strat.items()},
        "bench_daily": {d.strftime("%Y-%m-%d"): float(x) for d, x in bench.items()},
    }
    print(f"{name}: return {result['total_return']:+.2%}, holding {result['bench_total_return']:+.2%}, "
          f"passed={v['passed']}", flush=True)
    if not skip_luck:
        t = time.time()
        models = J.observed_path_models(close, universe, excluded, lookbacks, long_short, win)
        flips, probs = J.sim_path_args(models, long_short)
        result["luck_odds"] = J.luck_odds(
            close, funding, universe, long_short, flips, J.JUDGING["n_sims"], p["seed"], "test", cost, gross_cap,
            bench=bench, state_probs=probs, rebalance_threshold=threshold, lookbacks=lookbacks,
            per_coin_cap=per_coin_cap, vol_target=vol_target, vol_window=vol_window, excluded=excluded, window=win,
        )
        print(f"{name}: luck odds done ({time.time() - t:.0f}s)", flush=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result


def summary_md(results: list[dict]) -> str:
    lines = ["# Early test (not the official run)", ""]
    for r in results:
        d = r["diagnostics"]
        lines += [
            f"## {r['candidate_id']}: {'PASSED' if r['passed'] else 'FAILED'}",
            f"- Window: {r['window'][0]} to {r['window'][1]}",
            f"- Agent made: {r['total_return']:+.1%}",
            f"- Holding the same coins made: {r['bench_total_return']:+.1%}",
            f"- Diagnostics: {json.dumps(d, default=str)[:1500]}",
            "",
        ]
    if FUNDING_UNAVAILABLE:
        lines += [f"Funding unavailable (counted as 0) for {len(FUNDING_UNAVAILABLE)} coin-months: "
                  + ", ".join(FUNDING_UNAVAILABLE[:50]), ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "out")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--skip-luck", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    win = J.window("test", load_prereg(PRE / f"{NAMES[0]}.json").rules, None)
    close, qv, fund = load(win[0] - timedelta(days=J.LOOKBACK_DAYS), win[1], a.threads)
    print(f"data loaded: {close.shape[0]} days x {close.shape[1]} coins", flush=True)
    results = [run_one(n, close, qv, fund, a.out, a.skip_luck) for n in NAMES]
    text = summary_md(results)
    (a.out / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
