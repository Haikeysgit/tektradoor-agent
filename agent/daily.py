"""The daily run: update the data store, replay each live agent from its start,
write the accounts and a summary.

    python -m agent daily [--store DIR] [--out DIR] [--today YYYY-MM-DD] [--config FILE]

1. Update the store (agent/store.py) to the latest day the archive has
   published (or build it if there is none). If the archive has nothing new,
   print "no new day", change nothing and exit 0.
2. For each agent in agent/live.json, replay from the shared start date to
   the store's last day with ``replay_frames`` (step 1's replay, the judge's
   own rules day by day). The account is a pure function of the public data,
   so nothing but the data store carries over between runs.
3. Write ``out/{candidate_id}.json`` (the account) and ``out/summary.json``.

Equity marks in months whose funding zip is not out yet use 0 funding and are
flagged provisional; a later run recomputes them exactly. Trades read closes
only, so they never depend on funding.

Exit codes: 0 done (or no new day), 2 refused (prereg or judge check), 3 a
data error.
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from agent import store
from agent.account import Account
from agent.judge_link import J, ROOT, Registered, load_prereg
from agent.replay import daily_returns, replay_frames
from agent.step import daily_step
from judge import data as judge_data
from judge.metrics import max_drawdown

LIVE_CONFIG = Path(__file__).resolve().parent / "live.json"
DEFAULT_OUT = ROOT / "out"

DATA_ERRORS = (
    store.StoreError, judge_data.DataIntegrityError, judge_data.ArchiveFetchError,
    judge_data.MissingArchiveFile, judge_data.ChecksumMismatch, J.DataNotReady, OSError,
)


def load_config(path: Path = LIVE_CONFIG) -> dict:
    """{"start": date, "preregs": [Path, ...]}; prereg paths are relative to the repo root."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "start": date.fromisoformat(raw["start"]),
        "preregs": [(ROOT / p).resolve() for p in raw["preregs"]],
    }


def replay_live(prereg: Registered, close, quote_volume, funding, start: date, end: date) -> Account | None:
    """The account from start to end's close (None before the first decision day).

    From start on this is ``replay_frames``. On the first decision day
    (start - 1) the book is flat and makes its first trades: one daily_step.
    """
    if end >= start:
        return replay_frames(prereg, close, quote_volume, funding, start, end)
    account = Account.open(prereg, start)
    if end < account.first_decision_day:
        return None
    lo, hi = pd.Timestamp(account.data_start), pd.Timestamp(end)
    cut = [f.loc[lo:hi] for f in (close, quote_volume, funding)]
    account, _ = daily_step(prereg, *cut, account, end)
    return account


def agent_summary(account: Account, meta: dict) -> dict:
    last = account.last_day
    prov = store.provisional_days(meta, account.start, last) if last else []
    return {
        "candidate_id": account.candidate_id,
        "status": "running",
        "start": account.start.isoformat(),
        "last_day": last.isoformat() if last else None,
        "data_last_date": meta["end"],
        "starting_equity": account.starting_equity,
        "equity": account.equity,
        "equity_after_costs": account.equity_after_costs,
        "return_since_start": account.equity / account.starting_equity - 1.0,
        "worst_drop": max_drawdown(daily_returns(account)),
        "open_positions": [
            {"coin": c, "weight": w, "side": "long" if w > 0 else "short"}
            for c, w in sorted(account.weights.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        ],
        "todays_trades": [t.to_dict() for t in account.trade_log if t.day == last],
        "provisional": bool(prov),
        "provisional_from": prov[0].isoformat() if prov else None,
    }


def waiting_summary(prereg: Registered, start: date, meta: dict) -> dict:
    return {
        "candidate_id": prereg.rules["candidate_id"],
        "status": "waiting",
        "start": start.isoformat(),
        "first_decision_day": (start - timedelta(days=1)).isoformat(),
        "data_last_date": meta["end"],
    }


def _write(path: Path, payload: str) -> None:
    path.write_text(payload, encoding="utf-8", newline="\n")


def run(store_dir: Path, out_dir: Path, today: date, config_path: Path = LIVE_CONFIG,
        workers: int = store.WORKERS) -> int:
    cfg = load_config(config_path)
    start = cfg["start"]
    data_start = start - timedelta(days=J.LOOKBACK_DAYS)
    preregs = [load_prereg(p) for p in cfg["preregs"]]  # registered preregs only

    if store.exists(store_dir) and date.fromisoformat(store.read_meta(store_dir)["start"]) <= data_start:
        if not store.update(store_dir, today, workers=workers):
            print(f"no new day: the archive has nothing after {store.read_meta(store_dir)['end']}")
            return 0
    else:
        print(f"building the data store from {data_start} (no store, or it starts after {data_start})")
        store.build(store_dir, data_start, today - timedelta(days=1), workers=workers)
    close, qv, funding, meta = store.load(store_dir)
    end = date.fromisoformat(meta["end"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agents = []
    for prereg in preregs:
        account = replay_live(prereg, close, qv, funding, start, end)
        if account is None:
            agents.append(waiting_summary(prereg, start, meta))
            print(f"{prereg.rules['candidate_id']}: waiting, the first decision day is {start - timedelta(days=1)}")
            continue
        _write(out_dir / f"{account.candidate_id}.json", account.to_json())
        s = agent_summary(account, meta)
        agents.append(s)
        flag = " (provisional funding)" if s["provisional"] else ""
        print(f"{s['candidate_id']}: {s['last_day']} equity {s['equity']:,.2f} "
              f"({s['return_since_start']:+.2%}), worst drop {s['worst_drop']:.2%}, "
              f"{len(s['open_positions'])} positions, {len(s['todays_trades'])} trades today{flag}")
    summary = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "data_last_date": meta["end"],
        "provisional_funding_months": sorted(meta["provisional_funding"]),
        "agents": agents,
    }
    _write(out_dir / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return 0


def main(store_dir: Path, out_dir: Path, today: date | None, config_path: Path) -> int:
    today = today or datetime.now(timezone.utc).date()
    try:
        return run(store_dir, out_dir, today, config_path)
    except DATA_ERRORS as exc:
        print(f"data error: {exc}", file=sys.stderr)
        return 3
