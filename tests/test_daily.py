"""The daily run: store update, replay from start, accounts and summary."""
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

import synthetic as syn
from agent import daily, store
from agent.__main__ import main
from agent.account import Account
from agent.judge_link import load_prereg
from agent.replay import replay_frames
from judge import data as judge_data

PREREG_DIR = Path(__file__).resolve().parent.parent / "vendor" / "tektradoor-judge" / "prereg"
PREREGS = ["vendor/tektradoor-judge/prereg/01-zarattini-long.json",
           "vendor/tektradoor-judge/prereg/02-zarattini-long-short.json"]
END = syn.WINDOW_START + timedelta(days=2)
SUMMARY_KEYS = {
    "candidate_id", "status", "start", "last_day", "data_last_date", "starting_equity", "equity",
    "equity_after_costs", "return_since_start", "worst_drop", "open_positions", "todays_trades",
    "provisional", "provisional_from",
}


def config(tmp_path, start: date) -> Path:
    path = tmp_path / "live.json"
    path.write_text(json.dumps({"start": start.isoformat(), "preregs": PREREGS}), encoding="utf-8")
    return path


def fake_store(monkeypatch, end: date, provisional: dict | None = None):
    """The synthetic panel as the store: data_start .. end; update always finds a new day."""
    frames = tuple(f.loc[pd.Timestamp(syn.DATA_START):pd.Timestamp(end)] for f in syn.panel())
    meta = {"start": syn.DATA_START.isoformat(), "end": end.isoformat(),
            "provisional_funding": provisional or {}}
    monkeypatch.setattr(store, "exists", lambda d: True)
    monkeypatch.setattr(store, "read_meta", lambda d: meta)
    monkeypatch.setattr(store, "update", lambda d, today, workers=0: True)
    monkeypatch.setattr(store, "load", lambda d: (*frames, meta))
    return frames


def test_live_config_lists_both_registered_agents():
    cfg = daily.load_config()
    assert cfg["start"] == date(2026, 12, 9)
    assert [p.name for p in cfg["preregs"]] == ["01-zarattini-long.json", "02-zarattini-long-short.json"]
    for p in cfg["preregs"]:
        load_prereg(p)  # registered, unedited


def test_daily_writes_accounts_and_summary(monkeypatch, tmp_path, capsys):
    frames = fake_store(monkeypatch, END, provisional={"2025-03": ["SYN01USDT"]})
    out = tmp_path / "out"
    code = main(["daily", "--store", str(tmp_path / "s"), "--out", str(out), "--today",
                 (END + timedelta(days=1)).isoformat(), "--config", str(config(tmp_path, syn.WINDOW_START))])
    assert code == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["data_last_date"] == END.isoformat()
    assert summary["provisional_funding_months"] == ["2025-03"]
    assert [a["candidate_id"] for a in summary["agents"]] == ["01-zarattini-long", "02-zarattini-long-short"]
    for name, s in zip(PREREGS, summary["agents"]):
        assert set(s) == SUMMARY_KEYS
        # Replay from start is step 1's replay_frames on the same frames.
        expected = replay_frames(PREREG_DIR / Path(name).name, *frames, syn.WINDOW_START, END)
        saved = (out / f"{s['candidate_id']}.json").read_text(encoding="utf-8")
        assert saved == expected.to_json()
        acct = Account.from_json(saved)
        assert s["last_day"] == END.isoformat() and s["status"] == "running"
        assert s["equity"] == acct.equity
        assert s["return_since_start"] == acct.equity / 10_000.0 - 1.0
        assert 0.0 <= s["worst_drop"] < 1.0
        assert s["open_positions"] == [
            {"coin": c, "weight": w, "side": "long" if w > 0 else "short"}
            for c, w in sorted(acct.weights.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        ]
        assert s["todays_trades"] == [t.to_dict() for t in acct.trade_log if t.day == END]
        # March 2025 funding is provisional: the marks from the start (March 26) on.
        assert s["provisional"] is True and s["provisional_from"] == syn.WINDOW_START.isoformat()
    assert any(s["open_positions"] for s in summary["agents"])
    assert "01-zarattini-long: " in capsys.readouterr().out


def test_daily_on_the_first_decision_day_and_before(monkeypatch, tmp_path):
    fake_store(monkeypatch, syn.WINDOW_START - timedelta(days=1))
    out = tmp_path / "out"
    assert daily.run(tmp_path / "s", out, syn.WINDOW_START, config(tmp_path, syn.WINDOW_START)) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))["agents"][0]
    assert s["last_day"] == (syn.WINDOW_START - timedelta(days=1)).isoformat()
    assert s["equity"] == 10_000.0 and s["todays_trades"] and s["provisional"] is False

    later = syn.WINDOW_START + timedelta(days=5)
    assert daily.run(tmp_path / "s", out, syn.WINDOW_START, config(tmp_path, later)) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))["agents"][0]
    assert s["status"] == "waiting" and s["first_decision_day"] == (later - timedelta(days=1)).isoformat()


def test_daily_with_no_new_day_changes_nothing(monkeypatch, tmp_path, capsys):
    fake_store(monkeypatch, END)
    monkeypatch.setattr(store, "update", lambda d, today, workers=0: False)
    out = tmp_path / "out"
    code = main(["daily", "--store", str(tmp_path / "s"), "--out", str(out), "--today", END.isoformat(),
                 "--config", str(config(tmp_path, syn.WINDOW_START))])
    assert code == 0
    assert "no new day" in capsys.readouterr().out
    assert not out.exists()


def test_daily_exits_3_on_a_data_error(monkeypatch, tmp_path, capsys):
    fake_store(monkeypatch, END)

    def broken(d, today, workers=0):
        raise judge_data.ArchiveFetchError("https://data.binance.vision/x", 503)

    monkeypatch.setattr(store, "update", broken)
    code = main(["daily", "--store", str(tmp_path / "s"), "--out", str(tmp_path / "out"),
                 "--config", str(config(tmp_path, syn.WINDOW_START))])
    assert code == 3
    assert "data error" in capsys.readouterr().err
