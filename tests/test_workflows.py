"""The daily workflow only reads the repo: no commits, no pushes, a read-only token."""
import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
DAILY = WORKFLOWS / "daily.yml"


def test_daily_workflow_never_commits_or_pushes():
    text = DAILY.read_text(encoding="utf-8")
    for bad in ("git commit", "git push", "contents: write", "secrets."):
        assert bad not in text, bad
    assert re.search(r"^permissions:\n  contents: read\n", text, re.MULTILINE)
    assert "write" not in re.search(r"^permissions:\n((?:  .*\n)+)", text, re.MULTILINE).group(1)


def test_daily_workflow_schedule_and_steps():
    text = DAILY.read_text(encoding="utf-8")
    assert 'cron: "30 3 * * *"' in text and "workflow_dispatch:" in text
    assert "submodules: true" in text and 'python-version: "3.11"' in text
    assert "pip install --require-hashes -r requirements.txt" in text
    assert "actions/cache@" in text and "path: data_store" in text and "restore-keys:" in text
    assert "python -m agent daily" in text
    assert "name: daily-${{ steps.run-date.outputs.date }}" in text and "retention-days: 90" in text


def test_no_workflow_writes_to_the_repo():
    for wf in WORKFLOWS.glob("*.yml"):
        text = wf.read_text(encoding="utf-8")
        assert "git push" not in text and "contents: write" not in text, wf.name
