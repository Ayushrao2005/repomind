"""The website's numbers must come from the eval results: fail if site/data is stale.

Needs the local data/ directory (index + FastAPI checkout) and loads bge-small, so it is
skipped on machines without them.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/index/fastapi").exists() or not (ROOT / "data/llm/limits.json").exists(),
                    reason="needs local data/ (index, repo checkout, learned quota limits)")
def test_site_data_matches_eval_results():
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts/export_site_data.py"), "--check"],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
