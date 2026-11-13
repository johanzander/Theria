"""Fetch GET endpoints from the running add-on through Home Assistant ingress (read-only).

Run from the repository root:

    .venv/bin/python scripts/fetch_live.py OUTDIR /api/plan/forecast-check?days=7 /api/plan/day ...

Each answer is saved as JSON in OUTDIR, named after its path. Useful paths: /api/plan/forecast-check,
/api/plan/day?day=YYYY-MM-DD, /api/energy-forecast, /api/savings, /api/model/health,
/api/plan/execution, /api/plan/trace?hours=N, /api/plan/log.
"""

import asyncio
import os
import re
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pull_addon_data import HEADERS, ingress


def file_name(path: str) -> str:
    """`/api/plan/day?day=2026-11-11` -> `api_plan_day_day-2026-11-11.json`."""
    name = path.strip("/").replace("=", "-")
    return re.sub(r"[/?&]", "_", name) + ".json"


def main(target: Path, paths: list[str]) -> None:
    load_dotenv()
    url, token = os.environ["HA_URL"].rstrip("/"), os.environ["HA_TOKEN"]
    entry, session = asyncio.run(ingress(url, token))
    target.mkdir(parents=True, exist_ok=True)
    for path in paths:
        response = requests.get(
            f"{url}{entry}{path}",
            cookies={"ingress_session": session},
            headers={**HEADERS, "Authorization": f"Bearer {token}"},
            timeout=120,
        )
        (target / file_name(path)).write_text(response.text)
        print(f"{response.status_code} {path} ({len(response.text)} bytes)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:])
