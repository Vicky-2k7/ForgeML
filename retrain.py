"""Schedule this command against an already running local Forge ML service."""

import argparse
from pathlib import Path
import httpx

parser = argparse.ArgumentParser()
parser.add_argument("csv", type=Path)
parser.add_argument("target")
parser.add_argument("--port", default=8790, type=int)
args = parser.parse_args()
if args.csv.stat().st_size > 1000000:
    parser.error("CSV exceeds 1 MB")
with httpx.Client(
    base_url=f"http://127.0.0.1:{args.port}", timeout=300, trust_env=False
) as client:
    response = client.post(
        "/train",
        json=dict(
            name=args.csv.name,
            csv=args.csv.read_text(encoding="utf-8-sig"),
            target=args.target,
        ),
    )
    if not response.is_success:
        parser.error(response.text)
    print(
        "Candidates trained:",
        response.json(),
        "Review in Experiments before promotion.",
    )
