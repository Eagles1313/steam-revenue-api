"""Example client: calls the API the way another app would.

Handles slow or flaky connections with a timeout and automatic retries
(useful for the cloud version: a restart or a slow network won't make it fail straight away).

Usage:
    python client_example.py                                   # local server
    python client_example.py --url https://<your-app>.azurewebsites.net --key <API_KEY>
"""

import argparse
import json
import sys

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.schemas import EXAMPLE_GAME


def make_session(retries: int = 4) -> requests.Session:
    """Session that retries on connection errors and 502/503/504 with growing waits (1s, 2s, 4s...)."""
    retry = Retry(total=retries, backoff_factor=1, status_forcelist=[502, 503, 504],
                  allowed_methods=["GET", "POST"], raise_on_status=False)
    session = requests.Session()
    session.mount("http://", HTTPAdapter(max_retries=retry))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def predict(game: dict, url: str, key: str | None = None, timeout: float = 90) -> dict:
    headers = {"X-API-Key": key} if key else {}
    try:
        r = make_session().post(f"{url.rstrip('/')}/predict", json=game, headers=headers, timeout=timeout)
    except requests.exceptions.Timeout:
        sys.exit(f"The server didn't answer within {timeout:.0f} seconds. If it's the cloud version, it may be "
                 "restarting; try again in a minute.")
    except requests.exceptions.ConnectionError:
        sys.exit(f"Couldn't connect to {url}. Is the server running? (uvicorn app.main:app)")

    body = r.json()
    if r.status_code != 200:
        print(f"Request failed ({r.status_code}): {body.get('message')}")
        for d in body.get("details") or []:
            print(f"  - {d['field']}: {d['problem']}")
        sys.exit(1)
    return body


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Call the Steam revenue forecast API")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default=None, help="API key (only needed for the cloud version)")
    args = parser.parse_args()

    print("Input:")
    print(json.dumps(EXAMPLE_GAME, indent=2))
    result = predict(EXAMPLE_GAME, args.url, args.key)
    print("\nOutput:")
    print(json.dumps(result, indent=2))
    rng = result["typical_range"]
    print(f"\nForecast: ${result['predicted_revenue_usd_millions']:.2f}M lifetime revenue "
          f"(typical range ${rng['low_usd_millions']:.2f}M to ${rng['high_usd_millions']:.2f}M)")
