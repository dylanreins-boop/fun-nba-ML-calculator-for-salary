"""Scrape Basketball-Reference for 2025-26 contracts and advanced stats
(PER, WS, BPM, VORP aren't published on stats.nba.com).
"""
import time
import requests
import pandas as pd
from io import StringIO

OUT_DIR = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/raw"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
DELAY = 4  # seconds between requests, be polite to BR


def fetch_table(url, table_id=None):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    r.encoding = "utf-8"
    html = r.text
    if table_id:
        # BR sometimes hides tables inside HTML comments; unwrap them
        marker = f'id="{table_id}"'
        if marker not in html:
            html = html.replace("<!--", "").replace("-->", "")
    tables = pd.read_html(StringIO(html))
    return tables, html


def main():
    print("Pulling contracts table ...")
    tables, _ = fetch_table("https://www.basketball-reference.com/contracts/players.html")
    contracts = tables[0]
    contracts.columns = [
        "Rk", "Player", "Tm", "Sal2526", "Sal2627", "Sal2728",
        "Sal2829", "Sal2930", "Sal3031", "Guaranteed",
    ]
    contracts = contracts[contracts["Rk"] != "Rk"].reset_index(drop=True)
    contracts.to_csv(f"{OUT_DIR}/br_contracts.csv", index=False)
    print(f"  -> {contracts.shape[0]} rows saved")

    time.sleep(DELAY)

    print("Pulling advanced stats table (PER, WS, BPM, VORP) ...")
    tables, _ = fetch_table(
        "https://www.basketball-reference.com/leagues/NBA_2026_advanced.html",
        table_id="advanced",
    )
    advanced = tables[0]
    # drop the repeated mid-table header rows
    advanced = advanced[advanced["Rk"] != "Rk"].reset_index(drop=True)
    advanced.to_csv(f"{OUT_DIR}/br_advanced.csv", index=False)
    print(f"  -> {advanced.shape[0]} rows saved")


if __name__ == "__main__":
    main()
