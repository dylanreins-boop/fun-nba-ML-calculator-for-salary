"""Pull player stats from stats.nba.com for a given season: base, advanced,
player-tracking, and hustle measures. Each call returns all players at once,
so this is ~11 requests total, not one per player.
"""
import time
import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashplayerstats,
    leaguedashptstats,
    leaguehustlestatsplayer,
)

SEASON = "2025-26"
OUT_DIR = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/raw"
HEADERS_DELAY = 1.0  # be polite between calls


def pull_base_or_advanced(measure_type):
    resp = leaguedashplayerstats.LeagueDashPlayerStats(
        season=SEASON,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense=measure_type,
        per_mode_detailed="PerGame",
    )
    return resp.get_data_frames()[0]


def pull_tracking(pt_measure_type):
    resp = leaguedashptstats.LeagueDashPtStats(
        season=SEASON,
        season_type_all_star="Regular Season",
        pt_measure_type=pt_measure_type,
        per_mode_simple="PerGame",
        player_or_team="Player",
    )
    return resp.get_data_frames()[0]


def pull_hustle():
    resp = leaguehustlestatsplayer.LeagueHustleStatsPlayer(
        season=SEASON,
        season_type_all_star="Regular Season",
        per_mode_time="PerGame",
    )
    return resp.get_data_frames()[0]


def main():
    jobs = [
        ("base", lambda: pull_base_or_advanced("Base")),
        ("advanced_nba", lambda: pull_base_or_advanced("Advanced")),
        ("tracking_drives", lambda: pull_tracking("Drives")),
        ("tracking_defense", lambda: pull_tracking("Defense")),
        ("tracking_catchshoot", lambda: pull_tracking("CatchShoot")),
        ("tracking_pullup", lambda: pull_tracking("PullUpShot")),
        ("tracking_passing", lambda: pull_tracking("Passing")),
        ("tracking_possessions", lambda: pull_tracking("Possessions")),
        ("tracking_rebounding", lambda: pull_tracking("Rebounding")),
        ("tracking_speeddistance", lambda: pull_tracking("SpeedDistance")),
        ("hustle", pull_hustle),
    ]

    for name, fn in jobs:
        print(f"Pulling {name} ...")
        try:
            df = fn()
            path = f"{OUT_DIR}/{name}.csv"
            df.to_csv(path, index=False)
            print(f"  -> {df.shape[0]} rows, {df.shape[1]} cols saved to {path}")
        except Exception as e:
            print(f"  !! FAILED: {e}")
        time.sleep(HEADERS_DELAY)


if __name__ == "__main__":
    main()
