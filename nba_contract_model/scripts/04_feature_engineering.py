"""Build the final model-ready feature table: filter noisy small-sample
players, add years of experience, and select a clean, non-redundant feature
set from the ~200 merged columns.
"""
import pandas as pd
from nba_api.stats.endpoints import commonallplayers

RAW = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/raw"
PROCESSED = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/processed"

MIN_GP = 15
MIN_MPG = 10
SEASON_START_YEAR = 2025  # 2025-26 season

# Curated, low-redundancy feature list (drop RANK cols, "expected" (E_) dupes,
# and BR advanced fields that just recompute rate stats we already have).
FEATURE_COLS = [
    "AGE", "EXPERIENCE", "GP", "MIN",
    "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT",
    "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK", "BLKA", "PF", "PTS",
    "PLUS_MINUS",
    "adv_OFF_RATING", "adv_DEF_RATING", "adv_NET_RATING",
    "adv_AST_PCT", "adv_AST_TO", "adv_AST_RATIO",
    "adv_OREB_PCT", "adv_DREB_PCT", "adv_REB_PCT",
    "adv_TM_TOV_PCT", "adv_EFG_PCT", "adv_TS_PCT", "adv_USG_PCT",
    "adv_PACE", "adv_PIE",
    "drv_DRIVES", "drv_DRIVE_PTS", "drv_DRIVE_AST", "drv_DRIVE_TOV",
    "def_DEF_RIM_FGA", "def_DEF_RIM_FG_PCT",
    "cns_CATCH_SHOOT_FGA", "cns_CATCH_SHOOT_FG3_PCT",
    "pup_PULL_UP_FGA", "pup_PULL_UP_FG3_PCT",
    "pas_PASSES_MADE", "pas_POTENTIAL_AST", "pas_AST_POINTS_CREATED",
    "pos_TOUCHES", "pos_TIME_OF_POSS", "pos_PTS_PER_TOUCH",
    "reb_REB_CHANCES", "reb_REB_CONTEST_PCT",
    "spd_DIST_MILES", "spd_AVG_SPEED",
    "hst_CONTESTED_SHOTS", "hst_DEFLECTIONS", "hst_CHARGES_DRAWN",
    "hst_SCREEN_ASSISTS", "hst_LOOSE_BALLS_RECOVERED", "hst_BOX_OUTS",
    "bref_PER", "bref_WS", "bref_WS/48", "bref_BPM", "bref_VORP",
    "bref_OBPM", "bref_DBPM",
]

ID_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "Tm", "bref_Pos"]
TARGET_COLS = ["Sal2526", "Guaranteed"]


def main():
    df = pd.read_csv(f"{PROCESSED}/merged_players.csv")

    experience = commonallplayers.CommonAllPlayers(is_only_current_season=1).get_data_frames()[0]
    experience = experience[["PERSON_ID", "FROM_YEAR"]].rename(columns={"PERSON_ID": "PLAYER_ID"})
    experience["FROM_YEAR"] = pd.to_numeric(experience["FROM_YEAR"], errors="coerce")
    experience["EXPERIENCE"] = SEASON_START_YEAR - experience["FROM_YEAR"]
    df = df.merge(experience[["PLAYER_ID", "EXPERIENCE"]], on="PLAYER_ID", how="left")

    before = len(df)
    df = df[(df["GP"] >= MIN_GP) & (df["MIN"] >= MIN_MPG)].copy()
    df = df[df["Sal2526"].notna() & (df["Sal2526"] > 0)].copy()
    print(f"Filtered {before} -> {len(df)} players (GP>={MIN_GP}, MPG>={MIN_MPG}, has salary)")

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    final = df[ID_COLS + TARGET_COLS + FEATURE_COLS].copy()
    final[FEATURE_COLS] = final[FEATURE_COLS].fillna(final[FEATURE_COLS].median(numeric_only=True))

    final.to_csv(f"{PROCESSED}/model_ready.csv", index=False)
    print(f"Saved model_ready.csv: {final.shape[0]} rows, {final.shape[1]} cols")
    print(f"Salary range: ${final['Sal2526'].min():,.0f} - ${final['Sal2526'].max():,.0f}")


if __name__ == "__main__":
    main()
