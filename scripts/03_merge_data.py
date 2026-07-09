"""Merge stats.nba.com data (base/advanced/tracking/hustle, keyed by PLAYER_ID)
with Basketball-Reference contracts + advanced stats (PER/WS/BPM/VORP),
matched by normalized player name since the two sources don't share IDs.
"""
import re
import unicodedata
import pandas as pd

RAW = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/raw"
PROCESSED = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/processed"

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = name.lower()
    name = re.sub(r"[.\'’]", "", name)  # drop periods and apostrophes
    name = re.sub(r"[-]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    tokens = [t for t in name.split(" ") if t not in SUFFIXES]
    return " ".join(tokens)


def load_nba_stats():
    base = pd.read_csv(f"{RAW}/base.csv")
    keep_id = base[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "GP", "MIN"]].copy()

    def prefixed(path, prefix, drop_cols):
        df = pd.read_csv(path)
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        rename = {c: f"{prefix}_{c}" for c in df.columns if c != "PLAYER_ID"}
        return df.rename(columns=rename)

    common_drop = [
        "PLAYER_NAME", "NICKNAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE",
        "GP", "W", "L", "W_PCT", "MIN", "TEAM_COUNT",
    ]
    rank_cols_dropper = lambda df: df.drop(columns=[c for c in df.columns if c.endswith("_RANK")])

    merged = keep_id.copy()

    sources = [
        ("base_stats", f"{RAW}/base.csv"),
        ("adv", f"{RAW}/advanced_nba.csv"),
        ("drv", f"{RAW}/tracking_drives.csv"),
        ("def", f"{RAW}/tracking_defense.csv"),
        ("cns", f"{RAW}/tracking_catchshoot.csv"),
        ("pup", f"{RAW}/tracking_pullup.csv"),
        ("pas", f"{RAW}/tracking_passing.csv"),
        ("pos", f"{RAW}/tracking_possessions.csv"),
        ("reb", f"{RAW}/tracking_rebounding.csv"),
        ("spd", f"{RAW}/tracking_speeddistance.csv"),
        ("hst", f"{RAW}/hustle.csv"),
    ]

    for prefix, path in sources:
        df = pd.read_csv(path)
        df = rank_cols_dropper(df)
        drop = [c for c in common_drop if c in df.columns]
        # tracking/hustle files use PLAYER_NAME/TEAM_ABBREVIATION too; keep only PLAYER_ID as key
        df = df.drop(columns=[c for c in drop if c != "PLAYER_ID"])
        if prefix != "base_stats":
            rename = {c: f"{prefix}_{c}" for c in df.columns if c != "PLAYER_ID"}
            df = df.rename(columns=rename)
        merged = merged.merge(df, on="PLAYER_ID", how="left", suffixes=("", f"_{prefix}"))

    merged["name_key"] = merged["PLAYER_NAME"].apply(normalize_name)
    return merged


def load_br_contracts():
    df = pd.read_csv(f"{RAW}/br_contracts.csv")
    money_cols = ["Sal2526", "Sal2627", "Sal2728", "Sal2829", "Sal2930", "Sal3031", "Guaranteed"]
    for c in money_cols:
        df[c] = (
            df[c].astype(str)
            .str.replace(r"[\$,]", "", regex=True)
            .replace({"nan": None})
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["name_key"] = df["Player"].apply(normalize_name)
    # a handful of players appear twice on the contracts page (rare data errors) - keep highest salary
    df = df.sort_values("Sal2526", ascending=False).drop_duplicates("name_key", keep="first")
    return df[["name_key", "Player", "Tm", "Sal2526", "Guaranteed"]]


def load_br_advanced():
    df = pd.read_csv(f"{RAW}/br_advanced.csv")
    df["name_key"] = df["Player"].apply(normalize_name)
    # for traded players, BR lists a combined "2TM"/"3TM"/etc row plus per-team rows.
    # keep the combined row when present, else the single row.
    df["is_total_row"] = df["Team"].astype(str).str.match(r"^\dTM$")
    df = df.sort_values("is_total_row", ascending=False).drop_duplicates("name_key", keep="first")
    keep_cols = [
        "name_key", "PER", "TS%", "USG%", "AST%", "TRB%", "STL%", "BLK%", "TOV%",
        "OWS", "DWS", "WS", "WS/48", "OBPM", "DBPM", "BPM", "VORP", "Pos",
    ]
    return df[keep_cols].add_prefix("bref_").rename(columns={"bref_name_key": "name_key"})


def main():
    nba = load_nba_stats()
    contracts = load_br_contracts()
    advanced = load_br_advanced()

    merged = nba.merge(contracts, on="name_key", how="inner")
    merged = merged.merge(advanced, on="name_key", how="left")

    unmatched_nba = nba[~nba["name_key"].isin(contracts["name_key"])]
    print(f"NBA players with no contract match: {len(unmatched_nba)}")
    unmatched_nba[["PLAYER_NAME"]].to_csv(f"{PROCESSED}/unmatched_no_contract.csv", index=False)

    unmatched_adv = merged[merged["bref_PER"].isna()]
    print(f"Merged players missing BR advanced stats: {len(unmatched_adv)}")

    print(f"Final merged dataset: {merged.shape[0]} players, {merged.shape[1]} columns")
    merged.to_csv(f"{PROCESSED}/merged_players.csv", index=False)


if __name__ == "__main__":
    main()
