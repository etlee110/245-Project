"""Build the edge-rusher analysis datasets described in BST_245_Proposal.pdf.

Outputs (written to data/edge_rushers/):
  er_players.csv          one row per edge rusher: bio, draft, combine results,
                          career outcomes, alignment summary, play counts
  er_plays.csv            one row per (player, pass-rush play): play context,
                          pass-rush outcomes (pressure, sack, get-off, ...)
  er_game_tracking.csv    10 Hz game tracking for each player on each of those
                          plays, with frame number and time relative to the snap
  er_combine_tracking.csv 10 Hz combine tracking for the drills the proposal
                          uses (40, short shuttle, 3-cone, DL/LB position drills)

Definitions
  Edge rusher : nfl_position in {DE, OLB} AND lines up at EDGE on >= 50% of
                defensive snaps in player_play (drops interior DEs such as
                Fiske/Stills/Redmond who are listed DE but play inside).
  Play        : regular-season pass play (pass_result in C/I/IN/S/R), not
                nullified by penalty, player lined up at EDGE and rushed the
                passer (blitzing == True).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = DATA / "edge_rushers"
OUT.mkdir(exist_ok=True)

EDGE_POSITIONS = ["DE", "OLB"]
MIN_EDGE_SHARE = 0.5
PASS_RESULTS = ["C", "I", "IN", "S", "R"]
COMBINE_DRILL_TYPES = [
    "FORTY_YARD_DASH",
    "SHORT_SHUTTLE",
    "THREE_CONE_DRILL",
    "SKILL_DRILLS_DL",
    "SKILL_DRILLS_LB",
]
CHUNK = 2_000_000

# ---------------------------------------------------------------- players
players = pd.read_csv(DATA / "players.csv")
combine = pd.read_csv(DATA / "combine_results.csv")
careers = pd.read_csv(DATA / "player_career_successes.csv")
games = pd.read_csv(DATA / "games.csv")
pp = pd.read_csv(DATA / "player_play.csv", low_memory=False)

cand = players[players["nfl_position"].isin(EDGE_POSITIONS)]
align = (
    pp[pp["nfl_id"].isin(cand["nfl_id"])]
    .groupby("nfl_id")
    .agg(
        total_snaps=("play_id", "size"),
        edge_share=("lined_up_position", lambda v: (v == "EDGE").mean()),
    )
    .reset_index()
)
edge_ids = set(align.loc[align["edge_share"] >= MIN_EDGE_SHARE, "nfl_id"])

# ---------------------------------------------------------------- plays
plays = pp[
    pp["nfl_id"].isin(edge_ids)
    & (pp["lined_up_position"] == "EDGE")
    & pp["pass_result"].isin(PASS_RESULTS)
    & (pp["play_nullified_by_penalty"] == "N")
    & (pp["blitzing"] == True)  # noqa: E712  (column is object dtype)
].merge(games, on="game_id", how="left")
plays = plays[plays["season_type"] == "REG"]

# keep context + defensive pass-rush columns; drop offense-only fields
drop_cols = [
    "target", "rec_yards", "rush_yards", "yards_after_catch", "route_ran",
    "separation_at_pass_forward", "cushion", "expected_yards_after_catch",
    "extended_sack_allowed", "pass_rushers_encountered",
    "peak_pressure_probability_allowed", "pressure_allowed", "sack_allowed",
    "time_to_pressure_allowed",
]
plays = plays.drop(columns=drop_cols)
plays["pressure"] = (
    plays["time_to_pressure"].notna() | plays["time_to_qb_hurry"].notna()
    | (plays["sack"] == 1)
).astype(int)
plays = plays.sort_values(["nfl_id", "game_id", "play_id"]).reset_index(drop=True)

play_counts = plays.groupby("nfl_id").agg(
    n_pass_rush_plays=("play_id", "size"),
    n_games=("game_id", "nunique"),
    pressure_rate=("pressure", "mean"),
).reset_index()

er_players = (
    players[players["nfl_id"].isin(edge_ids)]
    .merge(combine.drop(columns="draft_year"), on="nfl_id", how="left")
    .merge(careers, on="nfl_id", how="left")
    .merge(align, on="nfl_id", how="left")
    .merge(play_counts, on="nfl_id", how="left")
)
er_players["n_pass_rush_plays"] = er_players["n_pass_rush_plays"].fillna(0).astype(int)
er_players = er_players.sort_values("nfl_id").reset_index(drop=True)

# ---------------------------------------------------------------- game tracking
keys = plays[["game_id", "play_id", "nfl_id"]]
key_index = pd.MultiIndex.from_frame(keys)
frames = []
for season in (2023, 2024, 2025):
    path = DATA / f"game_tracking_{season}.csv"
    for chunk in pd.read_csv(path, chunksize=CHUNK):
        chunk = chunk[chunk["nfl_id"].isin(edge_ids)]
        idx = pd.MultiIndex.from_frame(chunk[["game_id", "play_id", "nfl_id"]])
        frames.append(chunk[idx.isin(key_index)])
    print(f"read {path.name}")
trk = pd.concat(frames, ignore_index=True)
trk["time"] = pd.to_datetime(trk["time"])
trk = trk.sort_values(["game_id", "play_id", "nfl_id", "time"]).reset_index(drop=True)

grp = ["game_id", "play_id", "nfl_id"]
trk["frame_id"] = trk.groupby(grp).cumcount() + 1
snap_time = (
    trk[trk["event"] == "ball_snap"].groupby(grp)["time"].min().rename("snap_time")
)
trk = trk.join(snap_time, on=grp)
trk["time_since_snap"] = (
    (trk["time"] - trk["snap_time"]).dt.total_seconds().round(1)
)
trk["frames_since_snap"] = np.round(trk["time_since_snap"] * 10).astype("Int64")
trk = trk.drop(columns="snap_time")

# standardize so offense always moves toward increasing x (left->right)
direction = plays.drop_duplicates(["game_id", "play_id"]).set_index(
    ["game_id", "play_id"]
)["play_direction"]
trk = trk.join(direction, on=["game_id", "play_id"])
flip = trk["play_direction"] == "left"
trk["x_std"] = np.where(flip, 120 - trk["x"], trk["x"])
trk["y_std"] = np.where(flip, 160 / 3 - trk["y"], trk["y"])
trk["o_std"] = np.where(flip, (trk["o"] + 180) % 360, trk["o"])
trk["dir_std"] = np.where(flip, (trk["dir"] + 180) % 360, trk["dir"])

# flag plays in player_play that have tracking with a snap event
has_trk = trk.loc[trk["event"] == "ball_snap", grp].drop_duplicates()
has_trk["has_tracking"] = True
plays = plays.merge(has_trk, on=grp, how="left")
plays["has_tracking"] = plays["has_tracking"].fillna(False).astype(bool)

# ---------------------------------------------------------------- combine tracking
ct = pd.read_csv(DATA / "combine_tracking.csv")
ct = ct[ct["drill_type"].isin(COMBINE_DRILL_TYPES)]
er_events = ct.loc[ct["nfl_id"].isin(edge_ids), "event_id"].unique()
# keep the player's rows plus the BALL rows recorded during the same drill rep
ct = ct[ct["event_id"].isin(er_events) & (ct["nfl_id"].isin(edge_ids) | (ct["entity_type"] == "BALL"))]
ct = ct.sort_values(["nfl_id", "drill_name", "attempt", "time"]).reset_index(drop=True)

# ---------------------------------------------------------------- write
er_players.to_csv(OUT / "er_players.csv", index=False)
plays.to_csv(OUT / "er_plays.csv", index=False)
trk.to_csv(OUT / "er_game_tracking.csv", index=False)
ct.to_csv(OUT / "er_combine_tracking.csv", index=False)

print(f"edge rushers:          {len(er_players)}")
print(f"  with combine results {er_players['combine_position'].notna().sum()}")
print(f"  with >=1 play        {(er_players['n_pass_rush_plays'] > 0).sum()}")
print(f"pass-rush plays:       {len(plays)}  (with tracking: {plays['has_tracking'].sum()})")
print(f"game tracking frames:  {len(trk)}")
print(f"combine tracking rows: {len(ct)}  players: {ct['nfl_id'].nunique()}")

