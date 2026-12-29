"""
build_dashboard.py

Turns the simulator's output files into one self-contained web page:
    site/index.html

Reads (same folder; optional files are skipped if missing):
    weekly_matchup_v1_8_team_summary.csv
    weekly_matchup_v1_8_matchup_win_probabilities.csv
    weekly_matchup_v1_8_player_summary.csv
    weekly_matchup_v1_8_run_meta.json
    weekly_matchup_v1_8_player_day_projections.csv
    weekly_matchup_v1_8_team_day_projections.csv
    weekly_matchup_v1_8_free_agents.csv
    weekly_matchup_v1_8_pickup_plan.csv
    weekly_matchup_v1_8_pickup_advice.csv
    fantasy_matchups.csv                                  (standings, managers)
    league_team_days.csv, league_daily_starts.csv         (PPP table, records)

Run after weekly_matchup_simulator_v3_2.py. Open site/index.html to preview.
"""

from __future__ import annotations

import json
from collections import defaultdict
import math

import numpy as np
import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
TAG = "v1_8"
SITE_DIR = os.path.join(BASE, "site")
LEAGUE_TITLE = "League forecast"
TOP_PLAYERS = 30
TOP_FREE_AGENTS = 40
MIN_STARTS_PPP_WEEK = 15     # a week needs this many starts to count for PPP records

# League history (History tab). Spreadsheet name -> the first name ESPN shows now, where
# they differ, so a manager's seasons join up. Names not listed are matched as they are.
NAME_ALIASES = {"Hammer": "Hamish"}
# This season's ESPN team number -> the name that manager has in the spreadsheets. Team
# numbers never change, so this keeps working when someone renames their team. (A team's
# number is the "teamId=" in its ESPN URL.)
TEAM_HISTORY_IDS = {
    1: "Gus",        # Gustavo Giants
    11: "Trent",     # PBNOJ
    14: "Burzomi",   # Daniel (Daniel's Dangerous Team / Flagg favorites)
    5: "Hamish",     # YOUNG ANTS / EDGING YOUNG ANTS
    12: "Jay",       # trembanyama
    13: "Levi",      # spida man
    7: "Kaden",      # The new look Framptons / Shai Hulud
    9: "Tom",        # Bez Mbengers and Mash / Pope Perkins
    4: "Taeven",     # Souv's malakas
    8: "Will",       # Da Champ
    3: "Jackson",    # The Big KAT-astrophy
    6: "Ryder",      # Scoot N Shoot
}

# Mid-season takeovers: (season, first week, last week, name in the spreadsheet, who it was).
# Jay took over Smit's team in 2025-26 at 5-4, so weeks 1-9 were Smit's.
MANAGER_CHANGES = [("2025-26", 1, 9, "Jay", "Smit")]
CURRENT_SEASON_LABEL = "2026-27"
LEAGUE_HISTORY_FILE = "league_history_2024_2026.csv"   # 2023-24 left out: 10-team league
NBA_RECORDS_FILE = "nba_records.json"
DAY_FULL = {"Mon": "Monday", "Tue": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday",
            "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday"}
# Days of a long matchup's second week are "Mon2" ... "Sun2" (matchup_calendar.py); show them plainly.
DAY_FULL.update({f"{k}{w}": v for w in (2, 3) for k, v in list(DAY_FULL.items())})


def _p(name):
    return os.path.join(BASE, f"weekly_matchup_{TAG}_{name}")


def _read(path):
    try:
        return pd.read_csv(path, dtype={"player_id": str}) if os.path.exists(path) else pd.DataFrame()
    except pd.errors.EmptyDataError:   # e.g. no days left to simulate once the week is final
        return pd.DataFrame()


def _num(v, nd=1):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, nd)


def _str(v):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip()


def league_stats(standings_src: pd.DataFrame) -> dict:
    """PPP table (this week, last 3 weeks, season) and league records from finished days."""
    td = _read(os.path.join(BASE, "league_team_days.csv"))
    ds = _read(os.path.join(BASE, "league_daily_starts.csv"))
    if td.empty or standings_src.empty:
        return {"ppp": [], "records": [], "topGames": [], "weeksDone": 0}
    info = standings_src.drop_duplicates("fantasy_team_id").set_index("fantasy_team_id")
    name = {k: _str(v) for k, v in info["fantasy_team"].items()}
    mgr = {k: _str(v) for k, v in info["manager"].items()} if "manager" in info.columns else {}
    cur = int(standings_src["matchup_period"].iloc[0])
    td["starts"] = pd.to_numeric(td["starts"], errors="coerce").fillna(0)

    def ppp(frame):
        st = frame["starts"].sum()
        return (float(frame["espn_points"].sum() / st), int(st)) if st > 0 else (None, int(st))

    # PPP +/-: a team's PPP minus the whole league's PPP in the same weeks (0 = league average).
    # Over several weeks each week's league PPP is weighted by the team's own starts that week,
    # so a low-scoring week for everyone doesn't count against anyone.
    by_wk = td.groupby("matchup_period")[["espn_points", "starts"]].sum()
    league_wk = (by_wk["espn_points"] / by_wk["starts"].where(by_wk["starts"] > 0)).to_dict()

    def rel(frame):
        wk = frame.groupby("matchup_period")[["espn_points", "starts"]].sum()
        st = wk["starts"].sum()
        expected = sum(n * league_wk.get(mp, float("nan")) for mp, n in wk["starts"].items() if n > 0)
        return (float((wk["espn_points"].sum() - expected) / st)
                if st > 0 and expected == expected else None)

    # Players +/-: a team's starts minus the average team's starts in the same weeks.
    n_teams = max(td["fantasy_team_id"].nunique(), 1)
    avg_starts_wk = (by_wk["starts"] / n_teams).to_dict()

    def starts_pm(frame, weeks):
        st = frame["starts"].sum()
        return round(float(st - sum(avg_starts_wk.get(mp, 0.0) for mp in weeks)), 1)

    rows = []
    for tid, g in td.groupby("fantasy_team_id"):
        tw, tw_st = ppp(g[g["matchup_period"] == cur])
        lw, lw_st = ppp(g[g["matchup_period"] == cur - 1])
        # Before this week's first game, "last 3 weeks" means the 3 finished weeks before it.
        l3_end = cur if tw_st > 0 else cur - 1
        l3, l3_st = ppp(g[g["matchup_period"].between(l3_end - 2, l3_end)])
        se, se_st = ppp(g)
        rows.append({"team": name.get(tid, str(tid)), "manager": mgr.get(tid, ""),
                     "week": _num(tw), "weekStarts": tw_st, "lastWeek": _num(lw), "lastWeekStarts": lw_st,
                     "last3": _num(l3), "last3Starts": l3_st,
                     "season": _num(se), "seasonStarts": se_st,
                     "weekRel": _num(rel(g[g["matchup_period"] == cur]), 1),
                     "lastWeekRel": _num(rel(g[g["matchup_period"] == cur - 1]), 1),
                     "last3Rel": _num(rel(g[g["matchup_period"].between(l3_end - 2, l3_end)]), 1),
                     "seasonRel": _num(rel(g), 1),
                     "weekStartsRel": starts_pm(g[g["matchup_period"] == cur], [cur]),
                     "lastWeekStartsRel": starts_pm(g[g["matchup_period"] == cur - 1], [cur - 1]),
                     "last3StartsRel": starts_pm(g[g["matchup_period"].between(l3_end - 2, l3_end)],
                                                 range(l3_end - 2, l3_end + 1)),
                     "seasonStartsRel": starts_pm(g, [mp for mp in by_wk.index if mp <= cur])})

    who = lambda tid: {"team": name.get(tid, str(tid)), "manager": mgr.get(tid, "")}
    records = []
    played_days = td[td["starts"] > 0]
    if len(played_days):
        hi = played_days.loc[played_days["espn_points"].idxmax()]
        lo = played_days.loc[played_days["espn_points"].idxmin()]
        records.append({"label": "Highest team day", "value": _num(hi["espn_points"]), "unit": "points",
                        **who(hi["fantasy_team_id"]), "when": _str(hi["date"])})
        records.append({"label": "Lowest team day", "value": _num(lo["espn_points"]), "unit": "points",
                        **who(lo["fantasy_team_id"]), "when": _str(lo["date"]),
                        "note": "Days with at least one player in the lineup"})
    weeks = (td[td["matchup_period"] < cur].groupby(["fantasy_team_id", "matchup_period"])
             .agg(points=("espn_points", "sum"), starts=("starts", "sum")).reset_index())
    if len(weeks):
        hi, lo = weeks.loc[weeks["points"].idxmax()], weeks.loc[weeks["points"].idxmin()]
        records.append({"label": "Highest team week", "value": _num(hi["points"]), "unit": "points",
                        **who(hi["fantasy_team_id"]), "when": f"Week {int(hi['matchup_period'])}"})
        records.append({"label": "Lowest team week", "value": _num(lo["points"]), "unit": "points",
                        **who(lo["fantasy_team_id"]), "when": f"Week {int(lo['matchup_period'])}"})
        wp = weeks[weeks["starts"] >= MIN_STARTS_PPP_WEEK].copy()
        if len(wp):
            wp["ppp"] = wp["points"] / wp["starts"]
            hi, lo = wp.loc[wp["ppp"].idxmax()], wp.loc[wp["ppp"].idxmin()]
            records.append({"label": "Best PPP week", "value": _num(hi["ppp"]), "unit": "PPP",
                            **who(hi["fantasy_team_id"]), "when": f"Week {int(hi['matchup_period'])}, {int(hi['starts'])} starts"})
            records.append({"label": "Worst PPP week", "value": _num(lo["ppp"]), "unit": "PPP",
                            **who(lo["fantasy_team_id"]), "when": f"Week {int(lo['matchup_period'])}, {int(lo['starts'])} starts"})
    top_games = []
    if len(ds):
        ds["played"] = ds["played"].astype(str).str.upper().isin({"TRUE", "1"})
        g = ds[ds["played"]].sort_values("points", ascending=False).head(10)
        for _, r in g.iterrows():
            top_games.append({"player": _str(r["player_name"]), "points": _num(r["points"]),
                              **who(r["fantasy_team_id"]), "when": _str(r.get("date"))})
        if top_games:
            t = top_games[0]
            records.insert(0, {"label": "Highest single game", "value": t["points"], "unit": "points",
                               "team": t["team"], "manager": t["manager"], "player": t["player"], "when": t["when"]})
    return {"ppp": rows, "records": records, "topGames": top_games,
            "weeksDone": int(weeks["matchup_period"].nunique()) if len(weeks) else 0, "currentWeek": cur}


def history_payload(fm: pd.DataFrame) -> dict:
    """NBA fantasy records since 2023-24 and the league's results since 2023-24 (spreadsheets + ESPN)."""
    out = {"nba": None, "league": None}
    try:
        with open(os.path.join(BASE, NBA_RECORDS_FILE), encoding="utf-8") as fh:
            out["nba"] = json.load(fh)
    except (OSError, ValueError):
        pass

    hist = _read(os.path.join(BASE, LEAGUE_HISTORY_FILE))
    alias = lambda n: NAME_ALIASES.get(_str(n), _str(n))
    def who(season, week, n):
        n = alias(n)
        for s_, w1, w2, was, real in MANAGER_CHANGES:
            if season == s_ and w1 <= week <= w2 and n == was:
                return real
        return n
    rows = []
    for r in hist.to_dict("records"):
        rows.append({"season": r["season"], "week": int(r["week"]),
                     "manager": who(r["season"], int(r["week"]), r["manager"]),
                     "opponent": who(r["season"], int(r["week"]), r["opponent"]), "points": float(r["points"]), "opp": float(r["opp_points"]),
                     "starts": float(r["starts"]) if pd.notna(r["starts"]) else None,
                     "playoffs": str(r["playoffs"]).lower() == "true", "long": str(r["long_week"]).lower() == "true"})

    # This season, from ESPN: every finished week.
    td = _read(os.path.join(BASE, "league_team_days.csv"))
    sched = _read(os.path.join(BASE, "league_schedule.csv"))
    team_now = {}
    if len(fm) and len(td) and len(sched):
        info = fm.drop_duplicates("fantasy_team_id")
        mgr = {_str(int(float(t))): (_str(m) if "manager" in info.columns and _str(m) else _str(n))
               for t, m, n in zip(info["fantasy_team_id"], info.get("manager", info["fantasy_team"]), info["fantasy_team"])}
        tname = {_str(int(float(t))): _str(n) for t, n in zip(info["fantasy_team_id"], info["fantasy_team"])}
        for t in list(mgr):
            key = TEAM_HISTORY_IDS.get(int(t)) if t.isdigit() else None
            if key:
                mgr[t] = key
        for t, m in mgr.items():
            team_now[alias(m)] = tname.get(t, "")
        mgr_by_tid = {t: alias(m) for t, m in mgr.items()}
        cur = int(fm["matchup_period"].iloc[0])
        try:
            n_days = len(json.loads(str(fm["scoring_period_ids"].iloc[0])))
        except (KeyError, ValueError, TypeError):
            n_days = 7
        done = int(fm["first_sim_day_index"].iloc[0]) >= n_days
        td["tid"] = td["fantasy_team_id"].map(lambda v: _str(int(float(v))))
        td["starts"] = pd.to_numeric(td["starts"], errors="coerce").fillna(0)
        wk = td.groupby(["matchup_period", "tid"]).agg(points=("espn_points", "sum"), starts=("starts", "sum"))
        reg_weeks = int(sched.loc[sched["playoff_tier"].isna() | (sched["playoff_tier"].astype(str) == "NONE"),
                                  "matchup_period"].max() or 0)
        for m in sched.to_dict("records"):
            mp = int(m["matchup_period"])
            if not (mp < cur or (mp == cur and done)) or pd.isna(m["home_id"]) or pd.isna(m["away_id"]):
                continue
            h, a = _str(int(float(m["home_id"]))), _str(int(float(m["away_id"])))
            if (mp, h) not in wk.index or (mp, a) not in wk.index:
                continue
            for me, op in ((h, a), (a, h)):
                rows.append({"season": CURRENT_SEASON_LABEL, "week": mp, "manager": alias(mgr.get(me, me)),
                             "opponent": alias(mgr.get(op, op)), "points": float(wk.loc[(mp, me), "points"]),
                             "opp": float(wk.loc[(mp, op), "points"]), "starts": float(wk.loc[(mp, me), "starts"]),
                             "playoffs": bool(reg_weeks and mp > reg_weeks), "long": False})
    if not rows:
        return out
    # Monday forecast vs the real weekly total (this season, from the self-test's snapshots).
    vs_forecast = []
    try:
        snaps = _read(os.path.join(BASE, "history", "team_snapshots.csv"))
        if len(snaps) and len(td) and len(fm):
            snaps = snaps[pd.to_numeric(snaps["snap_day"], errors="coerce") == 0]
            for r in snaps.to_dict("records"):
                mp, t = int(r["matchup_period"]), _str(int(float(r["team_id"])))
                if not (mp < cur or (mp == cur and done)) or (mp, t) not in wk.index:
                    continue
                vs_forecast.append({"manager": mgr_by_tid.get(t, t), "week": mp,
                                    "forecast": float(r["final_mean"]), "actual": float(wk.loc[(mp, t), "points"])})
    except Exception as exc:          # the History tab must never fail because of this
        print("Forecast comparison skipped:", exc)
    w = pd.DataFrame(rows)
    w["result"] = np.where(w["points"] > w["opp"], "W", np.where(w["points"] < w["opp"], "L", "T"))
    w["ppp"] = w["points"] / w["starts"].where(w["starts"] > 0)
    w["margin"] = w["points"] - w["opp"]
    reg = w[~w["playoffs"]]
    # Week lengths vary (short NBA Cup weeks, long All-Star weeks). Score records only use
    # weeks of roughly normal length: 80-115% of the season's typical starts per team.
    wk_avg = w.groupby(["season", "week"])["starts"].transform("mean")
    typical = w.groupby(["season", "week"])["starts"].mean().groupby(level=0).median()
    ratio = wk_avg / w["season"].map(typical)
    normal = w[ratio.between(0.80, 1.15)]

    def team_rows(frame):
        res = []
        for m, g in frame.groupby("manager"):
            W, L, T = (g["result"] == "W").sum(), (g["result"] == "L").sum(), (g["result"] == "T").sum()
            st = g["starts"].sum()
            res.append({"manager": m, "team": team_now.get(m, ""), "seasons": int(g["season"].nunique()),
                        "w": int(W), "l": int(L), "t": int(T), "pct": _num((W + 0.5 * T) / max(len(g), 1), 3),
                        "pf": _num(g["points"].sum(), 0), "avg": _num(g["points"].mean(), 1),
                        "ppp": _num(g["points"].sum() / st if st else None, 2)})
        return sorted(res, key=lambda r: (-(r["pct"] or 0), -(r["pf"] or 0)))

    def rec(label, r, value, unit, note=None):
        return {"label": label, "value": _num(value, 2 if unit == "PPP" else 1), "unit": unit, "manager": r["manager"],
                "team": team_now.get(r["manager"], ""), "opponent": r["opponent"],
                "when": f"{r['season']}, week {int(r['week'])}" + (" (playoffs)" if r["playoffs"] else ""),
                "note": note}

    records = []
    if len(normal):
        hw = normal.loc[normal["points"].idxmax()]
        records.append(rec("Highest week", hw, hw["points"], "points", f"vs {hw['opponent']}, normal-length week"))
        big = w.loc[w["points"].idxmax()]
        if big.name not in normal.index:
            records.append(rec("Highest week (any length)", big, big["points"], "points",
                               f"vs {big['opponent']}, {'long' if ratio[big.name] > 1 else 'short'} week of {int(big['starts'])} starts"))
        records.append(rec("Lowest week", normal.loc[normal["points"].idxmin()], normal["points"].min(), "points"))
    pw = w[w["starts"] >= 20]
    if len(pw):
        records.append(rec("Best PPP week", pw.loc[pw["ppp"].idxmax()], pw["ppp"].max(), "PPP"))
        records.append(rec("Worst PPP week", pw.loc[pw["ppp"].idxmin()], pw["ppp"].min(), "PPP"))
    wins = normal[normal["margin"] > 0]
    if len(wins):
        b = wins.loc[wins["margin"].idxmax()]
        records.append(rec("Biggest win", b, b["margin"], "points", f"{_num(b['points'],0):,.0f} to {_num(b['opp'],0):,.0f} vs {b['opponent']}"))
        c = wins.loc[wins["margin"].idxmin()]
        records.append(rec("Closest win", c, c["margin"], "points", f"{_num(c['points'],0):,.0f} to {_num(c['opp'],0):,.0f} vs {c['opponent']}"))
    if len(normal):
        both = normal.assign(total=normal["points"] + normal["opp"])
        t = both.loc[both["total"].idxmax()]
        records.append(rec("Highest-scoring matchup", t, t["total"], "points", f"{t['manager']} {_num(t['points'],0):,.0f}, {t['opponent']} {_num(t['opp'],0):,.0f}"))

    w["length"] = np.where(ratio > 1.15, "Long week", np.where(ratio < 0.80, "Short week", ""))
    top_weeks = [{"manager": r["manager"], "team": team_now.get(r["manager"], ""), "points": _num(r["points"], 1),
                  "season": r["season"], "week": int(r["week"]), "opponent": r["opponent"], "won": r["result"] == "W",
                  "ppp": _num(r["ppp"], 2), "playoffs": bool(r["playoffs"]), "length": r["length"],
                  "starts": _num(r["starts"], 0)}
                 for r in w.sort_values("points", ascending=False).head(15).to_dict("records")]

    seasons = {}
    for sn, g in reg.groupby("season"):
        rows_s = team_rows(g)
        for i, r in enumerate(rows_s, 1):
            r["rank"] = i
        seasons[sn] = {"rows": rows_s, "weeks": int(g["week"].nunique())}

    h2h = {}
    for (m, o), g in w.groupby(["manager", "opponent"]):
        h2h.setdefault(m, {})[o] = [int((g["result"] == "W").sum()), int((g["result"] == "L").sum()),
                                    int((g["result"] == "T").sum())]
    out["luck"] = luck_from_weeks(reg, team_now, vs_forecast)
    out["league"] = {
        "allTime": team_rows(reg), "records": records, "topWeeks": top_weeks,
        "seasons": dict(sorted(seasons.items(), reverse=True)), "h2h": h2h,
        "seasonList": sorted(w["season"].unique(), reverse=True),
        "current": sorted(team_now.keys()),
    }
    return out


def luck_from_weeks(reg: pd.DataFrame, team_now: dict, vs_forecast: list) -> dict:
    """
    Matchup luck, regular season only, from every week's scores (spreadsheets + this season).
        all-play     each week, the share of the other teams you outscored (ties count half);
                     summed over weeks it is your expected wins
        luck         actual wins minus expected wins
        opp vs avg   how much more (or less) than that week's league average your opponent scored
        unlucky loss a loss with one of the week's top 4 scores; lucky win, a win with a bottom-4 score
    """
    if reg.empty:
        return {}
    g = reg.copy()
    g["n"] = g.groupby(["season", "week"])["points"].transform("size")
    g["beat"] = g.groupby(["season", "week"])["points"].rank(method="average") - 1     # teams outscored (ties half)
    g["exp"] = g["beat"] / (g["n"] - 1).clip(lower=1)
    g["rank_desc"] = g.groupby(["season", "week"])["points"].rank(method="min", ascending=False)
    g["rank_asc"] = g.groupby(["season", "week"])["points"].rank(method="min", ascending=True)
    g["week_avg"] = g.groupby(["season", "week"])["points"].transform("mean")
    g["win"] = np.where(g["result"] == "W", 1.0, np.where(g["result"] == "T", 0.5, 0.0))
    g["unlucky"] = (g["result"] == "L") & (g["rank_desc"] <= 4)
    g["lucky"] = (g["result"] == "W") & (g["rank_asc"] <= 4)

    def table(frame):
        res = []
        for m, x in frame.groupby("manager"):
            n = len(x)
            res.append({"manager": m, "team": team_now.get(m, ""), "weeks": n,
                        "w": int((x["result"] == "W").sum()), "l": int((x["result"] == "L").sum()),
                        "t": int((x["result"] == "T").sum()),
                        "expW": _num(x["exp"].sum(), 1), "luck": _num(x["win"].sum() - x["exp"].sum(), 1),
                        "allPlay": _num(x["exp"].mean(), 3),
                        "oppVsAvg": _num((x["opp"] - x["week_avg"]).mean(), 1),
                        "unlucky": int(x["unlucky"].sum()), "lucky": int(x["lucky"].sum())})
        return sorted(res, key=lambda r: -(r["luck"] or 0))

    seasons = {"All seasons": table(g)}
    for sn in sorted(g["season"].unique(), reverse=True):
        seasons[sn] = table(g[g["season"] == sn])

    def weeks(frame):
        return [{"manager": r["manager"], "opponent": r["opponent"], "season": r["season"], "week": int(r["week"]),
                 "points": _num(r["points"], 0), "opp": _num(r["opp"], 0), "rank": int(r["rank_desc"]), "n": int(r["n"])}
                for r in frame.to_dict("records")]
    # Ranked by where the score finished that week (not raw points, which long weeks inflate),
    # then by how far it was from the week's average.
    g["vs_avg"] = g["points"] - g["week_avg"]
    worst = weeks(g[g["result"] == "L"].sort_values(["rank_desc", "vs_avg"], ascending=[True, False]).head(8))
    best = weeks(g[g["result"] == "W"].sort_values(["rank_asc", "vs_avg"], ascending=[True, True]).head(8))

    fc = []
    if vs_forecast:
        f = pd.DataFrame(vs_forecast)
        f["diff"] = f["actual"] - f["forecast"]
        for m, x in f.groupby("manager"):
            fc.append({"manager": m, "team": team_now.get(m, ""), "weeks": int(len(x)),
                       "avg": _num(x["diff"].mean(), 0), "best": _num(x["diff"].max(), 0), "worst": _num(x["diff"].min(), 0)})
        fc.sort(key=lambda r: -(r["avg"] or 0))
    return {"seasons": seasons, "seasonList": list(seasons), "unluckyLosses": worst, "luckyWins": best,
            "vsForecast": fc}


def injury_payload(standings_src: pd.DataFrame) -> dict:
    """
    Points lost to injuries this season, from every team's full roster each finished day
    (league_daily_rosters.csv, written by fetch_espn_matchups.py).

    A rostered player (bench and IR included) "missed" a game when his NBA team played that day
    and he didn't. The game counts only if he was one of his fantasy team's 10 best players by
    average that day (so he'd normally have been in the lineup), and it is valued at his average
    fantasy points per game this season (last season's for a player who hasn't played yet).
    That covers every absence (injury, illness, rest or suspension), not only listed injuries.
    """
    ros = _read(os.path.join(BASE, "league_daily_rosters.csv"))
    box = _read(os.path.join(BASE, "player_game_history_2027_current.csv"))
    if ros.empty or box.empty or standings_src.empty:
        return {}
    info = standings_src.drop_duplicates("fantasy_team_id")
    name = {_str(int(float(t))): _str(n) for t, n in zip(info["fantasy_team_id"], info["fantasy_team"])}
    mgr = ({_str(int(float(t))): _str(m) for t, m in zip(info["fantasy_team_id"], info["manager"])}
           if "manager" in info.columns else {})
    for t in list(name):          # same names as the History tab (one name per manager across seasons)
        if t.isdigit() and int(t) in TEAM_HISTORY_IDS:
            mgr[t] = NAME_ALIASES.get(TEAM_HISTORY_IDS[int(t)], TEAM_HISTORY_IDS[int(t)])
    cur = int(standings_src["matchup_period"].iloc[0])

    box["player_id"] = box["player_id"].map(lambda v: _str(int(float(v))) if pd.notna(v) else "")
    ros["player_id"] = ros["player_id"].map(lambda v: _str(int(float(v))) if pd.notna(v) else "")
    ros["played"] = ros["played"].astype(str).str.lower().isin(["true", "1"])

    # The box-score file dates each game in UTC; the rosters use US Eastern dates. An evening
    # game (most of them, after daylight saving ends) is a day later in UTC. Each game's Eastern
    # date is found by matching its players' fantasy points with the daily rosters (the UTC date
    # or the day before); a game with no match keeps no date and counts nothing.
    pts = {(p, str(d)): float(v) for p, d, v, pl in
           zip(ros["player_id"], ros["date"], pd.to_numeric(ros["points"], errors="coerce"), ros["played"]) if pl}
    game_date = {}
    for gid, g in box.groupby("game_id"):
        utc = pd.to_datetime(str(g["date"].iloc[0]), errors="coerce")
        if pd.isna(utc):
            continue
        votes = {}
        for cand in (str((utc - pd.Timedelta(days=1)).date()), str(utc.date())):
            votes[cand] = sum(1 for p, v in zip(g["player_id"], g["fantasy_points"])
                              if (p, cand) in pts and abs(pts[(p, cand)] - float(v)) <= 1.0)
        best = max(votes, key=votes.get)
        if votes[best] > 0:
            game_date[gid] = best
    box["et_date"] = box["game_id"].map(game_date)
    team_played = set(zip(box["nba_team"].astype(str), box["et_date"].astype(str)))
    avg = box.groupby("player_id")["fantasy_points"].mean().to_dict()
    gp = box.groupby("player_id").size().to_dict()
    # Last season's average (by name) for players with no games yet this season.
    last = {}
    try:
        h = pd.read_csv(os.path.join(BASE, "nba_fantasy_history_2023_2026.csv.gz"),
                        usecols=["season", "playoffs", "player", "fp_now"])
        h = h[(h["season"] == "2025-26") & ~h["playoffs"].astype(str).str.lower().isin(["true", "1"])]
        last = h.groupby(h["player"].str.lower())["fp_now"].mean().to_dict()
    except Exception:
        pass

    ros["tid"] = ros["fantasy_team_id"].map(lambda v: _str(int(float(v))))
    ros["date"] = ros["date"].astype(str)

    # Dropped while injured: a player who leaves a roster and misses his NBA team's next game
    # stays charged to the team that dropped him until he plays again, another team picks him
    # up, or the season's finished days run out (season-ending injuries keep counting).
    played_dates = defaultdict(set)
    for p, d in zip(box["player_id"], box["et_date"]):
        if isinstance(d, str):
            played_dates[p].add(d)
    team_dates = defaultdict(list)
    for t, d in sorted(team_played, key=lambda x: str(x[1])):
        if isinstance(d, str) and d and d != "nan":
            team_dates[t].append(d)
    all_days = sorted(ros["date"].unique())
    on_roster = set(zip(ros["player_id"], ros["date"]))
    mp_of = dict(zip(ros["date"], ros["matchup_period"]))
    phantom = []
    for (pid, tid), g in ros.sort_values("date").groupby(["player_id", "tid"]):
        last_day = g["date"].iloc[-1]
        if last_day == all_days[-1]:
            continue                                    # still on that roster
        nba = str(g["nba_team"].iloc[-1])
        later = [d for d in team_dates.get(nba, []) if d > last_day]
        if not later or later[0] in played_dates[pid]:
            continue                                    # healthy drop: played the next game
        for d in later:
            if d in played_dates[pid] or (pid, d) in on_roster:
                break                                   # back playing, or another team has him
            phantom.append({"player_id": pid, "player_name": g["player_name"].iloc[-1], "tid": tid,
                            "fantasy_team_id": g["fantasy_team_id"].iloc[-1], "nba_team": nba, "date": d,
                            "matchup_period": mp_of.get(d), "played": False, "points": 0.0,
                            "lineup_slot_id": None, "dropped": True})
    if phantom:
        ros = pd.concat([ros.assign(dropped=False), pd.DataFrame(phantom)], ignore_index=True)
    else:
        ros["dropped"] = False

    # Value per game: this season's average, blended with last season's while he has few
    # games (8 games' weight on last season), so a player hurt early isn't valued on 2-3 games.
    def value(p, n):
        this, k = avg.get(p), gp.get(p, 0)
        prev = last.get(str(n).lower())
        if prev is None or prev != prev:
            return this
        if this is None or k == 0:
            return prev
        return (k * this + 8 * prev) / (k + 8)
    ros["value"] = [value(p, n) for p, n in zip(ros["player_id"], ros["player_name"])]
    ros["value"] = pd.to_numeric(ros["value"], errors="coerce")
    ros["rank"] = ros.groupby(["tid", "date"])["value"].rank(method="first", ascending=False)
    ros["team_game"] = [(t, str(d)) in team_played for t, d in zip(ros["nba_team"].astype(str), ros["date"])]
    ros["played"] = ros["played"].astype(bool)
    # "Would have started": one of the team's 10 best by average that day, or a player that team
    # actually started on at least half the days he played for them.
    slot = pd.to_numeric(ros["lineup_slot_id"], errors="coerce")
    ros["active"] = ros["played"] & slot.notna() & ~slot.isin([12, 13])
    pl = ros[ros["played"]].groupby(["player_id", "tid"])["active"].mean()
    ros["start_rate"] = [pl.get((p, t), 0.0) for p, t in zip(ros["player_id"], ros["tid"])]
    miss = ros[ros["team_game"] & ~ros["played"] & ((ros["rank"] <= 10) | (ros["start_rate"] >= 0.5))
               & ros["value"].notna()].copy()

    # Team totals are net of a replacement, the same for every missed game whatever slot he was
    # in (bench, active or IR is the manager's choice, not part of the cost): his average minus
    # the replacement level, the average points per start by players a team started from
    # outside its 10 best that day (streamers and fill-ins) this season.
    # The "costliest absences" list uses the pure points lost (his full average per game).
    real = ros[~ros["dropped"].astype(bool)]
    fill = real[real["active"] & (real["rank"] > 10)]
    repl = float(pd.to_numeric(fill["points"], errors="coerce").mean()) if len(fill) else 24.0
    miss["full_value"] = miss["value"]
    miss["value"] = (miss["value"] - repl).clip(lower=0)
    miss["matchup_period"] = pd.to_numeric(miss["matchup_period"], errors="coerce")

    teams = []
    for tid, n in name.items():
        x = miss[miss["tid"] == tid]
        wk = x[x["matchup_period"] == cur]
        by_p = (x.groupby("player_name").agg(lost=("value", "sum"), games=("value", "size"), dropped=("dropped", "any"))
                .sort_values("lost", ascending=False).head(4))
        teams.append({"team": n, "manager": mgr.get(tid, ""), "season": _num(x["value"].sum(), 0),
                      "week": _num(wk["value"].sum(), 0), "games": int(len(x)), "weekGames": int(len(wk)),
                      "players": [{"name": _str(p), "lost": _num(r["lost"], 0), "games": int(r["games"]),
                                   "dropped": bool(r["dropped"])} for p, r in by_p.iterrows()]})
    teams.sort(key=lambda r: -(r["season"] or 0))
    top = (miss.groupby(["player_name", "tid"]).agg(lost=("full_value", "sum"), games=("value", "size"), avg=("full_value", "mean"),
                                                    dropped=("dropped", "any"))
           .sort_values("lost", ascending=False).head(12).reset_index())
    players = [{"name": _str(r["player_name"]), "team": name.get(r["tid"], ""), "lost": _num(r["lost"], 0),
                "games": int(r["games"]), "avg": _num(r["avg"], 1), "dropped": bool(r["dropped"])} for _, r in top.iterrows()]
    days = int(ros["date"].nunique())
    print(f"Injury losses: {len(game_date)} of {box['game_id'].nunique()} games dated, "
          f"{len(miss)} missed player-games counted over {days} days (replacement level {repl:.1f})")
    return {"teams": teams, "players": players, "days": days, "week": cur, "replacement": _num(repl, 1)}


def season_payload(managers: dict) -> dict:
    sf = _read(os.path.join(BASE, "season_forecast.csv"))
    meta = {}
    try:
        with open(os.path.join(BASE, "season_meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        pass
    if not len(sf):
        return {"meta": meta, "teams": [], "weeks": {}}
    n = int(meta.get("teams") or len(sf))
    teams = []
    for _, r in sf.iterrows():
        name = _str(r["fantasy_team"])
        teams.append({
            "name": name, "manager": managers.get(name, ""),
            "w": int(r["wins"]), "l": int(r["losses"]), "t": int(r["ties"]), "pf": _num(r["points_for"]),
            "pw": _num(r["proj_wins"], 1), "pl": _num(r["proj_losses"], 1), "pt": _num(r["proj_ties"], 1),
            "wlo": _num(r["wins_p10"], 0), "whi": _num(r["wins_p90"], 0), "ppf": _num(r["proj_points_for"], 0),
            "playoff": _num(r["playoff_prob"], 4), "bye": _num(r.get("bye_prob"), 4),
            "final": _num(r["final_prob"], 4), "title": _num(r["title_prob"], 4),
            "first": _num(r["first_place_prob"], 4), "last": _num(r["last_place_prob"], 4),
            "finish": _num(r["mean_finish"], 2),
            "seeds": [_num(r.get(f"seed_{k}"), 4) for k in range(1, n + 1)],
            "perWeek": _num(r.get("future_mean_per_week"), 0),
        })
    weeks = {}
    sw = _read(os.path.join(BASE, "season_weeks.csv"))
    for _, r in sw.iterrows():
        weeks.setdefault(_str(r["fantasy_team"]), []).append({
            "mp": int(r["matchup_period"]), "start": _str(r["start"]), "end": _str(r["end"]),
            "opp": _str(r["opponent"]), "mean": _num(r["mean"], 0), "oppMean": _num(r["opponent_mean"], 0),
            "win": _num(r["win_prob"], 4)})
    return {"meta": meta, "teams": teams, "weeks": weeks, "titleRuns": title_runs_payload(teams)}


def title_runs_payload(teams_rows: list) -> dict:
    """One randomly chosen title-winning season per team (season_forecast.py), every matchup."""
    try:
        with open(os.path.join(BASE, "season_title_runs.json"), encoding="utf-8") as fh:
            tr = json.load(fh)
    except (OSError, ValueError):
        return {}
    names = {k: _str(v) for k, v in (tr.get("teams") or {}).items()}
    short = {}
    for k in names:
        try:
            short[k] = TEAM_HISTORY_IDS.get(int(float(k)), names[k])
        except (TypeError, ValueError):
            short[k] = names[k]
    title = {t["name"]: t["title"] or 0 for t in teams_rows}
    runs = {}
    for k, r in (tr.get("runs") or {}).items():
        runs[k] = {"titles": r.get("title_runs"), "weeks": r.get("weeks") or [],
                   "standings": r.get("standings") or [], "playoffs": r.get("playoffs") or []}
    order = sorted(runs, key=lambda k: -title.get(names.get(k, ""), 0))
    return {"sims": tr.get("sims"), "names": names, "short": short, "order": order, "runs": runs}


def check_payload() -> dict:
    try:
        with open(os.path.join(BASE, "model_check_report.json"), encoding="utf-8") as fh:
            rep = json.load(fh)
    except (OSError, ValueError):
        return {}
    snaps = _read(os.path.join(BASE, "history", "team_snapshots.csv"))
    ps = _read(os.path.join(BASE, "history", "player_snapshots.csv"))
    rep["saved"] = {"team_forecasts": int(len(snaps)), "player_forecasts": int(len(ps)),
                    "weeks": int(snaps["matchup_period"].nunique()) if len(snaps) else 0}
    return rep


def daily_payload(teams: pd.DataFrame, tdays: pd.DataFrame, pdays: pd.DataFrame, meta: dict) -> dict:
    """
    Day-by-day path of each team's weekly total, for the matchup chart.
        finished days   ESPN's actual points (league_team_days.csv) and actual starts
        remaining days  the simulator's mean points per day (team_day_projections, pickups
                        included, so the path ends at the projected final) and the
                        expected number of rostered players who play
    The 80% band widens with the points still to come: at each day it is the weekly
    p10-p90 spread scaled by sqrt(projected points so far / projected points left at the
    start of the remaining days), so it ends exactly at the weekly 80% range.
    """
    week_dates = meta.get("week_dates") or {}
    if not week_dates or teams.empty:
        return {}
    days = list(week_dates)
    finished = set(meta.get("finished_days") or [])
    td = _read(os.path.join(BASE, "league_team_days.csv"))
    actual = {}
    if len(td):
        for _, r in td.iterrows():
            actual[(_str(int(float(r["fantasy_team_id"]))), _str(r["date"]))] = (
                float(r["espn_points"]), _num(r.get("starts"), 0))
    proj = {}
    if len(tdays):
        for _, r in tdays.iterrows():
            proj[(_str(int(float(r["fantasy_team_id"]))), _str(r["day"]))] = float(r["expected_fp"])
    playing = {}
    if len(pdays) and "play_prob" in pdays:
        ros = pdays[pdays["fantasy_status"] == "ROSTERED"].assign(
            fantasy_team=lambda f: f["fantasy_team"].astype(str).str.strip())
        playing = ros.groupby(["fantasy_team", "day"])["play_prob"].sum().to_dict()

    fin_today = today_final_points(pdays)
    out = {}
    for _, r in teams.iterrows():
        tid, name = _str(int(float(r["fantasy_team_id"]))), _str(r["fantasy_team"])
        to_date = float(r.get("actual_to_date") or 0.0)
        pts, kind, players = [], [], []
        for d in days:
            if d in finished:
                a = actual.get((tid, week_dates[d]))
                pts.append(a[0] if a else None)
                players.append(a[1] if a else None)
                kind.append("final")
            else:
                pts.append(proj.get((tid, d), 0.0))
                players.append(_num(playing.get((name, d), 0.0), 1))
                kind.append("proj")
        # Finished days missing from the day file: spread ESPN's total so the path still adds up.
        known = sum(p for p, k in zip(pts, kind) if k == "final" and p is not None)
        missing = [i for i, (p, k) in enumerate(zip(pts, kind)) if k == "final" and p is None]
        for i in missing:
            pts[i] = (to_date - known) / len(missing)
        mean, p10, p90 = float(r["mean"]), float(r["p10"]), float(r["p90"])
        # The path must land on the projected final. Finished days are scaled to ESPN's total
        # so far, and the remaining days to the rest of the projected final, which includes
        # the self-test's learned level correction (the daily file is before that correction).
        fin_sum = sum(p for p, k in zip(pts, kind) if k == "final")
        if fin_sum > 0 and abs(fin_sum - to_date) > 0.5:
            pts = [p * to_date / fin_sum if k == "final" else p for p, k in zip(pts, kind)]
        # Points from today's games that are already over are actual: never rescaled.
        fixed = [fin_today.get((name, d), 0.0) if k == "proj" else 0.0 for d, k in zip(days, kind)]
        raw_rest = sum(p - f for p, k, f in zip(pts, kind, fixed) if k == "proj")
        want_rest = mean - to_date - sum(fixed)
        if raw_rest > 0 and want_rest > 0:
            pts = [f + (p - f) * want_rest / raw_rest if k == "proj" else p
                   for p, k, f in zip(pts, kind, fixed)]
        cum, lo, hi, run = [], [], [], 0.0
        rest_total = sum(p for p, k in zip(pts, kind) if k == "proj")
        run_rest = 0.0
        for p, k in zip(pts, kind):
            run += p
            if k == "proj":
                run_rest += p
            f = math.sqrt(run_rest / rest_total) if rest_total > 0 else 0.0
            cum.append(round(run, 1))
            lo.append(round(run - (mean - p10) * f, 1))
            hi.append(round(run + (p90 - mean) * f, 1))
        out[name] = {"pts": [round(p, 1) for p in pts], "cum": cum, "lo": lo, "hi": hi, "players": players}
    return {"days": days, "dates": [week_dates[d] for d in days],
            "final": [d in finished for d in days], "teams": out}


def today_final_points(pdays: pd.DataFrame) -> dict:
    """{(team name, day): actual points already scored today by its starters whose games are over}."""
    if pdays is None or not len(pdays) or "final_actual" not in pdays.columns:
        return {}
    f = pdays[(pdays["fantasy_status"] == "ROSTERED")
              & pdays["final_actual"].astype(str).str.upper().isin(["TRUE", "1"])]
    if not len(f):
        return {}
    return (f.assign(fantasy_team=f["fantasy_team"].astype(str).str.strip())
            .groupby(["fantasy_team", "day"])["expected_fp_active"].sum().to_dict())


ESPN_SLOT = {0: "PG", 1: "SG", 2: "SF", 3: "PF", 4: "C", 5: "G", 6: "F", 11: "UTIL", 12: "BE", 13: "IR"}


def matchup_view_payload(players: pd.DataFrame, pdays: pd.DataFrame, tdays: pd.DataFrame,
                         teams: pd.DataFrame, meta: dict) -> dict:
    """
    The Matchup screen: every team's players, day by day.
        finished days   ESPN's lineup that day (slot) and the points each player scored
        remaining days  from the simulation: the FP each player is expected to score in his
                        team's active lineup (scaled like the chart, so a team's players add up
                        to its projected final), how often he is in the lineup, his FP if he
                        plays, his chance to play and his opponent
    """
    week_dates = meta.get("week_dates") or {}
    if not week_dates or teams.empty:
        return {}
    days = list(week_dates)
    finished = set(meta.get("finished_days") or [])
    tname = {_str(int(float(t))): _str(n) for t, n in zip(teams["fantasy_team_id"], teams["fantasy_team"])}

    # Scale per team: the simulation's raw rest-of-week -> the projected final (learned corrections).
    scale = {}
    fin_team = defaultdict(float)
    for (n, _d), v in today_final_points(pdays).items():
        fin_team[n] += v
    if len(tdays):
        raw = tdays.groupby(tdays["fantasy_team"].astype(str).str.strip())["expected_fp"].sum()
        for _, r in teams.iterrows():
            n = _str(r["fantasy_team"])
            want = float(r["mean"]) - float(r.get("actual_to_date") or 0.0) - fin_team[n]
            rest = raw[n] - fin_team[n] if n in raw.index else 0.0
            scale[n] = want / rest if rest > 0 and want > 0 else 1.0
    # Today's finished games: ESPN's actual points and slot (fetch_espn_matchups.py).
    fin_rows = {}
    tf = _read(os.path.join(BASE, "today_finals.csv"))
    if len(tf):
        for _, r in tf.iterrows():
            slot_id = int(float(r["lineup_slot_id"])) if pd.notna(r["lineup_slot_id"]) else None
            fin_rows[_str(r["player_id"])] = (float(r["points"]), str(r["played"]).lower() in ("true", "1"),
                                              ESPN_SLOT.get(slot_id, "UTIL"))

    out = {n: {} for n in tname.values()}

    def entry(team, pid, name="", nba="", pos="", status="", slot=""):
        e = out.setdefault(team, {}).setdefault(pid, {"id": pid, "name": name, "nba": nba, "pos": pos,
                                                       "status": status, "slot": slot, "d": [None] * len(days)})
        for k, v in (("name", name), ("nba", nba), ("pos", pos), ("status", status), ("slot", slot)):
            if v and not e[k]:
                e[k] = v
        return e

    # Current rosters.
    for _, r in players.iterrows():
        team = _str(r["fantasy_team"])
        entry(team, _str(r["player_id"]), _str(r["player_name"]), _str(r["nba_team"]), "",
              _str(r["injury_status"]), _str(r["lineup_slot"]))

    # Remaining days: simulation.
    if len(pdays):
        ros = pdays[pdays["fantasy_status"] == "ROSTERED"].copy()
        ros["fantasy_team"] = ros["fantasy_team"].astype(str).str.strip()
        has_start = "start_prob" in ros.columns
        for _, r in ros.iterrows():
            team, d = r["fantasy_team"], r["day"]
            if d not in days or d in finished:
                continue
            e = entry(team, _str(r["player_id"]), _str(r["player_name"]), _str(r["nba_team"]),
                      _str(r.get("eligible_positions")), _str(r.get("injury_status")))
            if not e["pos"]:
                e["pos"] = _str(r.get("eligible_positions"))
            k = scale.get(team, 1.0)
            pid = _str(r["player_id"])
            if str(r.get("final_actual", "")).upper() in ("TRUE", "1"):
                pts, played, sl = fin_rows.get(pid, (float(r["fp_if_plays"]), True, ""))
                on = float(r.get("start_prob") or 0) > 0.5 if has_start else sl not in ("BE", "IR")
                e["d"][days.index(d)] = {"f": 1, "a": round(pts), "pl": played, "sl": sl or ("UTIL" if on else "BE"),
                                         "e": round(pts) if on else 0.0, "s": 1.0 if on else 0.0, "p": 1.0,
                                         "o": _str(r.get("opponent"))}
                continue
            active = float(r["expected_fp_active"]) if has_start else None
            e["d"][days.index(d)] = {
                "e": _num(active * k if active is not None else None, 1),     # counted for his team
                "x": _num(float(r["expected_fp"]) * k, 1),                     # expected if in lineup every day
                "i": _num(float(r["fp_if_plays"]) * k, 1), "p": _num(r["play_prob"], 3),
                "s": _num(r["start_prob"], 3) if has_start else None, "o": _str(r.get("opponent")),
            }

    # Finished days: ESPN's lineups and points.
    starts = _read(os.path.join(BASE, "league_daily_starts.csv"))
    if len(starts) and "date" in starts.columns:
        by_date = {v: k for k, v in week_dates.items()}
        st = starts[starts["date"].astype(str).isin(by_date)]
        for _, r in st.iterrows():
            team = tname.get(_str(int(float(r["fantasy_team_id"]))))
            if not team:
                continue
            d = by_date[str(r["date"])]
            if d not in finished:
                continue
            e = entry(team, _str(r["player_id"]), _str(r["player_name"]))
            played = str(r["played"]).lower() in ("true", "1")
            slot_id = int(float(r["lineup_slot_id"])) if pd.notna(r["lineup_slot_id"]) else None
            e["d"][days.index(d)] = {"a": round(float(r["points"])) if played else 0, "pl": played,
                                     "sl": ESPN_SLOT.get(slot_id, "UTIL")}
    return {"days": days, "dates": [week_dates[d] for d in days], "final": [d in finished for d in days],
            "teams": {t: list(v.values()) for t, v in out.items()}}


def load_payload() -> dict:
    teams = _read(_p("team_summary.csv"))
    players = _read(_p("player_summary.csv"))
    wp = _read(_p("matchup_win_probabilities.csv"))
    pdays = _read(_p("player_day_projections.csv"))
    tdays = _read(_p("team_day_projections.csv"))
    fas = _read(_p("free_agents.csv"))
    plan = _read(_p("pickup_plan.csv"))
    advice = _read(_p("pickup_advice.csv"))
    standings_src = _read(os.path.join(BASE, "fantasy_matchups.csv"))
    meta = {}
    if os.path.exists(_p("run_meta.json")):
        with open(_p("run_meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)

    eff = _read(_p("team_pickup_effect.csv"))
    names_by_id = {}
    if len(teams) and "fantasy_team_id" in teams.columns:
        names_by_id = {_str(int(float(t))): _str(n) for t, n in zip(teams["fantasy_team_id"], teams["fantasy_team"])}
    elif len(standings_src):
        names_by_id = {_str(int(float(t))): _str(n) for t, n in zip(standings_src["fantasy_team_id"], standings_src["fantasy_team"])}
    pickup_effect = {names_by_id.get(_str(int(float(r["fantasy_team_id"]))), ""): float(r["pickup_effect"])
                     for _, r in eff.iterrows()} if len(eff) else {}

    # Today's games that are already over count as "so far", not "rest of week".
    done_today = defaultdict(lambda: [0.0, 0])
    tf = _read(os.path.join(BASE, "today_finals.csv"))
    sim_days, all_days = meta.get("simulated_days") or [], list(meta.get("week_dates") or {})
    first_sim = all_days.index(sim_days[0]) if sim_days and sim_days[0] in all_days else None
    if len(tf) and first_sim is not None and int(tf["day_index"].iloc[0]) == first_sim:
        for _, r in tf.iterrows():
            if str(r["active"]).lower() in ("true", "1") and str(r["played"]).lower() in ("true", "1"):
                d = done_today[_str(int(float(r["fantasy_team_id"])))]
                d[0] += float(r["points"])
                d[1] += 1

    def team_row(r):
        tid = _str(int(float(r["fantasy_team_id"]))) if "fantasy_team_id" in r and pd.notna(r["fantasy_team_id"]) else ""
        pts_today, starts_today = done_today.get(tid, (0.0, 0))
        to_date = float(r.get("actual_to_date") or 0.0) + pts_today
        st_prev = r.get("starts_to_date")
        st_date = (float(st_prev) + starts_today) if pd.notna(st_prev) else None
        st_rest, ppp_rest = r.get("starts_rest_mean"), r.get("ppp_rest_of_week")
        if starts_today and pd.notna(st_rest) and pd.notna(ppp_rest):
            rest_pts = float(st_rest) * float(ppp_rest) - pts_today
            st_rest = max(float(st_rest) - starts_today, 0.0)
            ppp_rest = rest_pts / st_rest if st_rest > 0 else None
        return {
            "pickups": _num(pickup_effect.get(_str(r["fantasy_team"]))),
            "name": _str(r["fantasy_team"]),
            "final": _num(r["mean"], 0), "p10": _num(r["p10"], 0), "p90": _num(r["p90"], 0),
            "toDate": _num(to_date),
            "startsToDate": _num(st_date, 0),
            "pppToDate": _num(to_date / st_date) if st_date else _num(r.get("ppp_to_date")),
            "startsRest": _num(st_rest, 1), "pppRest": _num(ppp_rest),
        }

    team_rows = [team_row(r) for _, r in teams.iterrows()]

    matchups = [{
        "a": _str(r["team"]), "b": _str(r["opponent"]),
        "aWin": _num(r["team_win_prob"], 4), "bWin": _num(r["opponent_win_prob"], 4),
        "tie": _num(r["tie_prob"], 4), "margin": _num(r["mean_margin"]),
        "marginLo": _num(r["margin_p10"]), "marginHi": _num(r["margin_p90"]),
    } for _, r in wp.iterrows()]

    # Forecasts from current rosters (the default): planned moves are advice only, so no
    # player is marked as an expected add or drop and none of them is projected at 0.
    in_forecast = bool(meta.get("pickups_in_forecast", True))
    if not in_forecast:
        plan = plan.iloc[0:0]
    plan_add = {_str(r["add_player_id"]): _str(r["fantasy_team"]) for _, r in plan.iterrows()} if len(plan) else {}
    plan_drop = {_str(r["drop_player_id"]): _str(r["fantasy_team"]) for _, r in plan.iterrows()} if len(plan) else {}

    rosters = {}
    for _, r in players.iterrows():
        team = _str(r["fantasy_team"])
        rosters.setdefault(team, []).append({
            "name": _str(r["player_name"]), "nba": _str(r["nba_team"]), "status": _str(r["injury_status"]),
            "slot": _str(r["lineup_slot"]), "games": int(r["games"]) if pd.notna(r["games"]) else 0,
            "proj": _num(r["mean_week_fp_active"], 0), "lo": _num(r["p10_active"], 0), "hi": _num(r["p90_active"], 0),
            "drop": plan_drop.get(_str(r["player_id"]), "") == team,
        })
    for team in rosters:
        rosters[team].sort(key=lambda x: -(x["proj"] or 0))

    next_day = meta.get("next_day")
    top_players, top_teams = [], []
    if next_day and len(pdays):
        nd = pdays[pdays["day"] == next_day].sort_values("expected_fp", ascending=False).head(TOP_PLAYERS * 3)
        for _, r in nd.iterrows():
            top_players.append({
                "name": _str(r["player_name"]), "nba": _str(r["nba_team"]), "opp": _str(r["opponent"]),
                "status": _str(r["injury_status"]), "pos": _str(r["eligible_positions"]),
                "owner": _str(r["fantasy_team"]) if _str(r["fantasy_status"]) == "ROSTERED" else "",
                "fa": _str(r["fantasy_status"]) == "FREE_AGENT",
                "proj": _num(r["expected_fp"]), "ifPlays": _num(r["fp_if_plays"]), "play": _num(r["play_prob"], 3),
            })
    if next_day and len(tdays):
        td = tdays[tdays["day"] == next_day].copy()
        # Current rosters only: a hypothetical pickup shouldn't count toward a day's projection.
        col = "expected_fp_roster" if "expected_fp_roster" in td.columns else "expected_fp"
        proj = {_str(r["fantasy_team"]): float(r[col]) for _, r in td.iterrows()}
        for name in [t["name"] for t in team_rows]:
            proj.setdefault(name, 0.0)          # teams with nobody playing that day
        top_teams = [{"name": k, "proj": _num(v)} for k, v in sorted(proj.items(), key=lambda kv: -kv[1])]

    free_agents = [{
        "name": _str(r["player_name"]), "nba": _str(r["nba_team"]), "pos": _str(r["eligible_positions"]),
        "status": _str(r["injury_status"]), "games": int(r["games_left"]),
        "rest": _num(r["expected_rest_of_week"]), "perGame": _num(r["fp_per_game"]),
        "next": _num(r["next_day_expected"]), "espn": _num(r.get("espn_projected_fp_avg")),
        "addBy": _str(r.get("planned_add_by")),
    } for _, r in fas.head(TOP_FREE_AGENTS).iterrows()]

    def moves(df):
        return [{"team": _str(r["fantasy_team"]), "day": _str(r["day"]), "add": _str(r["add_player"]),
                 "drop": _str(r["drop_player"]), "gain": _num(r["expected_gain"]),
                 "addRest": _num(r.get("add_expected_rest_of_week")),
                 "dropRest": _num(r.get("drop_expected_rest_of_week"))} for _, r in df.iterrows()]

    standings = []
    if len(standings_src) and "wins" in standings_src.columns:
        s = standings_src.drop_duplicates("fantasy_team_id").copy()
        for c in ("wins", "losses", "ties", "points_for", "points_against"):
            s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0)
        games = (s["wins"] + s["losses"] + s["ties"]).replace(0, 1)
        s["pct"] = (s["wins"] + 0.5 * s["ties"]) / games
        if "playoff_seed" in s.columns and pd.to_numeric(s["playoff_seed"], errors="coerce").notna().all():
            s = s.sort_values("playoff_seed")
        else:
            s = s.sort_values(["pct", "points_for"], ascending=False)
        win = {}
        for m in matchups:
            win[m["a"]], win[m["b"]] = m["aWin"], m["bWin"]
        for i, (_, r) in enumerate(s.iterrows(), 1):
            name = _str(r["fantasy_team"])
            standings.append({"rank": i, "name": name, "w": int(r["wins"]), "l": int(r["losses"]),
                              "t": int(r["ties"]), "pf": _num(r["points_for"], 0), "win": win.get(name)})

    stats = league_stats(standings_src)
    history = history_payload(standings_src)
    managers = {}
    if len(standings_src) and "manager" in standings_src.columns:
        managers = {_str(r["fantasy_team"]): _str(r["manager"]) for _, r in standings_src.iterrows()}

    last_week_ppp = {r["team"]: r.get("lastWeek") for r in (stats.get("ppp") or [])}
    for t in team_rows:
        t["pppLastWeek"] = last_week_ppp.get(t["name"])
    season, check = season_payload(managers), check_payload()
    by_name = {r["name"]: r for r in (season.get("teams") or [])}
    for st in standings:
        r = by_name.get(st["name"])
        if r:   # one record everywhere: the season forecast's (from ESPN's decided matchups)
            st.update({"playoff": r["playoff"], "w": r["w"], "l": r["l"], "t": r["t"], "pf": r["pf"]})
    if by_name:
        standings.sort(key=lambda x: (-((x["w"] + 0.5 * x["t"]) / max(x["w"] + x["l"] + x["t"], 1)), -(x["pf"] or 0)))
        for i, st in enumerate(standings, 1):
            st["rank"] = i

    return {
        "season": season, "check": check,
        "history": history, "injuries": injury_payload(standings_src),
        "title": LEAGUE_TITLE, "meta": meta, "dayFull": DAY_FULL, "stats": stats, "managers": managers,
        "daily": daily_payload(teams, tdays, pdays, meta),
        "mv": matchup_view_payload(players, pdays, tdays, teams, meta),
        "teams": team_rows, "matchups": matchups, "rosters": rosters, "standings": standings,
        "topPlayers": top_players, "topTeams": top_teams, "freeAgents": free_agents,
        "plan": moves(plan), "advice": moves(advice) if len(advice) else [],
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap" rel="stylesheet">
<style>
:root{
  --band:#14213D; --band-ink:#FFFFFF; --band-muted:#B9C3D9;
  --bg:#F2F4F7; --surface:#FFFFFF; --ink:#14213D; --muted:#5A6479; --line:#DCE1E9; --row:#F7F8FA;
  --a:#2747D6; --a-soft:#E3E8FB; --b:#E8A317; --b-ink:#241800;
  --good:#11795A; --warn:#B45309; --bad:#B42318; --chip:#EEF1F6;
  --font:"Archivo",system-ui,-apple-system,"Segoe UI",sans-serif;
}
@media (prefers-color-scheme: dark){
  :root{ --band:#0E1730; --band-ink:#F2F5FB; --band-muted:#9FAAC4;
         --bg:#111A2E; --surface:#18233C; --ink:#E9EDF6; --muted:#A3ADC4; --line:#2A3654; --row:#1C2843;
         --a:#7D90F2; --a-soft:#253263; --b:#F2B640; --b-ink:#211600;
         --good:#4CC59A; --warn:#F0A04B; --bad:#FF8A7A; --chip:#24304D; }
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:400 15px/1.5 var(--font);font-stretch:100%}
.num{font-variant-numeric:tabular-nums lining-nums}
:focus-visible{outline:3px solid var(--a);outline-offset:2px;border-radius:4px}

/* Header band */
.band{background:var(--band);color:var(--band-ink)}
.band .inner{max-width:1240px;margin:0 auto;padding:22px 16px 0}
.top{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px 24px}
h1{margin:0;font-weight:800;font-stretch:118%;font-size:clamp(1.9rem,5vw,2.9rem);line-height:1.02;letter-spacing:-.01em}
.updated{margin:6px 0 0;color:var(--band-muted);font-size:.93rem;max-width:70ch}
.follow{display:flex;align-items:center;gap:8px;color:var(--band-muted);font-size:.9rem}
.follow select{font:500 .95rem var(--font);color:var(--ink);background:var(--surface);border:0;border-radius:6px;padding:7px 10px;min-width:12rem}

/* Tabs */
.tabs{display:flex;gap:2px;margin-top:18px;overflow-x:auto;scrollbar-width:none}
.tabs::-webkit-scrollbar{display:none}
.tab{appearance:none;border:0;background:transparent;color:var(--band-muted);font:600 .95rem var(--font);font-stretch:105%;
     padding:11px 14px 12px;border-radius:8px 8px 0 0;cursor:pointer;white-space:nowrap}
.tab:hover{color:var(--band-ink)}
.tab[aria-selected="true"]{background:var(--bg);color:var(--ink)}

/* Layout */
.wrap{max-width:1240px;margin:0 auto;padding:22px 16px 64px;display:grid;grid-template-columns:minmax(0,1fr);gap:22px}
@media (min-width:1000px){.wrap{grid-template-columns:minmax(0,1fr) 330px}}
.panel[hidden]{display:none}
h2{margin:0 0 4px;font-weight:700;font-stretch:110%;font-size:1.35rem;line-height:1.2}
.lede{margin:0 0 16px;color:var(--muted);max-width:72ch}
.note{color:var(--muted);font-size:.88rem;max-width:76ch;margin:12px 0 0}

/* Matchups */
.grid{display:grid;grid-template-columns:1fr;gap:14px}
@media (min-width:760px){.grid{grid-template-columns:1fr 1fr}}
.match{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px 16px 14px}
.match.mine{border-color:var(--a);box-shadow:inset 0 3px 0 var(--a)}
.names{display:grid;grid-template-columns:1fr 1fr;gap:12px;font-weight:700;font-stretch:108%;font-size:1.05rem;line-height:1.2}
.names > span:last-child{text-align:right}
.names .small{font-weight:600;color:var(--muted);font-size:.92rem}
.tug{position:relative;display:flex;height:44px;margin:12px 0 12px;border-radius:6px;overflow:hidden;background:var(--chip)}
.tug .sa,.tug .sb{display:flex;align-items:center;font-weight:800;font-stretch:112%;font-size:1.35rem;white-space:nowrap;min-width:0;transition:flex-basis .5s ease}
.tug .sa{background:var(--a);color:#fff;padding-left:12px}
.tug .sb{background:var(--b);color:var(--b-ink);justify-content:flex-end;padding-right:12px}
.tug .mid{position:absolute;left:50%;top:0;bottom:0;width:2px;background:var(--surface);opacity:.85}
.facts{display:grid;grid-template-columns:auto 1fr auto;gap:5px 12px;align-items:baseline}
.facts .v{font-weight:600;font-size:1.02rem}
.facts .k{color:var(--muted);text-align:center;font-size:.84rem}
.facts .r{text-align:right}
.verdict{margin:12px 0 0;padding-top:10px;border-top:1px solid var(--line);color:var(--muted);font-size:.9rem}
.verdict b{color:var(--ink);font-weight:600}

/* Matchup screen (main tab) */
.wrap.wide{grid-template-columns:minmax(0,1fr)}
.wrap.wide>aside{display:none}
.mvstrip{display:flex;gap:8px;overflow-x:auto;scroll-snap-type:x mandatory;padding-bottom:4px;margin:0 0 14px}
.mvmu{flex:none;scroll-snap-align:start;display:grid;grid-template-columns:auto auto;gap:2px 14px;align-items:center;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:8px 12px;cursor:pointer;text-align:left;min-height:44px;font:inherit;color:var(--ink)}
.mvmu span{font-size:.86rem;font-weight:600;white-space:nowrap;max-width:15ch;overflow:hidden;text-overflow:ellipsis}
.mvmu b{font-size:.86rem;text-align:right}
.mvmu.on{border-color:var(--a);box-shadow:inset 0 0 0 1px var(--a);background:var(--a-soft)}
.mvgrid{display:grid;grid-template-columns:minmax(0,1fr);gap:18px}
@media (min-width:1000px){.mvgrid{grid-template-columns:minmax(0,1fr) 380px;align-items:start}.mvrail{position:sticky;top:12px}}
.mvcard{background:var(--surface);border:1px solid var(--line);border-radius:12px}
.mvscore{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:8px 16px;padding:18px 18px 10px;align-items:end}
.mvscore h2{margin:0;font-weight:800;font-stretch:112%;font-size:clamp(1.1rem,3.2vw,1.6rem);line-height:1.1}
.mvscore p{margin:2px 0 0;color:var(--muted);font-size:.88rem}
.mvscore .r{text-align:right}
.mvscore .vs{color:var(--muted);font-size:.8rem;font-weight:600;padding-bottom:4px}
.mvbig{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--line)}
.mvbig>div{padding:10px 18px 2px}
.mvbig>div+div{border-left:1px solid var(--line);text-align:right}
.mvbig .v{font-weight:800;font-stretch:118%;font-size:clamp(2.2rem,7vw,3.2rem);line-height:1}
.mvbig .k{color:var(--muted);font-size:.82rem;font-weight:600}
.mvwin{display:flex;height:8px;margin:12px 18px 4px;border-radius:4px;overflow:hidden;background:var(--chip)}
.mvwin i{display:block;background:var(--a)} .mvwin i+i{background:var(--b)}
.mvwt{display:flex;justify-content:space-between;margin:0 18px 8px;font-size:.85rem;font-weight:700}
.mvfacts{display:grid;grid-template-columns:1fr auto 1fr;gap:0 12px;margin:0 18px;padding:6px 0 12px;border-top:1px solid var(--line)}
.mvfacts span{padding:4px 0;font-size:.95rem}
.mvfacts .k{color:var(--muted);font-size:.82rem;text-align:center;align-self:center}
.mvfacts .r{text-align:right}
.mvfacts .sub{display:block;font-size:.72rem;color:var(--muted)}
.mvdays{display:flex;gap:6px;margin:14px 0 10px;overflow-x:auto;scrollbar-width:none}
.mvday{flex:none;min-width:62px;min-height:44px;border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:10px;padding:5px 10px;cursor:pointer;text-align:center;line-height:1.2;font:inherit}
.mvday b{display:block;font-size:.9rem}
.mvday small{color:var(--muted);font-size:.74rem}
.mvday.on{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.mvday.on small{color:inherit;opacity:.8}
.mvhead{display:flex;justify-content:space-between;align-items:baseline;padding:14px 14px 4px;flex-wrap:wrap;gap:4px 12px}
.mvhead h3{margin:0;font-size:1.05rem}
.mvhead p{margin:0;color:var(--muted);font-size:.85rem}
.lu{width:100%;border-collapse:collapse;table-layout:fixed}
.lu th{font-size:.74rem;color:var(--muted);font-weight:600;text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lu td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:middle}
.lu .slot{width:58px;text-align:center;background:var(--row);font-weight:700;font-size:.8rem;color:var(--muted)}
.lu .fp{width:72px;text-align:right;font-weight:700;font-size:1.02rem}
.lu .fp.l{text-align:left}
.lu .fp small{display:block;font-size:.7rem;font-weight:600;color:var(--muted);white-space:nowrap}
.lu .fp.pj{color:var(--muted);font-weight:600}
.lu .fp.fin{color:var(--ink)} .lu .fp.fin small{color:var(--good)}
.lu .pl{line-height:1.25}
.lu .pl b{display:block;font-weight:600;font-size:.93rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lu .pl>span{color:var(--muted);font-size:.78rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block}
.lu .r{text-align:right}
.lu tr.ng td:not(.slot){opacity:.55}
.lu tr.sec td{background:var(--row);font-size:.74rem;font-weight:700;color:var(--muted);padding:6px 10px}
.lu tr.tot td{font-weight:800;font-size:1.05rem}
.lu .chip{margin-left:5px}
.lu .chip.o{background:color-mix(in srgb,var(--bad) 16%,transparent);color:var(--bad)}
.lu .chip.d{background:color-mix(in srgb,var(--b) 25%,transparent);color:var(--ink)}
@media (max-width:600px){.lu .slot{width:40px;font-size:.7rem;padding:7px 2px}.lu .fp{width:52px;font-size:.92rem}.lu td{padding:7px 6px}.lu .pl b{font-size:.84rem}.lu th{padding:8px 6px}}
.mvch{padding:16px 16px 10px}
.mvch h3{margin:0;font-size:1.05rem}
.mvch .sub{margin:2px 0 8px;color:var(--muted);font-size:.86rem}
.mvch .sub b{color:var(--ink)}
.mvkey{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.8rem;color:var(--muted);margin-bottom:4px}
.mvkey i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
#mvchart{display:block;width:100%;height:280px;cursor:pointer}
#mvchart text{font:600 11px var(--font);fill:var(--muted)}
.mvdt{width:100%;border-collapse:collapse;font-size:.86rem;margin-top:6px}
.mvdt th,.mvdt td{padding:5px 4px;text-align:right;border-bottom:1px solid var(--line)}
.mvdt th:first-child,.mvdt td:first-child{text-align:left}
.mvdt th{color:var(--muted);font-weight:600;font-size:.76rem}
.mvdt td.p{color:var(--muted);font-style:italic}
.mvdt tr.on td{background:var(--a-soft)}
.mvnote{color:var(--muted);font-size:.82rem;margin:10px 14px 14px}

/* Day-by-day matchup chart */
.daily{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:18px 18px 12px;margin:0 0 16px}
.dhead{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px 20px;align-items:flex-start}
.kicker{margin:0;color:var(--muted);font-weight:700;font-size:.74rem;letter-spacing:.12em;text-transform:uppercase}
.dbig{margin:2px 0 0;display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.dbig .n{font-weight:800;font-stretch:118%;font-size:clamp(2.6rem,9vw,3.6rem);line-height:1;letter-spacing:-.02em}
.dbig .by{color:var(--muted);font-weight:700;font-size:.8rem;letter-spacing:.1em;text-transform:uppercase}
.dsub{margin:6px 0 0;color:var(--muted)}
.dsub b{color:var(--ink);font-weight:700}
.dsub .lead-bad{color:var(--bad)} .dsub .lead-good{color:var(--good)}
.dpick{display:flex;flex-direction:column;gap:4px;font-size:.8rem;color:var(--muted);min-width:0;max-width:100%}
.dpick select{font:600 .9rem var(--font);color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:7px 10px;max-width:100%}
.dkey{display:flex;flex-wrap:wrap;gap:6px 16px;margin:14px 0 6px;font-size:.85rem;color:var(--muted)}
.dkey span{display:inline-flex;align-items:center;gap:6px}
.dkey i{display:inline-block;width:18px;height:3px;border-radius:2px}
.dkey i.ka{background:var(--a)} .dkey i.kb{background:var(--b)}
.dkey i.kp{background:none;border-top:2px dashed var(--muted);height:0}
.dkey i.kr{background:var(--chip);height:10px;width:14px;border-radius:2px}
.dchart{position:relative;height:260px;margin:4px 14px 0 40px}
@media (min-width:760px){.dchart{height:300px}}
.dchart svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
.dchart .past{fill:var(--row)}
.dchart .grid line{stroke:var(--line);stroke-width:1}
.dchart .band-a{fill:var(--a);opacity:.13} .dchart .band-b{fill:var(--b);opacity:.18}
.dchart .ln{fill:none;stroke-width:3;stroke-linejoin:round;stroke-linecap:round}
.dchart .ln.a{stroke:var(--a)} .dchart .ln.b{stroke:var(--b)}
.dchart .ln.proj{stroke-dasharray:6 5;stroke-width:2.5}
.dchart .today{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3}
.dchart .selline{stroke:var(--ink);stroke-width:1;opacity:.35}
.dchart .ylab{position:absolute;left:-44px;width:38px;text-align:right;font-size:.75rem;color:var(--muted);transform:translateY(-50%)}
.dchart .tlab{position:absolute;top:4px;font-size:.68rem;font-weight:700;letter-spacing:.12em;color:var(--muted);padding-left:6px;text-transform:uppercase}
.dchart .dot{position:absolute;width:10px;height:10px;border-radius:50%;transform:translate(-50%,-50%);border:2px solid var(--surface);pointer-events:none}
.dchart .dot.a{background:var(--a)} .dchart .dot.b{background:var(--b)}
.dchart .dot.sel{width:16px;height:16px;border:3px solid var(--ink)}
.dchart .dot.proj{background:var(--surface);border-width:2px}
.dchart .dot.proj.a{border-color:var(--a)} .dchart .dot.proj.b{border-color:var(--b)}
.dchart .dot.proj.sel{border-width:3px}
.dchart .hit{position:absolute;top:0;bottom:0;appearance:none;background:transparent;border:0;padding:0;cursor:pointer;border-radius:6px}
.dchart .hit:hover{background:color-mix(in srgb,var(--ink) 4%,transparent)}
.dchart .hit:focus-visible{outline:2px solid var(--a);outline-offset:-2px}
.dx{position:relative;height:22px;margin:6px 14px 0 40px}
.dx span{position:absolute;transform:translateX(-50%);font-size:.74rem;font-weight:700;letter-spacing:.08em;color:var(--muted);text-transform:uppercase}
.dx span.on{color:var(--ink)}
.daily details{margin-top:8px;border-top:1px solid var(--line);padding-top:8px}
.daily summary{cursor:pointer;color:var(--muted);font-size:.88rem;font-weight:600}
.daily details table{margin-top:8px}
.daily td.proj{color:var(--muted);font-style:italic}
.daily tr.on td{background:var(--a-soft)}
.daybtn{appearance:none;background:none;border:0;padding:0;margin:8px 0 0;font:600 .86rem var(--font);color:var(--a);cursor:pointer;text-decoration:underline;text-underline-offset:3px}

/* Tables */
.tablewrap{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:10px}
table{width:100%;border-collapse:collapse}
th,td{padding:10px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td.l,th.l{text-align:left}
thead th{font-weight:600;font-size:.82rem;color:var(--muted);background:var(--row);position:sticky;top:0}
tbody tr:last-child td{border-bottom:0}
tbody tr.mine td{background:var(--a-soft)}
td .sub{display:block;color:var(--muted);font-size:.82rem;white-space:nowrap}
td.big{font-weight:700;font-size:1.02rem}
.rank{color:var(--muted);width:2.2em}
.bar{position:relative;height:8px;border-radius:4px;background:var(--chip);min-width:90px}
.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--a)}

/* Chips */
.chip{display:inline-block;font-size:.76rem;font-weight:600;padding:1px 7px;border-radius:999px;background:var(--chip);color:var(--muted);margin-left:6px;vertical-align:1px}
.chip.out{background:color-mix(in srgb,var(--bad) 14%,transparent);color:var(--bad)}
.chip.q{background:color-mix(in srgb,var(--warn) 16%,transparent);color:var(--warn)}
.chip.fa{background:color-mix(in srgb,var(--good) 14%,transparent);color:var(--good)}
.chip.ir{background:var(--chip);color:var(--muted)}

/* Segmented filter */
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:0 0 12px;background:var(--surface)}
.seg button{appearance:none;border:0;background:transparent;font:500 .9rem var(--font);color:var(--muted);padding:7px 12px;cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--ink);color:var(--surface)}

/* Rosters */
details{background:var(--surface);border:1px solid var(--line);border-radius:10px;margin-bottom:10px;overflow:hidden}
summary{cursor:pointer;padding:12px 14px;font-weight:700;font-stretch:106%;display:flex;justify-content:space-between;gap:12px;list-style:none}
summary::-webkit-details-marker{display:none}
summary .meta{font-weight:400;color:var(--muted);font-size:.9rem}
details[open] summary{border-bottom:1px solid var(--line)}
details .tablewrap{border:0;border-radius:0}
.empty{background:var(--surface);border:1px dashed var(--line);border-radius:10px;padding:16px;color:var(--muted)}

/* Records */
.records{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;margin-bottom:22px}
.rec{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 14px 12px}
.rec .lab{color:var(--muted);font-size:.86rem;font-weight:600}
.rec .val{font-weight:800;font-stretch:112%;font-size:1.9rem;line-height:1.1;margin:4px 0 2px}
.rec .val small{font-weight:600;font-size:.85rem;color:var(--muted);font-stretch:100%;margin-left:4px}
.rec .who{font-weight:600}
.rec .when{color:var(--muted);font-size:.86rem}
th.sort{cursor:pointer;user-select:none}
th.sort[aria-sort="descending"]::after{content:" ↓"}
th.sort[aria-sort="ascending"]::after{content:" ↑"}

/* Season */
.seeds{display:flex;gap:2px}
.seeds i{display:block;width:9px;height:18px;border-radius:2px;background:var(--a)}
.seeds i.cut{margin-left:4px}
.key{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:.84rem;margin:10px 0 0}
.good{color:var(--good)} .bad{color:var(--bad)}
.subhead{margin-top:28px}
.trsum{margin:6px 0 12px}
.trh{margin:22px 0 8px;font-size:1rem}
.trweeks{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}
.trwk{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.trwk h3{margin:0 0 6px;font-size:.92rem;display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.trwk h3 span{color:var(--muted);font-weight:500;font-size:.78rem}
.trg{display:grid;grid-template-columns:minmax(0,1fr) auto auto minmax(0,1fr);gap:4px 10px;padding:4px 6px;border-radius:6px;font-size:.88rem;color:var(--muted)}
.trg span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.trg .r{text-align:right}
.trg b{font-weight:500;font-variant-numeric:tabular-nums}
.trg .w{color:var(--ink);font-weight:700}
.trg.me{background:var(--a-soft)}
.trg.bye{grid-template-columns:1fr auto} .trg em{font-style:normal;color:var(--muted)}
tr.cutline td{border-bottom:2px solid var(--muted)}

/* History */
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
.controls{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;margin:4px 0 12px}
.controls select{font:500 .92rem var(--font);color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:7px 10px}
.controls .seg{margin:0}
.tag{display:inline-block;font-size:.72rem;font-weight:700;letter-spacing:.02em;padding:1px 6px;border-radius:4px;background:var(--chip);color:var(--muted);margin-left:6px;vertical-align:1px}
.wl-w{color:var(--good);font-weight:700} .wl-l{color:var(--bad);font-weight:700}
td.muted,span.muted{color:var(--muted)}

/* Standings rail */
aside .card{background:var(--surface);border:1px solid var(--line);border-radius:10px;overflow:hidden}
aside h2{font-size:1.15rem;padding:14px 14px 4px}
aside .lede{padding:0 14px;margin-bottom:8px;font-size:.86rem}
aside table th,aside table td{padding:8px 6px;font-size:.9rem}
aside table td.team{padding-right:2px}
aside td.team{text-align:left;white-space:normal;line-height:1.25}
aside th.team{text-align:left}
td.wrapcell{white-space:normal;min-width:9rem}
td.wrapcell .sub{white-space:normal}
table.tight th,table.tight td{padding:10px 9px}
table.tight thead th{white-space:normal;vertical-align:bottom;line-height:1.25}
.only-sm,td .sub.only-sm{display:none}
@media (max-width:700px){ .opt, td .sub.opt{display:none} .only-sm, td .sub.only-sm{display:block} th,td{padding:9px 8px} td.wrapcell{min-width:7rem} #ppp-table th,#ppp-table td{padding:9px 6px} }
@media (min-width:1000px){aside .card{position:sticky;top:16px}}
@media (prefers-reduced-motion: reduce){.tug .sa,.tug .sb{transition:none}}
</style>
</head>
<body>
<header class="band">
  <div class="inner">
    <div class="top">
      <div>
        <h1 id="title"></h1>
        <p class="updated" id="updated"></p>
      </div>
      <label class="follow">My team
        <select id="follow"><option value="">Choose your team</option></select>
      </label>
    </div>
    <nav class="tabs" role="tablist" aria-label="Forecast sections" id="tabs"></nav>
  </div>
</header>

<div class="wrap">
  <main id="panels"></main>
  <aside aria-labelledby="h-standings">
    <div class="card">
      <h2 id="h-standings">Standings</h2>
      <p class="lede">Record before this week, each team's chance to win this week, and its chance to make the playoffs. PF is points for.</p>
      <div id="standings"></div>
    </div>
  </aside>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('payload').textContent);
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = (v, d=0) => (v === null || v === undefined || Number.isNaN(v)) ? '–'
  : Number(v).toLocaleString('en-AU', {minimumFractionDigits:d, maximumFractionDigits:d});
const pct = v => (v === null || v === undefined) ? '–' : v >= .9995 ? '>99.9%' : v < .0005 ? '<0.1%' : (v*100).toFixed(1) + '%';
// Before a team's first game of the week, show last week's PPP instead of nothing.
const pppNow = t => (t && t.startsToDate > 0) ? {v: t.pppToDate, last: false}
                                              : {v: t ? t.pppLastWeek : null, last: !!(t && t.pppLastWeek !== null && t.pppLastWeek !== undefined)};
const signed = (v, d=1) => (v === null || v === undefined) ? '–' : (v > 0 ? '+' : v < 0 ? '−' : '') + fmt(Math.abs(v), d);
const STATUS = {ACTIVE:'', OUT:'Out', DAY_TO_DAY:'Day-to-day', QUESTIONABLE:'Questionable', DOUBTFUL:'Doubtful',
                PROBABLE:'Probable', SUSPENSION:'Suspended', SUSPENDED:'Suspended', INJURY_RESERVE:'Injured reserve'};
function statusChip(s){
  const k = String(s || '').toUpperCase().replace(/[ -]/g, '_');
  if (!k || k === 'ACTIVE' || k === 'UNKNOWN' || k === 'NAN') return '';
  const label = STATUS[k] || k.charAt(0) + k.slice(1).toLowerCase().replace(/_/g, ' ');
  const cls = (k === 'OUT' || k.startsWith('SUSP') || k === 'INJURY_RESERVE') ? 'out' : 'q';
  return `<span class="chip ${cls}">${esc(label)}</span>`;
}
const day = d => (D.dayFull && D.dayFull[d]) || d || '';
const dateLabel = s => /^\d{4}-\d{2}-\d{2}$/.test(s || '')
  ? new Date(s + 'T12:00:00').toLocaleDateString('en-AU', {weekday:'short', day:'numeric', month:'short'}) : (s || '');
const team = Object.fromEntries(D.teams.map(t => [t.name, t]));
let mine = ''; try { mine = localStorage.getItem('myTeam') || ''; } catch (e) {}

/* ---------- Header ---------- */
function header(){
  const m = D.meta || {};
  $('#title').textContent = m.matchup_period ? `Week ${m.matchup_period} forecast` : D.title;
  const when = m.generated_utc ? new Date(m.generated_utc).toLocaleString('en-AU',
    {weekday:'short', day:'numeric', month:'short', hour:'numeric', minute:'2-digit'}) : 'unknown';
  // A long matchup (two weeks) repeats weekday names, so name its days by date instead.
  const wd = m.week_dates || {}, long = Object.keys(wd).length > 7;
  const lab = d => long && wd[d] ? `${day(d).slice(0,3)} ${dayMonth(wd[d])}` : day(d);
  const fd = (m.finished_days || []).map(lab), sd = (m.simulated_days || []).map(lab);
  const span = a => a.length > 2 ? `${a[0]} to ${a[a.length-1]}` : a.join(' and ');
  const done = fd.length ? `${span(fd)} ${fd.length > 1 ? 'are' : 'is'} final` : 'No days are final yet';
  const left = sd.length ? `${span(sd)} ${sd.length > 1 ? 'are' : 'is'} simulated ${fmt(m.sims)} times` : 'the week is complete';
  $('#updated').textContent = `Updated ${when}. ${done}; ${left}.`;
  const sel = $('#follow');
  D.teams.map(t => t.name).sort((a,b) => a.localeCompare(b)).forEach(n => {
    const o = document.createElement('option'); o.value = n; o.textContent = n; sel.appendChild(o);
  });
  sel.value = mine;
  sel.addEventListener('change', () => { mine = sel.value; dailyMatch = null; mvMatch = null; try { localStorage.setItem('myTeam', mine); } catch (e) {} renderAll(); });
}

/* ---------- Panels ---------- */
const nd = (D.meta || {}).next_day;
const PANELS = [
  {id:'matchup', label:'Matchup', render: renderMatchupView},
  {id:'matchups', label:'All matchups', render: renderMatchups},
  {id:'season', label:'Season', render: renderSeason},
  {id:'teams', label:'Teams', render: renderTeams},
  {id:'players', label: nd ? `${day(nd)}'s top players` : 'Top players', render: renderTopPlayers},
  {id:'topteams', label: nd ? `${day(nd)}'s top teams` : 'Top teams', render: renderTopTeams},
  {id:'fa', label:'Free agents', render: renderFreeAgents},
  {id:'rosters', label:'Rosters', render: renderRosters},
  {id:'stats', label:'PPP and records', render: renderStats},
  {id:'history', label:'History', render: renderHistory},
  {id:'luck', label:'Luck and injuries', render: renderLuck},
  {id:'check', label:'Model check', render: renderCheck},
];
let current = 'matchup';
try { const t = localStorage.getItem('tab2'); if (PANELS.some(p => p.id === t)) current = t; } catch (e) {}

function buildTabs(){
  const nav = $('#tabs'), main = $('#panels');
  PANELS.forEach(p => {
    const b = document.createElement('button');
    b.className = 'tab'; b.id = `tab-${p.id}`; b.setAttribute('role','tab'); b.setAttribute('aria-controls', `panel-${p.id}`);
    b.textContent = p.label;
    b.addEventListener('click', () => select(p.id, true));
    b.addEventListener('keydown', e => {
      const i = PANELS.findIndex(x => x.id === p.id);
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const n = PANELS[(i + (e.key === 'ArrowRight' ? 1 : PANELS.length - 1)) % PANELS.length];
        select(n.id, true); document.getElementById(`tab-${n.id}`).focus();
      }
    });
    nav.appendChild(b);
    const s = document.createElement('section');
    s.className = 'panel'; s.id = `panel-${p.id}`; s.setAttribute('role','tabpanel'); s.setAttribute('aria-labelledby', `tab-${p.id}`);
    s.tabIndex = 0;
    main.appendChild(s);
  });
  select(current, false);
}
function select(id, remember){
  current = id;
  PANELS.forEach(p => {
    const on = p.id === id;
    const b = document.getElementById(`tab-${p.id}`);
    b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1;
    document.getElementById(`panel-${p.id}`).hidden = !on;
  });
  document.querySelector('.wrap')?.classList.toggle('wide', id === 'matchup');
  if (remember) { try { localStorage.setItem('tab2', id); } catch (e) {} }
}



/* ---------- Matchup screen (main tab) ---------- */
let mvMatch = null, mvDay = null;
const MV_SLOTS = ['PG','SG','SF','PF','C','G','F','UTIL','UTIL','UTIL'];
const MV_OK = {PG:['PG'],SG:['SG'],SF:['SF'],PF:['PF'],C:['C'],G:['PG','SG'],F:['SF','PF'],UTIL:['PG','SG','SF','PF','C']};
const mvPos = p => (p.pos || '').split(/[\/,\s]+/).filter(x => ['PG','SG','SF','PF','C'].includes(x));
function mvState(){
  const V = D.mv || {};
  if (!V.days || !D.matchups.length) return null;
  if (mvMatch === null || !D.matchups[mvMatch]) {
    const i = D.matchups.findIndex(m => m.a === mine || m.b === mine);
    mvMatch = i >= 0 ? i : 0;
  }
  if (mvDay === null) { const k = V.final.indexOf(false); mvDay = k >= 0 ? k : V.days.length - 1; }
  return V;
}
// One team's lineup for day k: finished days use ESPN's actual slots; remaining days put the
// players most often in the simulated lineup into the slots they're eligible for.
function mvLineup(V, team, k){
  const ps = V.teams[team] || [];
  const ir = ps.filter(p => p.slot === 'IR' && !(p.d[k] && p.d[k].sl));
  const start = MV_SLOTS.map(() => null), used = new Set();
  if (V.final[k]) {
    const played = ps.filter(p => p.d[k] && p.d[k].sl && p.d[k].sl !== 'BE' && p.d[k].sl !== 'IR');
    MV_SLOTS.forEach((sl, i) => { const p = played.find(q => !used.has(q.id) && q.d[k].sl === sl); if (p) { start[i] = p; used.add(p.id); } });
    played.forEach(p => { if (!used.has(p.id)) { const i = start.indexOf(null); if (i >= 0) { start[i] = p; used.add(p.id); } } });
  } else {
    // Most-started players first; every player with a game who ever starts gets a slot while one
    // is free. Slots are matched (not first-come) so a flexible player moves over to make room.
    // Players whose game today is over keep the slot they actually used on ESPN.
    const lock = MV_SLOTS.map(() => false);
    ps.filter(p => p.d[k] && p.d[k].f && p.d[k].sl && p.d[k].sl !== 'BE' && p.d[k].sl !== 'IR').forEach(p => {
      const i = MV_SLOTS.findIndex((sl, j) => !start[j] && sl === p.d[k].sl);
      const j = i >= 0 ? i : start.indexOf(null);
      if (j >= 0) { start[j] = p; lock[j] = true; used.add(p.id); }
    });
    const val = p => { const x = p.d[k]; return x ? (x.s ?? x.p ?? 0) * 1000 + (x.e ?? x.x ?? 0) : -1; };
    const cand = ps.filter(p => p.slot !== 'IR' && p.d[k] && !p.d[k].f && ((p.d[k].s ?? p.d[k].p ?? 0) > 0))
      .sort((a, b) => val(b) - val(a));
    const fits = p => { const pos = mvPos(p); return MV_SLOTS.map(sl => pos.length ? pos.some(q => MV_OK[sl].includes(q)) : sl === 'UTIL'); };
    const place = (p, seen) => {
      const f = fits(p);
      for (let j = 0; j < MV_SLOTS.length; j++) {
        if (!f[j] || seen[j]) continue;
        seen[j] = true;
        if (!start[j] || place(start[j], seen)) { start[j] = p; return true; }
      }
      return false;
    };
    for (const p of cand) if (place(p, lock.slice())) used.add(p.id);
  }
  const bench = ps.filter(p => !used.has(p.id) && !ir.includes(p) && (p.slot !== '' || p.d[k]))
    .sort((a, b) => ((b.d[k] && (b.d[k].e ?? b.d[k].a)) || 0) - ((a.d[k] && (a.d[k].e ?? a.d[k].a)) || 0));
  return {start, bench, ir};
}
const mvVal = (p, k, V) => { const x = p && p.d[k]; if (!x) return null; return V.final[k] ? x.a : (x.e ?? x.x); };
function mvDayTotal(V, team, k){ return (V.teams[team] || []).reduce((t, p) => t + ((V.final[k] ? (p.d[k] && p.d[k].sl && p.d[k].sl !== 'BE' && p.d[k].sl !== 'IR' ? p.d[k].a : 0) : mvVal(p, k, V)) || 0), 0); }
function mvPlayer(p, k, V, right){
  const st = /^OUT|^O$/i.test(p.status) ? '<span class="chip o">O</span>' : /DAY|DTD|QUESTION|DOUBT/i.test(p.status) ? '<span class="chip d">DTD</span>' : '';
  const x = p.d[k];
  const where = (V.final[k] || (x && x.f)) ? (x ? (x.pl ? (x.o ? `final v ${x.o}` : 'played') : 'did not play') : 'no game or bench')
    : (x ? (x.o ? `v ${x.o}` : 'game') : 'no game');
  const sub = [p.nba, mvPos(p).join(', '), where].filter(Boolean).join(' · ');
  return `<div class="pl"><b>${right ? st : ''}${esc(p.name)}${right ? '' : st}</b><span>${esc(sub)}</span></div>`;
}
function mvFp(p, k, V, cls){
  const x = p && p.d[k];
  if (!p) return `<td class="fp ${cls}"></td>`;
  if (!x) return `<td class="fp ${cls}"><span style="color:var(--muted)">–</span></td>`;
  if (V.final[k] || x.f) return `<td class="fp fin ${cls}">${fmt(x.a, 0)}<small>${x.pl ? 'final' : 'DNP'}</small></td>`;
  const v = x.e ?? x.x, s = x.s, tip = `${fmt(x.i,1)} FP if he plays · ${pct(x.p)} to play${s !== null && s !== undefined ? ' · in your lineup ' + pct(s) : ''}`;
  const tag = x.p < 0.5 ? `${pct(x.p)} to play` : (s !== null && s !== undefined && s < 0.9) ? `${pct(s)} starts` : 'proj';
  return `<td class="fp pj ${cls}" title="${esc(tip)}">${fmt(v, 1)}<small>${tag}</small></td>`;
}
function renderMatchupView(){
  const V = mvState();
  if (!V) return '<h2>Matchup</h2><p class="lede">No daily projections in this run.</p>';
  const m = D.matchups[mvMatch], k = mvDay, done = V.final.every(Boolean);
  const TA = D.teams.find(t => t.name === m.a) || {}, TB = D.teams.find(t => t.name === m.b) || {};
  const rec = n => { const s = (D.standings || []).find(x => x.name === n); return s ? `${s.w}-${s.l}-${s.t}` : ''; };
  const mgr = n => (D.managers || {})[n] || '';
  const strip = D.matchups.map((x, i) => { const a = D.teams.find(t => t.name === x.a) || {}, b = D.teams.find(t => t.name === x.b) || {};
    return `<button type="button" class="mvmu${i === mvMatch ? ' on' : ''}" data-mvm="${i}" aria-pressed="${i === mvMatch}"><span>${esc(x.a)}</span><b class="num">${fmt(a.final)}</b><span>${esc(x.b)}</span><b class="num">${fmt(b.final)}</b></button>`; }).join('');
  const pa = pppNow(TA), pb = pppNow(TB);
  const fact = (a, label, b, sa='', sb='') => `<span class="num">${a}${sa ? `<span class="sub">${sa}</span>` : ''}</span><span class="k">${label}</span><span class="num r">${b}${sb ? `<span class="sub">${sb}</span>` : ''}</span>`;
  const daysHtml = V.days.map((d, i) => `<button type="button" class="mvday${i === k ? ' on' : ''}" data-mvd="${i}" aria-pressed="${i === k}"><b>${esc(day(d).slice(0,3))} ${esc(dayMonth(V.dates[i]).split(' ')[0])}</b><small>${V.final[i] ? 'Final' : (i === V.final.indexOf(false) ? 'Next' : 'Projected')}</small></button>`).join('');
  const la = mvLineup(V, m.a, k), lb = mvLineup(V, m.b, k);
  const row = (a, b, slot) => { const ng = (!a || !a.d[k]) && (!b || !b.d[k]);
    return `<tr class="${ng ? 'ng' : ''}"><td>${a ? mvPlayer(a, k, V) : ''}</td>${mvFp(a, k, V, '')}<td class="slot">${slot}</td>${mvFp(b, k, V, 'l')}<td class="r">${b ? mvPlayer(b, k, V, true) : ''}</td></tr>`; };
  let body = MV_SLOTS.map((sl, i) => row(la.start[i], lb.start[i], sl)).join('');
  const ta = mvDayTotal(V, m.a, k), tb = mvDayTotal(V, m.b, k);
  body += `<tr class="tot"><td>Day total</td><td class="fp num">${fmt(ta, V.final[k] ? 0 : 1)}</td><td class="slot"></td><td class="fp l num">${fmt(tb, V.final[k] ? 0 : 1)}</td><td class="r">Day total</td></tr>`;
  const nb = Math.max(la.bench.length, lb.bench.length), ni = Math.max(la.ir.length, lb.ir.length);
  if (nb) body += `<tr class="sec"><td colspan="5">Bench</td></tr>` + Array.from({length: nb}, (_, i) => row(la.bench[i], lb.bench[i], 'BE')).join('');
  if (ni) body += `<tr class="sec"><td colspan="5">Injured reserve</td></tr>` + Array.from({length: ni}, (_, i) => row(la.ir[i], lb.ir[i], 'IR')).join('');
  const cnt = L => L.start.filter(p => p && p.d[k] && (V.final[k] ? p.d[k].pl : (p.d[k].p ?? 1) >= 0.5)).length;
  const W = D.daily || {}, A = (W.teams || {})[m.a], B = (W.teams || {})[m.b];
  const dt = (A && B) ? W.days.map((d, i) => `<tr class="${i === k ? 'on' : ''}"><td>${esc(day(d).slice(0,3))}${W.days.length > 7 ? ' ' + esc(dayMonth(W.dates[i]).split(' ')[0]) : ''}</td><td class="${W.final[i] ? '' : 'p'}">${fmt(A.pts[i])}</td><td class="${W.final[i] ? '' : 'p'}">${fmt(B.pts[i])}</td><td>${signed(A.cum[i] - B.cum[i], 0)}</td></tr>`).join('') : '';
  const lead = (A && B) ? A.cum[k] - B.cum[k] : 0;
  return `<div class="mvstrip" role="group" aria-label="Matchups">${strip}</div>
  <div class="mvgrid"><div>
    <section class="mvcard" aria-label="Score">
      <div class="mvscore"><div><h2>${esc(m.a)}</h2><p>${esc([mgr(m.a), rec(m.a)].filter(Boolean).join(' · '))}</p></div><div class="vs">v</div>
        <div class="r"><h2>${esc(m.b)}</h2><p>${esc([mgr(m.b), rec(m.b)].filter(Boolean).join(' · '))}</p></div></div>
      <div class="mvbig"><div><div class="v num">${fmt(TA.final)}</div><div class="k">${done ? 'final' : `projected final · 80%: ${fmt(TA.p10)}–${fmt(TA.p90)}`}</div></div>
        <div><div class="v num">${fmt(TB.final)}</div><div class="k">${done ? 'final' : `projected final · 80%: ${fmt(TB.p10)}–${fmt(TB.p90)}`}</div></div></div>
      <div class="mvwin"><i style="width:${(m.aWin ?? .5) * 100}%"></i><i style="width:${(m.bWin ?? .5) * 100}%"></i></div>
      <div class="mvwt num"><span style="color:var(--a)">${pct(m.aWin)} to win</span><span style="color:var(--b)">${pct(m.bWin)}</span></div>
      <div class="mvfacts">
        ${fact(fmt(TA.toDate), 'Points so far', fmt(TB.toDate))}
        ${fact(fmt(TA.startsToDate), 'Starts so far', fmt(TB.startsToDate))}
        ${fact(fmt(pa.v, 1), pa.last && pb.last ? 'PPP last week' : 'PPP so far', fmt(pb.v, 1), pa.last && !pb.last ? 'last week' : '', pb.last && !pa.last ? 'last week' : '')}
        ${done ? '' : fact(fmt(TA.startsRest, 1), 'Projected starts, rest of week', fmt(TB.startsRest, 1))}
        ${done ? '' : fact(fmt(TA.pppRest, 1), 'Projected PPP, rest of week', fmt(TB.pppRest, 1))}
      </div>
    </section>
    <div class="mvdays" role="group" aria-label="Day">${daysHtml}</div>
    <section class="mvcard" aria-label="Lineups">
      <div class="mvhead"><h3>${esc(day(V.days[k]))} ${esc(dayMonth(V.dates[k]))} · ${V.final[k] ? 'final scores' : 'projected points'}</h3>
        <p>${cnt(la)} v ${cnt(lb)} ${V.final[k] ? 'starts' : 'players expected to start'}</p></div>
      <div class="tablewrap"><table class="lu num"><thead><tr><th>${esc(m.a)}</th><th class="fp" style="text-align:right">FP</th><th class="slot">Slot</th><th class="fp l">FP</th><th class="r">${esc(m.b)}</th></tr></thead><tbody>${body}</tbody></table></div>
      <p class="mvnote">${V.final[k] ? "ESPN's lineups and scores." : "Projected FP is what each player is expected to score in his team's active lineup, so a team's players add up to its day total. Lineups are the players most often started in the simulations; the small 'starts' figure is how often he started. Tap or hover a number for his FP if he plays."}</p>
    </section>
  </div>
  <aside class="mvrail"><section class="mvcard mvch" aria-label="Running total">
    <h3>Running total</h3>
    <p class="sub num">After ${esc(V.days.length > 7 ? day(V.days[k]).slice(0,3) + ' ' + dayMonth(V.dates[k]) : day(V.days[k]))}: <b>${fmt(A && A.cum[k])}</b> v <b>${fmt(B && B.cum[k])}</b> · ${Math.abs(lead) < 0.5 ? 'level' : `${esc(lead > 0 ? m.a : m.b)} by ${fmt(Math.abs(lead))}`}${V.final[k] ? '' : ' (projected)'}</p>
    <div class="mvkey"><span><i style="background:var(--a)"></i>${esc(m.a)}</span><span><i style="background:var(--b)"></i>${esc(m.b)}</span><span>dashed = projected, shading = 80% range</span></div>
    <svg id="mvchart" role="img" aria-label="Both teams' running totals by day"></svg>
    <table class="mvdt num"><thead><tr><th>Day</th><th>${esc(mgr(m.a) || m.a)}</th><th>${esc(mgr(m.b) || m.b)}</th><th>Lead</th></tr></thead><tbody>${dt}</tbody></table>
  </section></aside></div>`;
}
function drawMvChart(){
  const svg = document.getElementById('mvchart'), V = mvState(), W = D.daily || {};
  if (!svg || !V || !W.teams) return;
  const m = D.matchups[mvMatch], A = W.teams[m.a], B = W.teams[m.b];
  if (!A || !B) return;
  const wd = svg.clientWidth; if (!wd) return;
  const H = 280, L = 42, R = 10, T = 14, Bm = 26, n = W.days.length, k = mvDay, nf = W.final.filter(Boolean).length;
  const top = Math.max(...A.hi, ...B.hi, ...A.cum, ...B.cum, 1) * 1.05, step = top > 1500 ? 500 : top > 600 ? 250 : 100;
  const X = i => L + (wd - L - R) * i / n, Y = v => T + (H - T - Bm) * (1 - Math.max(0, v) / top);
  const P = (T_, a, b, key='cum') => { const o = []; for (let i = a; i <= b; i++) o.push([X(i), Y(i ? T_[key][i-1] : 0)]); return o; };
  const path = p => p.map((q, i) => (i ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1)).join(' ');
  const band = T_ => { if (nf >= n) return ''; const up = [], dn = [];
    for (let i = nf; i <= n; i++) { const c = i ? T_.cum[i-1] : 0; up.push([X(i), Y(i <= nf ? c : T_.hi[i-1])]); dn.push([X(i), Y(i <= nf ? c : T_.lo[i-1])]); }
    return path(up.concat(dn.reverse())) + ' Z'; };
  let g = '';
  for (let v = step; v < top; v += step) g += `<line x1="${L}" x2="${wd-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${fmt(v)}</text>`;
  if (nf) g += `<rect x="${L}" y="${T}" width="${X(nf)-L}" height="${H-T-Bm}" fill="var(--row)"/>`;
  if (nf && nf < n) g += `<line x1="${X(nf)}" x2="${X(nf)}" y1="${T}" y2="${H-Bm}" stroke="var(--muted)" stroke-dasharray="3 3"/><text x="${X(nf)+4}" y="${T+10}">Today</text>`;
  g += `<path d="${band(A)}" fill="var(--a)" opacity=".14"/><path d="${band(B)}" fill="var(--b)" opacity=".18"/>`;
  g += `<line x1="${X(k+1)}" x2="${X(k+1)}" y1="${T}" y2="${H-Bm}" stroke="var(--ink)" opacity=".3"/>`;
  for (const [T_, col] of [[A, 'var(--a)'], [B, 'var(--b)']]) {
    if (nf) g += `<path d="${path(P(T_, 0, nf))}" fill="none" stroke="${col}" stroke-width="3" stroke-linejoin="round"/>`;
    if (nf < n) g += `<path d="${path(P(T_, nf, n))}" fill="none" stroke="${col}" stroke-width="2.5" stroke-dasharray="6 5"/>`;
    T_.cum.forEach((v, i) => g += `<circle cx="${X(i+1)}" cy="${Y(v)}" r="${i === k ? 7 : 4}" fill="${W.final[i] ? col : 'var(--surface)'}" stroke="${i === k ? 'var(--ink)' : col}" stroke-width="${i === k ? 3 : 2}"/>`);
  }
  W.days.forEach((d, i) => g += `<text x="${X(i+1)}" y="${H-8}" text-anchor="middle" style="${i === k ? 'fill:var(--ink)' : ''}">${esc(W.days.length > 7 ? day(d).slice(0,1) : day(d).slice(0,3))}</text><rect x="${X(i)}" y="${T}" width="${X(1)-X(0)}" height="${H-T-Bm}" fill="transparent" data-mvd="${i}"/>`);
  svg.setAttribute('viewBox', `0 0 ${wd} ${H}`); svg.innerHTML = g;
}
let mvRO = null;
function bindMatchupView(){
  const panel = document.getElementById('panel-matchup');
  if (!panel) return;
  drawMvChart();
  // Keep the chosen day visible in the day strip (a long matchup has 14 days).
  const strip = panel.querySelector('.mvdays'), on = strip && strip.querySelector('.mvday.on');
  if (strip && on && strip.scrollWidth > strip.clientWidth)
    strip.scrollLeft = Math.max(0, on.offsetLeft - strip.offsetLeft - (strip.clientWidth - on.offsetWidth) / 2);
  if (mvRO) mvRO.disconnect();
  const svg = document.getElementById('mvchart');
  if (svg) { mvRO = new ResizeObserver(drawMvChart); mvRO.observe(svg); }
  if (panel.dataset.bound) return;
  panel.dataset.bound = '1';
  panel.addEventListener('click', e => {
    const t = e.target.closest('[data-mvd],[data-mvm]');
    if (!t) return;
    if (t.dataset.mvd !== undefined) mvDay = +t.dataset.mvd; else mvMatch = +t.dataset.mvm;
    const y = window.scrollY;
    panel.innerHTML = renderMatchupView();
    bindMatchupView();
    window.scrollTo(0, y);
  });
}
/* ---------- Day-by-day chart ---------- */
let dailyMatch = null, dailyDay = null;
function dailyState(){
  const W = D.daily || {};
  if (!W.days || !D.matchups.length) return null;
  if (dailyMatch === null || !D.matchups[dailyMatch]) {
    const i = D.matchups.findIndex(m => m.a === mine || m.b === mine);
    dailyMatch = i >= 0 ? i : 0;
  }
  if (dailyDay === null) {
    const k = W.final.indexOf(false);
    dailyDay = k >= 0 ? k : W.days.length - 1;
  }
  return W;
}
const dayMonth = iso => {
  const [y, mo, d] = String(iso).split('-').map(Number);
  if (!y) return '';
  return `${d} ${['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][mo-1]}`;
};
function renderDaily(){
  const W = dailyState();
  if (!W) return '';
  const m = D.matchups[dailyMatch];
  const A = W.teams[m.a], B = W.teams[m.b];
  if (!A || !B) return '';
  const n = W.days.length, k = dailyDay, isFinal = W.final[k];
  const focusB = m.b === mine;
  const F = focusB ? B : A, O = focusB ? A : B, fName = focusB ? m.b : m.a, oName = focusB ? m.a : m.b;
  const nFinal = W.final.filter(Boolean).length;
  const lead = F.cum[k] - O.cum[k];
  const leadTxt = Math.abs(lead) < 0.5 ? `Level with` :
    `<b class="${lead < 0 ? 'lead-bad' : 'lead-good'}">${fmt(Math.abs(lead))}</b> ${lead < 0 ? 'behind' : 'ahead of'}`;
  const tonight = !isFinal && k === nFinal;
  const pl = (x) => x === null || x === undefined ? '–' : fmt(x);
  const playersTxt = isFinal ? `${pl(F.players[k])} v ${pl(O.players[k])} starts that day`
    : `about ${pl(F.players[k])} v ${pl(O.players[k])} players ${tonight ? 'playing tonight' : 'playing that day'}`;

  // Scales: x by day end (0 = start of week), y from 0 to the top of the 80% bands.
  const top = Math.max(...A.hi, ...B.hi, ...A.cum, ...B.cum, 1) * 1.04;
  const step = top > 1500 ? 500 : top > 600 ? 250 : 100;
  const X = i => i / n * 100, Y = v => 100 - Math.max(0, v) / top * 100;
  const pts = (T, from, to, key='cum') => { const o = []; for (let i = from; i <= to; i++) o.push([X(i), Y(i === 0 ? 0 : T[key][i-1])]); return o; };
  const path = p => p.map((q, i) => `${i ? 'L' : 'M'}${q[0].toFixed(2)} ${q[1].toFixed(2)}`).join(' ');
  const band = (T) => {
    if (nFinal >= n) return '';
    const up = [], dn = [];
    for (let i = nFinal; i <= n; i++) {
      const base = i === 0 ? 0 : T.cum[i-1];
      up.push([X(i), Y(i === 0 ? 0 : (i <= nFinal ? base : T.hi[i-1]))]);
      dn.push([X(i), Y(i === 0 ? 0 : (i <= nFinal ? base : T.lo[i-1]))]);
    }
    return path(up.concat(dn.reverse())) + ' Z';
  };
  const lines = (T, cls) => `${nFinal > 0 ? `<path class="ln ${cls}" vector-effect="non-scaling-stroke" d="${path(pts(T, 0, nFinal))}"/>` : ''}
    ${nFinal < n ? `<path class="ln proj ${cls}" vector-effect="non-scaling-stroke" d="${path(pts(T, nFinal, n))}"/>` : ''}`;
  const ticks = []; for (let v = step; v < top; v += step) ticks.push(v);
  const svg = `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      ${nFinal > 0 ? `<rect class="past" x="0" y="0" width="${X(nFinal)}" height="100"/>` : ''}
      <g class="grid">${ticks.map(v => `<line vector-effect="non-scaling-stroke" x1="0" x2="100" y1="${Y(v)}" y2="${Y(v)}"/>`).join('')}
        <line vector-effect="non-scaling-stroke" x1="0" x2="100" y1="100" y2="100"/></g>
      <path class="band-a" d="${band(A)}"/><path class="band-b" d="${band(B)}"/>
      ${nFinal > 0 && nFinal < n ? `<line class="today" vector-effect="non-scaling-stroke" x1="${X(nFinal)}" x2="${X(nFinal)}" y1="0" y2="100"/>` : ''}
      <line class="selline" vector-effect="non-scaling-stroke" x1="${X(k+1)}" x2="${X(k+1)}" y1="0" y2="100"/>
      ${lines(A, 'a')}${lines(B, 'b')}
    </svg>`;
  const dots = (T, cls) => T.cum.map((v, i) => `<span class="dot ${cls}${W.final[i] ? '' : ' proj'}${i === k ? ' sel' : ''}" style="left:${X(i+1)}%;top:${Y(v)}%"></span>`).join('');
  const hits = W.days.map((d, i) => `<button type="button" class="hit" data-dday="${i}" aria-pressed="${i===k}"
      style="left:${X(i)}%;width:${100/n}%" aria-label="${esc(day(d))}: ${esc(m.a)} ${fmt(A.cum[i])}, ${esc(m.b)} ${fmt(B.cum[i])}${W.final[i] ? '' : ' projected'}"></button>`).join('');
  const label = nFinal > 0 && nFinal < n ? `<span class="tlab" style="left:${X(nFinal)}%">${nFinal === n ? '' : 'Today'}</span>` : '';
  const opts = D.matchups.map((x, i) => `<option value="${i}"${i === dailyMatch ? ' selected' : ''}>${esc(x.a)} v ${esc(x.b)}</option>`).join('');
  const rows = W.days.map((d, i) => `<tr class="${i===k?'on':''}"><td class="l">${esc(day(d).slice(0,3))} ${esc(dayMonth(W.dates[i]))}</td>
      <td class="${W.final[i]?'':'proj'}">${fmt(A.pts[i],1)}</td><td class="${W.final[i]?'':'proj'}">${fmt(B.pts[i],1)}</td>
      <td>${fmt(A.cum[i])} – ${fmt(B.cum[i])}</td></tr>`).join('');

  return `<section class="daily" id="daily" aria-label="Day by day projection">
    <div class="dhead">
      <div>
        <p class="kicker">Week ${esc((D.meta||{}).matchup_period ?? '')} · ${esc(day(W.days[k]).slice(0,3))} ${esc(dayMonth(W.dates[k]))} · ${isFinal ? 'Final' : 'Projected'}</p>
        <p class="dbig"><span class="n num" style="color:${focusB ? 'var(--ink)' : 'var(--ink)'}">${fmt(F.cum[k])}</span><span class="by">${k === n-1 ? (isFinal ? 'final' : 'projected final') : `after ${esc(day(W.days[k]))}`}</span></p>
        <p class="dsub">${esc(fName)} · ${leadTxt} <b>${esc(oName)}</b> <span class="num">${fmt(O.cum[k])}</span> · ${playersTxt}</p>
      </div>
      <label class="dpick">Matchup<select id="daily-pick">${opts}</select></label>
    </div>
    <div class="dkey"><span><i class="ka"></i>${esc(m.a)}</span><span><i class="kb"></i>${esc(m.b)}</span>
      ${nFinal < n ? `<span><i class="kp"></i>Projected</span><span><i class="kr" style="background:color-mix(in srgb,var(--a) 20%,transparent)"></i>80% range</span>` : ''}</div>
    <div class="dchart">${svg}${ticks.map(v => `<span class="ylab num" style="top:${Y(v)}%">${fmt(v)}</span>`).join('')}
      ${label}${dots(A,'a')}${dots(B,'b')}${hits}</div>
    <div class="dx">${W.days.map((d, i) => `<span class="${i===k?'on':''}" style="left:${X(i+1)}%">${esc(W.days.length > 7 ? day(d).slice(0,1) : day(d).slice(0,3))}</span>`).join('')}</div>
    <details><summary>Points each day</summary>
      <div class="tablewrap"><table class="num tight"><thead><tr><th scope="col" class="l">Day</th><th scope="col">${esc(m.a)}</th><th scope="col">${esc(m.b)}</th><th scope="col">Running total</th></tr></thead><tbody>${rows}</tbody></table></div>
      <p class="note">Finished days are ESPN's actual scores; the rest (in italics) are the simulation's average, including expected pickups, so the line ends at the projected final. The shaded band is an 80% range that widens as more games are still to be played.</p>
    </details>
  </section>`;
}
function bindDaily(){
  const el = document.getElementById('daily');
  if (!el) return;
  const redraw = (keepFocus) => {
    const open = el.querySelector('details')?.open;
    el.outerHTML = renderDaily();
    if (open) document.querySelector('#daily details').open = true;
    bindDaily();
    if (keepFocus !== undefined) document.querySelector(`#daily [data-dday="${keepFocus}"]`)?.focus();
  };
  el.querySelectorAll('[data-dday]').forEach(b => b.addEventListener('click', () => { dailyDay = +b.dataset.dday; redraw(dailyDay); }));
  el.querySelector('#daily-pick')?.addEventListener('change', e => { dailyMatch = +e.target.value; redraw(); });
}
function renderMatchups(){
  if (!D.matchups.length) return `<h2>Matchups</h2><p class="empty">Matchups appear after the ESPN matchup download runs this week.</p>`;
  const weekDone = !((D.meta || {}).simulated_days || []).length;
  const ms = [...D.matchups].sort((x,y) => ((y.a===mine||y.b===mine) - (x.a===mine||x.b===mine)));
  const card = m => {
    const ta = team[m.a] || {}, tb = team[m.b] || {};
    const aw = Math.max(m.aWin || 0, 0), bw = Math.max(m.bWin || 0, 0), tot = aw + bw || 1;
    const aFav = aw >= bw, fav = aFav ? m.a : m.b;
    const lo = aFav ? m.marginLo : -m.marginHi, hi = aFav ? m.marginHi : -m.marginLo;
    const side = v => v >= 0 ? `winning by ${fmt(Math.abs(v))}` : `losing by ${fmt(Math.abs(v))}`;
    return `<article class="match${(m.a===mine||m.b===mine) ? ' mine' : ''}" aria-label="${esc(m.a)} versus ${esc(m.b)}">
      <div class="names"><span>${esc(m.a)}${aw < .24 ? ` <span class="small num">${pct(aw)}</span>` : ''}</span><span>${bw < .24 ? `<span class="small num">${pct(bw)}</span> ` : ''}${esc(m.b)}</span></div>
      <div class="tug" role="img" aria-label="${esc(m.a)} ${pct(aw)} to win, ${esc(m.b)} ${pct(bw)} to win">
        <div class="sa num" style="flex-basis:${aw/tot*100}%">${aw >= .24 ? pct(aw) : ''}</div>
        <div class="sb num" style="flex-basis:${bw/tot*100}%">${bw >= .24 ? pct(bw) : ''}</div>
        <div class="mid"></div>
      </div>
      <div class="facts num">
        <span class="v">${fmt(ta.toDate,1)}</span><span class="k">Points so far</span><span class="v r">${fmt(tb.toDate,1)}</span>
        <span class="v">${fmt(ta.final)}</span><span class="k">Projected final</span><span class="v r">${fmt(tb.final)}</span>
        ${(() => { const pa = pppNow(ta), pb = pppNow(tb), last = pa.last && pb.last;
          return `<span class="v">${fmt(pa.v,1)}</span><span class="k">${last ? 'PPP last week' : 'PPP so far'}</span><span class="v r">${fmt(pb.v,1)}</span>`; })()}
        <span class="v">${fmt(ta.pppRest,1)}</span><span class="k">PPP rest of week</span><span class="v r">${fmt(tb.pppRest,1)}</span>
      </div>
      <p class="verdict">${weekDone
        ? (Math.abs(m.margin || 0) < 0.05 ? `<b>Tied</b> at ${fmt(ta.toDate,1)}.` : `<b>${esc(fav)} won</b> by ${fmt(Math.abs(m.margin || 0),1)} points.`)
        : `<b>${esc(fav)} ${pct(Math.max(aw,bw))} to win</b>, by about ${fmt(Math.abs(m.margin || 0))} points. In 80% of simulations they finish between ${side(lo)} and ${side(hi)}.`}</p>
      ${(D.daily || {}).days ? `<button type="button" class="daybtn" data-dmatch="${D.matchups.indexOf(m)}">Day by day</button>` : ''}
    </article>`;
  };
  return `<h2>Matchups</h2><p class="lede">${weekDone ? "This week is complete: these are ESPN's final scores. The next week's forecast starts once ESPN moves to the new week." : "Win chance is the share of simulations each team finished ahead. Finished days use ESPN's actual scores."}</p>
    ${renderDaily()}
    <div class="grid">${ms.map(card).join('')}</div>
    <p class="note">PPP is points per player: fantasy points divided by games played by players in the active lineup.</p>`;
}

function renderTeams(){
  const win = {}; D.matchups.forEach(m => { win[m.a] = m.aWin; win[m.b] = m.bWin; });
  const rows = [...D.teams].sort((a,b) => (b.final||0) - (a.final||0));
  const hasPick = rows.some(t => t.pickups !== null && t.pickups !== undefined);
  return `<h2>Teams</h2><p class="lede">Every team's projected weekly total, ranked. ${(D.meta||{}).pickups_in_forecast === false ? "Projections use each team's current roster; pickups aren't added in" : 'Projections assume each manager makes their usual number of pickups'}${hasPick ? '; the From pickups column shows how many points those expected pickups add compared with keeping the current roster' : ''}.</p>
  <div class="tablewrap"><table class="num tight"><thead><tr>
    <th scope="col">Team</th><th scope="col">Projected</th>${hasPick ? '<th scope="col">From pickups</th>' : ''}<th scope="col" class="opt">80% range</th><th scope="col">Win chance</th>
    <th scope="col" class="opt">Points so far</th><th scope="col" class="opt">Starts so far</th><th scope="col">PPP so far</th>
    <th scope="col" class="opt">Starts left</th><th scope="col">PPP rest of week</th></tr></thead><tbody>${
    rows.map(t => `<tr class="${t.name===mine?'mine':''}"><td>${esc(t.name)}</td><td class="big">${fmt(t.final)}</td>${hasPick ? `<td>${t.pickups === null || t.pickups === undefined ? '–' : (Math.abs(t.pickups) < 0.5 ? '0' : signed(t.pickups, 0))}</td>` : ''}
      <td class="opt">${fmt(t.p10)} to ${fmt(t.p90)}</td><td>${pct(win[t.name])}</td><td class="opt">${fmt(t.toDate,1)}</td><td class="opt">${fmt(t.startsToDate)}</td>
      <td>${(() => { const p = pppNow(t); return p.last ? `${fmt(p.v,1)}<span class="sub">last wk</span>` : fmt(p.v,1); })()}</td><td class="opt">${fmt(t.startsRest,1)}</td><td>${fmt(t.pppRest,1)}</td></tr>`).join('')
  }</tbody></table></div>`;
}

let playerFilter = 'all';
function renderTopPlayers(){
  if (!D.topPlayers.length) return `<h2>Top players</h2><p class="empty">Daily projections appear once the week's remaining games are simulated.</p>`;
  const list = D.topPlayers.filter(p => playerFilter === 'all' ? true : playerFilter === 'fa' ? p.fa : !!p.owner).slice(0, 30);
  const btn = (k, label) => `<button type="button" data-filter="${k}" aria-pressed="${playerFilter===k}">${label}</button>`;
  return `<h2>${esc(day(nd))}'s top players</h2>
    <p class="lede">Projected fantasy points for ${esc(day(nd))}, including the chance each player sits out.</p>
    <div class="seg" role="group" aria-label="Show players">${btn('all','All players')}${btn('rostered','Rostered')}${btn('fa','Free agents')}</div>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Player</th>
      <th scope="col" class="l opt">Fantasy team</th><th scope="col">Projected</th>
      <th scope="col" class="opt">If he plays</th><th scope="col" class="opt">Chance to play</th></tr></thead><tbody>${
      list.map((p,i) => `<tr class="${p.owner && p.owner===mine?'mine':''}"><td class="rank">${i+1}</td>
        <td class="l">${esc(p.name)}${statusChip(p.status)}<span class="sub">${esc(p.pos.replace(/\/UTIL$/,''))}, ${esc(p.nba)} vs ${esc(p.opp)}</span><span class="sub only-sm">${p.fa ? 'Free agent' : esc(p.owner)}</span></td>
        <td class="l wrapcell opt">${p.fa ? '<span class="chip fa" style="margin-left:0">Free agent</span>' : esc(p.owner)}</td>
        <td class="big">${fmt(p.proj,1)}</td><td class="opt">${fmt(p.ifPlays,1)}</td><td class="opt">${pct(p.play)}</td></tr>`).join('')
    }</tbody></table></div>`;
}

function renderTopTeams(){
  if (!D.topTeams.length) return `<h2>Top teams</h2><p class="empty">Daily team projections appear once the week's remaining games are simulated.</p>`;
  const max = Math.max(...D.topTeams.map(t => t.proj || 0), 1);
  const opp = {}; D.matchups.forEach(m => { opp[m.a] = m.b; opp[m.b] = m.a; });
  const by = Object.fromEntries(D.topTeams.map(t => [t.name, t.proj]));
  return `<h2>${esc(day(nd))}'s top teams</h2>
    <p class="lede">Each fantasy team's projected points for ${esc(day(nd))} alone, from its current roster with its best lineup. Free agents a team might pick up aren't included.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Team</th>
      <th scope="col" class="l" style="width:40%">Projected points</th><th scope="col">Points</th><th scope="col" class="l">Opponent</th><th scope="col">Opponent points</th></tr></thead><tbody>${
      D.topTeams.map((t,i) => `<tr class="${t.name===mine?'mine':''}"><td class="rank">${i+1}</td><td class="l">${esc(t.name)}</td>
        <td class="l"><div class="bar"><i style="width:${(t.proj||0)/max*100}%"></i></div></td>
        <td class="big">${fmt(t.proj)}</td><td class="l">${esc(opp[t.name] || '')}</td><td>${fmt(by[opp[t.name]])}</td></tr>`).join('')
    }</tbody></table></div>`;
}

function renderFreeAgents(){
  if (!D.freeAgents.length) return `<h2>Free agents</h2><p class="empty">No free-agent projections in this run.</p>`;
  return `<h2>Free agents</h2>
    <p class="lede">Unrostered players ranked by projected fantasy points over the rest of this week. Games, minutes, injuries and matchups are all simulated.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Player</th>
      <th scope="col">Games left</th><th scope="col">Rest of week</th><th scope="col" class="opt">Per game</th>
      <th scope="col" class="opt">${esc(day(nd))}</th><th scope="col" class="opt">ESPN avg</th></tr></thead><tbody>${
      D.freeAgents.map((p,i) => `<tr><td class="rank">${i+1}</td>
        <td class="l">${esc(p.name)}${statusChip(p.status)}<span class="sub">${esc(p.pos.replace(/\/UTIL$/,''))}, ${esc(p.nba)}</span></td>
        <td>${p.games}</td><td class="big">${fmt(p.rest,1)}</td><td class="opt">${fmt(p.perGame,1)}</td>
        <td class="opt">${fmt(p.next,1)}</td><td class="opt">${fmt(p.espn,1)}</td></tr>`).join('')
    }</tbody></table></div>`;
}

/* ---------- Season ---------- */
const ordinal = n => { const v = Math.round(n), s = ['th','st','nd','rd'], m = v % 100; return v + (s[(m-20)%10] || s[m] || s[0]); };
function renderSeason(){
  const S = D.season || {}, M = S.meta || {}, T = S.teams || [];
  if (!T.length) return `<h2>Season forecast</h2><p class="empty">${M.status === 'regular_season_over'
    ? 'The regular season is over.' : 'The season forecast appears after the next update.'}</p>`;
  const P = M.playoff_teams, byes = M.byes || 0, n = T.length;
  const tb = M.tiebreak === 'h2h' ? 'head-to-head record' : 'points for';
  const rec = t => `${t.w}-${t.l}${t.t ? '-' + t.t : ''}`;
  const prec = t => `${fmt(t.pw,1)}-${fmt(t.pl,1)}${t.pt >= .05 ? '-' + fmt(t.pt,1) : ''}`;
  let html = `<h2>Season forecast</h2>
    <p class="lede">The rest of the regular season played out ${fmt(M.sims)} times: this week from the full simulation, then ${M.weeks_left_after_this} more week${M.weeks_left_after_this === 1 ? '' : 's'} from a simpler weekly model. The top ${P} make the playoffs${byes ? (M.conference_byes ? `, and each conference's best record gets a first-round bye` : `, and the top ${byes} get a first-round bye`) : ''}. Ties in the standings go to ${tb}.</p>
    <div class="tablewrap"><table class="num tight"><thead><tr><th scope="col" class="rank opt">#</th><th scope="col" class="l">Team</th>
      <th scope="col" class="opt">Record</th><th scope="col" class="opt">Projected</th><th scope="col">Playoffs</th>${byes ? '<th scope="col" class="opt">Bye</th>' : ''}
      <th scope="col" class="opt">Final</th><th scope="col">Title</th><th scope="col">Cage chance</th><th scope="col" class="opt">Avg finish</th>
      <th scope="col" class="l opt">Finishing position</th></tr></thead><tbody>${
      T.map((t,i) => `<tr class="${t.name===mine?'mine':''}"><td class="rank opt">${i+1}</td>
        <td class="l wrapcell">${who(t.name, t.manager)}<span class="sub only-sm">${rec(t)}, projected ${prec(t)}</span></td>
        <td class="opt">${rec(t)}<span class="sub">${fmt(t.pf)} PF</span></td>
        <td class="opt">${prec(t)}<span class="sub opt">${fmt(t.wlo)} to ${fmt(t.whi)} wins</span></td>
        <td class="big">${pct(t.playoff)}</td>${byes ? `<td class="opt">${pct(t.bye)}</td>` : ''}
        <td class="opt">${pct(t.final)}</td><td class="big">${pct(t.title)}</td>
        <td class="${(t.last || 0) >= 0.1 ? 'wl-l' : ''}">${pct(t.last)}</td><td class="opt">${ordinal(t.finish)}</td>
        <td class="l opt"><div class="seeds" role="img" aria-label="${esc(t.name)} finishing-position chances: ${t.seeds.map((p,k) => `${ordinal(k+1)} ${pct(p)}`).join(', ')}">${
          t.seeds.map((p,k) => `<i class="${k === P ? 'cut' : ''}" style="opacity:${Math.max(0.06, Math.min(1, (p||0)*2.5)).toFixed(2)}" title="${ordinal(k+1)}: ${pct(p)}"></i>`).join('')}</div></td></tr>`).join('')
    }</tbody></table></div>
    <p class="note">Projected record includes this week. <b>Cage chance</b> is the chance of finishing last in the regular season. The finishing-position strip is darker where a finish is more likely; the gap marks the playoff line. Playoff rounds are played out the same way, using each team's projected scores for the playoff weeks.</p>`;
  const name = mine || T[0].name, wk = (S.weeks || {})[name] || [];
  html += `<h2 class="subhead">${esc(name)}: the weeks ahead</h2>`;
  if (!mine) html += `<p class="lede">Choose your team at the top of the page to see its schedule here.</p>`;
  html += wk.length ? `<div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Week</th><th scope="col" class="l">Opponent</th>
      <th scope="col" class="opt">Projected</th><th scope="col" class="opt">Opponent</th><th scope="col">Win chance</th></tr></thead><tbody>${
      wk.slice(0, 8).map(w => `<tr><td class="l">Week ${w.mp}<span class="sub">${esc(dateLabel(w.start))} to ${esc(dateLabel(w.end))}</span></td>
        <td class="l wrapcell">${esc(w.opp)}<span class="sub only-sm">${fmt(w.mean)} vs ${fmt(w.oppMean)}</span></td><td class="opt">${fmt(w.mean)}</td><td class="opt">${fmt(w.oppMean)}</td>
        <td class="big ${w.win >= .6 ? 'good' : w.win <= .4 ? 'bad' : ''}">${pct(w.win)}</td></tr>`).join('')
    }</tbody></table></div>
    <p class="note">Future weeks use current rosters, each player's projected score, the NBA schedule (games per week matter) and ESPN's injury return dates. They're less certain the further out they are, since rosters and form change.</p>`
    : `<p class="empty">No future regular-season weeks.</p>`;
  html += renderTitleRun(S);
  return html;
}

// One simulated season in which the chosen team wins the title: every matchup, the final
// standings and the bracket.
let titleRunTeam = null;
function renderTitleRun(S){
  const TR = S.titleRuns || {}, order = TR.order || [];
  if (!order.length) return '';
  const nm = k => (TR.short || {})[k] || (TR.names || {})[k] || k;
  const full = k => (TR.names || {})[k] || k;
  const mineId = order.find(k => full(k) === mine);
  if (!titleRunTeam || !TR.runs[titleRunTeam]) titleRunTeam = mineId || order[0];
  const R = TR.runs[titleRunTeam], me = titleRunTeam;
  const T = Object.fromEntries((S.teams || []).map(t => [t.name, t]));
  const stand = R.standings || [], seedOf = Object.fromEntries(stand.map(x => [x[0], x[5]]));
  const P = (S.meta || {}).playoff_teams || 6;
  const meRow = stand.find(x => x[0] === me) || [];
  const game = (a, b, sa, sb) => {
    const aw = sa > sb, bw = sb > sa, hl = a === me || b === me;
    return `<div class="trg${hl ? ' me' : ''}"><span class="${aw ? 'w' : ''}">${esc(nm(a))}</span><b class="${aw ? 'w' : ''}">${fmt(sa)}</b>
      <b class="${bw ? 'w' : ''}">${fmt(sb)}</b><span class="r ${bw ? 'w' : ''}">${esc(nm(b))}</span></div>`;
  };
  const range = (a, b) => `${esc(dateLabel(a))} to ${esc(dateLabel(b))}`;
  let h = `<h2 class="subhead">How each team could win it</h2>
    <p class="lede">One season picked at random from the ${fmt(TR.sims)} simulated seasons in which this team wins the title: every matchup's score in every remaining week, where everyone finishes, and the playoffs. It's one possible path, not a prediction.</p>
    <div class="controls"><label class="sr-only" for="tr-team">Team</label><select id="tr-team">${order.map(k =>
      `<option value="${esc(k)}"${k === me ? ' selected' : ''}>${esc(nm(k))} · ${esc(full(k))} (${pct((T[full(k)] || {}).title)} title chance)</option>`).join('')}</select></div>
    <p class="trsum"><b>${esc(nm(me))}</b> wins the title in ${fmt(R.titles)} of ${fmt(TR.sims)} seasons. In this one: ${meRow[1]}-${meRow[2]}${meRow[3] ? '-' + meRow[3] : ''}, seed ${meRow[5]}.</p>
    <div class="trweeks">${(R.weeks || []).map(w => `<div class="trwk"><h3>Week ${w.mp}${w.current ? ' (this week)' : ''}<span>${range(w.start, w.end)}</span></h3>${
        w.games.map(g => game(g[0], g[1], g[2], g[3])).join('')}</div>`).join('')}</div>
    <h3 class="trh">Final standings in this season</h3>
    <div class="tablewrap"><table class="num tight"><thead><tr><th scope="col" class="rank">Seed</th><th scope="col" class="l">Team</th>
      <th scope="col">Record</th><th scope="col" class="opt">Points for</th></tr></thead><tbody>${stand.map(x =>
      `<tr class="${x[0] === me ? 'mine' : ''}${x[5] === P ? ' cutline' : ''}"><td class="rank">${x[5]}</td><td class="l">${esc(nm(x[0]))}<span class="sub">${esc(full(x[0]))}</span></td>
        <td>${x[1]}-${x[2]}${x[3] ? '-' + x[3] : ''}</td><td class="opt">${fmt(x[4])}</td></tr>`).join('')}</tbody></table></div>
    <h3 class="trh">Playoffs</h3>
    <div class="trweeks">${(R.playoffs || []).map(p => `<div class="trwk"><h3>${esc(p.round)} · week ${p.mp}<span>${range(p.start, p.end)}</span></h3>${
        p.games.map(g => g[1] === null || g[0] === null
          ? `<div class="trg bye${(g[0] || g[1]) === me ? ' me' : ''}"><span>${esc(nm(g[0] || g[1]))} (${seedOf[g[0] || g[1]]})</span><em>bye</em></div>`
          : game(g[0], g[1], g[2], g[3]).replace(`>${esc(nm(g[0]))}<`, `>${esc(nm(g[0]))} (${seedOf[g[0]]})<`).replace(`>${esc(nm(g[1]))}<`, `>${esc(nm(g[1]))} (${seedOf[g[1]]})<`)).join('')}</div>`).join('')}</div>
    <p class="note">Bold scores won. Seeds in brackets.${(S.meta || {}).conference_byes ? " Seeds 1 and 2 (the byes) go to each conference's best record, so a team can be seeded above a better record." : ''} Scores are whole fantasy points from the season simulation, so this week includes the points already scored.</p>`;
  return h;
}
function bindSeason(){
  const el = document.getElementById('tr-team');
  if (el) el.addEventListener('change', e => {
    titleRunTeam = e.target.value;
    const panel = document.getElementById('panel-season'), y = window.scrollY;
    panel.innerHTML = renderSeason(); bindSeason();
    const t = document.getElementById('tr-team'); if (t) { t.focus(); window.scrollTo(0, y); }
  });
}

/* ---------- History ---------- */
const shortDate = d => { const x = new Date(d + 'T12:00:00'); return isNaN(x) ? d : x.toLocaleDateString('en-AU', {day:'numeric', month:'short', year:'numeric'}); };
let histScope = 'All seasons', histCat = 'game', histMode = 'played', leagueSeason = null, h2hMgr = null;
const CAT_LABEL = {game:'Best games', half:'Best halves', quarter:'Best quarters', worst:'Worst games'};
function renderHistory(){
  const H = D.history || {}, N = H.nba, L = H.league;
  let html = `<h2>NBA fantasy records</h2>`;
  if (!N) html += `<p class="empty">NBA records appear after the next update.</p>`;
  else {
    const scopes = ['All seasons', ...(N.seasons || [])];
    const M = (N.modes || {})[histMode] || {};
    if (!M[histScope]) histScope = 'All seasons';
    const S = M[histScope] || {}, list = S[histCat] || [];
    const altLabel = histMode === 'played' ? `<span class="opt">Today's scoring</span><span class="only-sm">Today</span>`
                                           : `<span class="opt">At the time</span><span class="only-sm">Then</span>`;
    html += `<p class="lede">Every NBA player's games since 2023-24, regular season and playoffs. Until 2023-24 the league also gave +2 for each free throw made and −1 for each attempt. "At the time" scores each game the way the league scored it that season, and "Today's scoring" uses the current rules for every season. Each list shows the other score alongside for comparison. Halves are quarters 1–2 and 3–4; overtime counts toward the game only.</p>
      <div class="controls"><label class="sr-only" for="hist-scope">Season</label>
        <select id="hist-scope">${scopes.map(x => `<option${x === histScope ? ' selected' : ''}>${esc(x)}</option>`).join('')}</select>
        <div class="seg" role="group" aria-label="Scoring">${[['played','At the time'],['today',"Today's scoring"]].map(([k,v]) => `<button type="button" data-mode="${k}" aria-pressed="${k === histMode}">${v}</button>`).join('')}</div>
        <div class="seg" role="group" aria-label="Record type">${Object.entries(CAT_LABEL).map(([k,v]) => `<button type="button" data-cat="${k}" aria-pressed="${k === histCat}">${v}</button>`).join('')}</div></div>
      <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Player</th>
        <th scope="col">FP</th><th scope="col">${altLabel}</th>${histCat === 'half' || histCat === 'quarter' ? '<th scope="col" class="l opt">Part</th>' : ''}
        <th scope="col" class="l opt">Game</th><th scope="col" class="l opt">Date</th></tr></thead><tbody>${
        list.map((r,i) => `<tr><td class="rank">${i+1}</td><td class="l">${esc(r.player)}<span class="sub">${esc(r.team)} vs ${esc(r.opp)}${histCat === 'half' || histCat === 'quarter' ? `<span class="only-sm">${esc(r.part)}</span>` : ''}${r.playoffs ? ' · Playoffs' : ''}${r.old ? ' · Old scoring' : ''}<span class="only-sm">${esc(shortDate(r.date))}</span></span></td>
          <td class="big">${fmt(r.fp)}</td><td class="${r.alt === r.fp ? 'muted' : (r.alt > r.fp ? 'wl-w' : 'wl-l')}">${r.alt === r.fp ? 'Same' : (r.alt > r.fp ? '+' : '−') + fmt(Math.abs(r.alt - r.fp)) + `<span class="sub">${fmt(r.alt)}</span>`}</td>${histCat === 'half' || histCat === 'quarter' ? `<td class="l opt">${esc(r.part)}</td>` : ''}
          <td class="l opt wrapcell">${esc(r.line)}</td><td class="l opt">${esc(dateLabel(r.date))}<span class="sub">${esc(r.season)}</span></td></tr>`).join('')
      }</tbody></table></div>
      <p class="note">${fmt(S.games)} NBA games. The second column shows how much more (green) or less (red) the same performance scores under the other rules. ${histCat === 'half' || histCat === 'quarter' ? 'The Game column is the full-game line. ' : ''}Built from NBA play-by-play: totals match official box scores in 99.6% of player-games; the rest differ by a late stat correction.</p>`;
  }

  html += `<h2 class="subhead">League history</h2>`;
  if (!L) return html + `<p class="empty">League history appears after the next update.</p>`;
  const nameCell = r => `${esc(r.manager)}${r.team ? `<span class="sub">${esc(r.team)}</span>` : '<span class="sub">Former manager</span>'}`;
  html += `<p class="lede">Every week since 2024-25, when the league went to 12 teams, from the league spreadsheets and, for this season, ESPN. Standings and averages are regular season only. Week-score records count weeks of about normal length, leaving out short NBA Cup weeks and long All-Star weeks; the any-length record is shown separately.</p>
    <div class="records">${L.records.map(r => `<div class="rec"><div class="lab">${esc(r.label)}</div>
      <div class="val num">${r.unit === 'PPP' ? fmt(r.value,2) : fmt(r.value,0)}<small>${r.unit === 'PPP' ? 'PPP' : 'pts'}</small></div>
      <div class="who">${esc(r.manager)}${r.team ? ` · ${esc(r.team)}` : ''}</div><div class="when">${esc(r.when)}${r.note ? ` · ${esc(r.note)}` : ` · vs ${esc(r.opponent)}`}</div></div>`).join('')}</div>

    <h2 class="subhead">All-time standings</h2>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Manager</th>
      <th scope="col" class="opt">Seasons</th><th scope="col">Record</th><th scope="col">Win %</th><th scope="col" class="opt">Avg week</th><th scope="col">PPP</th></tr></thead><tbody>${
      L.allTime.map((r,i) => `<tr class="${r.team && r.team === mine ? 'mine' : ''}"><td class="rank">${i+1}</td><td class="l">${nameCell(r)}</td><td class="opt">${r.seasons}</td>
        <td>${r.w}-${r.l}${r.t ? '-' + r.t : ''}</td><td class="big">${fmt(r.pct*100,1)}%</td><td class="opt">${fmt(r.avg)}</td><td>${fmt(r.ppp,2)}</td></tr>`).join('')
    }</tbody></table></div>`;

  const seasons = Object.keys(L.seasons);
  if (!leagueSeason || !L.seasons[leagueSeason]) leagueSeason = seasons[0];
  const SS = L.seasons[leagueSeason];
  html += `<h2 class="subhead">Season standings</h2>
    <div class="controls"><label class="sr-only" for="league-season">Season</label>
      <select id="league-season">${seasons.map(x => `<option${x === leagueSeason ? ' selected' : ''}>${esc(x)}</option>`).join('')}</select>
      <span class="small">${SS.weeks} regular-season weeks</span></div>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Manager</th>
      <th scope="col">Record</th><th scope="col">Points for</th><th scope="col" class="opt">Avg week</th><th scope="col">PPP</th></tr></thead><tbody>${
      SS.rows.map(r => `<tr class="${r.team && r.team === mine ? 'mine' : ''}"><td class="rank">${r.rank}</td><td class="l">${nameCell(r)}</td>
        <td>${r.w}-${r.l}${r.t ? '-' + r.t : ''}</td><td>${fmt(r.pf)}</td><td class="opt">${fmt(r.avg)}</td><td>${fmt(r.ppp,2)}</td></tr>`).join('')
    }</tbody></table></div>`;

  html += `<h2 class="subhead">Highest-scoring weeks</h2>
    <p class="lede">All weeks, any length. The long All-Star week (week 17) gives teams many more starts, so it's marked.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Manager</th>
      <th scope="col">Points</th><th scope="col" class="opt">PPP</th><th scope="col" class="l">Week</th></tr></thead><tbody>${
      L.topWeeks.map((r,i) => `<tr><td class="rank">${i+1}</td><td class="l">${esc(r.manager)}<span class="sub">vs ${esc(r.opponent)}, ${r.won ? 'won' : 'lost'}</span></td>
        <td class="big">${fmt(r.points)}</td><td class="opt">${fmt(r.ppp,2)}</td><td class="l">${esc(r.season)}<span class="sub">Week ${r.week}${r.playoffs ? ', playoffs' : ''}${r.length ? ` · ${esc(r.length)} (${fmt(r.starts)} starts)` : ''}</span></td></tr>`).join('')
    }</tbody></table></div>`;

  const mgrs = Object.keys(L.h2h).sort();
  const mineMgr = (L.allTime.find(r => r.team && r.team === mine) || {}).manager;
  if (!h2hMgr || !L.h2h[h2hMgr]) h2hMgr = mineMgr || mgrs[0];
  const opp = Object.entries(L.h2h[h2hMgr] || {}).sort((a,b) => (b[1][0]-b[1][1]) - (a[1][0]-a[1][1]));
  html += `<h2 class="subhead">Head to head</h2>
    <div class="controls"><label class="sr-only" for="h2h-mgr">Manager</label>
      <select id="h2h-mgr">${mgrs.map(x => `<option${x === h2hMgr ? ' selected' : ''}>${esc(x)}</option>`).join('')}</select>
      <span class="small">Every matchup in the spreadsheets and on ESPN, playoffs included</span></div>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Opponent</th><th scope="col">Won</th><th scope="col">Lost</th><th scope="col" class="opt">Tied</th></tr></thead><tbody>${
      opp.map(([o, r]) => `<tr><td class="l">${esc(o)}</td><td class="${r[0] > r[1] ? 'wl-w' : ''}">${r[0]}</td><td class="${r[1] > r[0] ? 'wl-l' : ''}">${r[1]}</td><td class="opt">${r[2]}</td></tr>`).join('')
    }</tbody></table></div>`;
  return html;
}
function bindHistory(){
  const panel = document.getElementById('panel-history');
  const redraw = () => { panel.innerHTML = renderHistory(); bindHistory(); };
  const on = (id, fn) => { const el = document.getElementById(id); if (el) el.addEventListener('change', e => { fn(e.target.value); redraw(); }); };
  on('hist-scope', v => histScope = v);
  on('league-season', v => leagueSeason = v);
  on('h2h-mgr', v => h2hMgr = v);
  panel.querySelectorAll('.seg button[data-cat]').forEach(b => b.addEventListener('click', () => { histCat = b.dataset.cat; redraw(); }));
  panel.querySelectorAll('.seg button[data-mode]').forEach(b => b.addEventListener('click', () => { histMode = b.dataset.mode; redraw(); }));
}


/* ---------- Luck and injuries ---------- */
let luckSeason = null;
function renderLuck(){
  const I = D.injuries || {}, Lk = (D.history || {}).luck || {};
  const who = (m, t) => `${esc(m || t)}${t && m ? `<span class="sub">${esc(t)}</span>` : ''}`;
  let html = `<h2>Points lost to injuries</h2>`;
  if (!I.teams || !I.teams.length) {
    html += `<p class="empty">Appears after the next update, once full daily rosters have been downloaded.</p>`;
  } else {
    const max = Math.max(...I.teams.map(t => t.season || 0), 1);
    html += `<p class="lede">Every game a team's player missed while his NBA team played, counted only if he'd normally have started: one of that fantasy team's 10 best players by average that day, or a player they started on at least half the days he played for them. Each game counts his average this season (blended with last season's while he has played only a few games) minus ${fmt(I.replacement, 1)}, what a fill-in starter has scored on average this season, the same whether he sat on the bench, in the lineup or on IR. It includes every absence (injury, illness, rest), from ${fmt(I.days)} finished days. A player dropped while out (he missed his NBA team's next game) stays counted against the team that dropped him until he plays again or another team picks him up, so season-ending injuries keep counting; those players are marked *.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Team</th><th scope="col">This week</th><th scope="col">Season</th><th scope="col" class="l opt"></th><th scope="col" class="opt">Games missed</th><th scope="col" class="l opt">Cost them most</th></tr></thead><tbody>${
      I.teams.map(t => `<tr class="${t.team === mine ? 'mine' : ''}"><td class="l">${who(t.manager, t.team)}${t.players[0] ? `<span class="sub only-sm">Most: ${esc(t.players[0].name)} ${fmt(t.players[0].lost)}</span>` : ''}</td>
        <td>${fmt(t.week)}<span class="sub">${t.weekGames} game${t.weekGames === 1 ? '' : 's'}</span></td><td class="big">${fmt(t.season)}<span class="sub only-sm">${fmt(t.games)} games</span></td>
        <td class="l opt"><div class="bar"><i style="width:${(t.season || 0) / max * 100}%;background:var(--bad)"></i></div></td>
        <td class="opt">${fmt(t.games)}</td>
        <td class="l wrapcell opt">${t.players.slice(0, 3).map(p => `${esc(p.name)}${p.dropped ? '*' : ''} <span class="muted">${fmt(p.lost)} (${p.games})</span>`).join('<br>') || '<span class="muted">None</span>'}</td></tr>`).join('')
    }</tbody></table></div>
    <h3 class="subhead">Costliest absences this season</h3>
    <p class="lede">Pure points lost: his average per game times the games he missed, with no replacement taken off.</p>
    <div class="tablewrap"><table class="num tight"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Player</th><th scope="col">Points lost</th><th scope="col">Games</th><th scope="col" class="opt">His average</th></tr></thead><tbody>${
      I.players.map((p, i) => `<tr><td class="rank">${i + 1}</td><td class="l">${esc(p.name)}<span class="sub">${esc(p.team)}${p.dropped ? ' · includes games after he was dropped while out' : ''}</span></td><td class="big">${fmt(p.lost)}</td><td>${p.games}</td><td class="opt">${fmt(p.avg, 1)}</td></tr>`).join('')
    }</tbody></table></div>`;
  }

  html += `<h2 class="subhead">Matchup luck</h2>`;
  if (!Lk.seasons) return html + `<p class="empty">Appears after the next update.</p>`;
  const list = Lk.seasonList || [];
  if (!luckSeason || !Lk.seasons[luckSeason]) luckSeason = list[1] || list[0];   // newest season first
  const rows = Lk.seasons[luckSeason] || [];
  html += `<p class="lede">Regular season only. <b>Expected wins</b> is how many you'd have won if each week you'd played every other team: a week where you outscored 8 of the 11 is worth 0.73 wins. <b>Luck</b> is actual wins minus expected wins. <b>Opponents vs average</b> is how much more than that week's league average your opponents scored. An <b>unlucky loss</b> is a loss with one of the week's top 4 scores; a <b>lucky win</b> is a win with a bottom-4 score.</p>
    <div class="controls"><label class="sr-only" for="luck-season">Season</label><select id="luck-season">${list.map(x => `<option${x === luckSeason ? ' selected' : ''}>${esc(x)}</option>`).join('')}</select></div>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Manager</th><th scope="col">Record</th><th scope="col" class="opt">Expected wins</th><th scope="col">Luck</th><th scope="col" class="opt">Opponents vs average</th><th scope="col" class="opt">Unlucky losses</th><th scope="col" class="opt">Lucky wins</th></tr></thead><tbody>${
      rows.map(r => `<tr class="${r.team && r.team === mine ? 'mine' : ''}"><td class="l">${who(r.manager, r.team)}</td><td>${r.w}-${r.l}${r.t ? '-' + r.t : ''}</td>
        <td class="opt">${fmt(r.expW, 1)}<span class="sub">${pct(r.allPlay)} all-play</span></td>
        <td class="big ${r.luck > 0.25 ? 'wl-w' : r.luck < -0.25 ? 'wl-l' : ''}">${signed(r.luck, 1)}<span class="sub only-sm">${fmt(r.expW, 1)} expected</span></td>
        <td class="opt ${r.oppVsAvg > 0 ? 'wl-l' : 'wl-w'}">${signed(r.oppVsAvg, 0)}<span class="sub">a week</span></td>
        <td class="opt">${r.unlucky}</td><td class="opt">${r.lucky}</td></tr>`).join('')
    }</tbody></table></div>`;

  if ((Lk.vsForecast || []).length) {
    html += `<h3 class="subhead">Against the Monday forecast</h3>
      <p class="lede">How each team's real weekly total compared with this site's forecast at the start of the week, this season.</p>
      <div class="tablewrap"><table class="num tight"><thead><tr><th scope="col" class="l">Manager</th><th scope="col">Weeks</th><th scope="col">Average</th><th scope="col" class="opt">Best</th><th scope="col" class="opt">Worst</th></tr></thead><tbody>${
        Lk.vsForecast.map(r => `<tr class="${r.team && r.team === mine ? 'mine' : ''}"><td class="l">${who(r.manager, r.team)}</td><td>${r.weeks}</td>
          <td class="big ${r.avg > 0 ? 'wl-w' : 'wl-l'}">${signed(r.avg, 0)}</td><td class="opt">${signed(r.best, 0)}</td><td class="opt">${signed(r.worst, 0)}</td></tr>`).join('')
      }</tbody></table></div>`;
  }
  const wkl = (arr, title, lede) => `<h3 class="subhead">${title}</h3><p class="lede">${lede}</p>
    <div class="tablewrap"><table class="num tight"><thead><tr><th scope="col" class="l">Manager</th><th scope="col">Score</th><th scope="col" class="l">Result</th><th scope="col" class="l opt">When</th></tr></thead><tbody>${
      arr.map(r => `<tr><td class="l">${esc(r.manager)}</td><td class="big">${fmt(r.points)}<span class="sub">#${r.rank} of ${r.n}</span></td>
        <td class="l">${fmt(r.points)}–${fmt(r.opp)} vs ${esc(r.opponent)}<span class="sub only-sm">${esc(r.season)}, week ${r.week}</span></td><td class="l opt">${esc(r.season)}, week ${r.week}</td></tr>`).join('')
    }</tbody></table></div>`;
  html += wkl(Lk.unluckyLosses || [], 'Unluckiest losses', 'Losses with the best scores of their week (rank among all 12 teams that week), since 2024-25.');
  html += wkl(Lk.luckyWins || [], 'Luckiest wins', 'Wins with the worst scores of their week, since 2024-25.');
  return html;
}
function bindLuck(){
  const el = document.getElementById('luck-season');
  if (el) el.addEventListener('change', e => { luckSeason = e.target.value; document.getElementById('panel-luck').innerHTML = renderLuck(); bindLuck(); });
}
/* ---------- Model check ---------- */
function renderCheck(){
  const C = D.check || {}, sv = C.saved || {}, cal = (C.calibration || {}).weekly || {};
  let html = `<h2>How accurate is the forecast?</h2>
    <p class="lede">Every update saves what was predicted. When a week ends, the predictions are checked against ESPN's actual results, and the simulation adjusts itself if it's been consistently off.</p>`;
  if (!C.weeks_checked) {
    html += `<p class="empty">Nothing to check yet. ${sv.team_forecasts ? `${fmt(sv.team_forecasts)} team forecasts and ${fmt(sv.player_forecasts)} player forecasts have been saved${C.history_since ? ' since ' + esc(dateLabel(C.history_since)) : ''}.` : 'Forecasts are saved from the next update.'} The first results appear once this week is finished${(C.players || {}).games ? '' : ', and player results once a day of saved forecasts is complete'}.</p>`;
  }
  const byDay = C.weekly_by_day || [], mon = byDay[0];
  const P = C.players;
  const cards = [];
  if (mon) {
    cards.push({lab:`Favourite won (forecast on ${day(mon.day)})`, val: mon.favourite_won === null ? '–' : pct(mon.favourite_won), who:`${mon.team_weeks/2|0} matchups checked`});
    cards.push({lab:`Average miss on weekly totals (${day(mon.day)})`, val: fmt(mon.mean_abs_error), small:'pts', who: mon.mean_error > 0 ? `Actual scores ran ${fmt(mon.mean_error)} above the forecast on average` : `Actual scores ran ${fmt(-mon.mean_error)} below the forecast on average`});
    cards.push({lab:'80% ranges that held the result', val: pct(mon.in_80_range), who:'Should be close to 80%'});
  }
  if (P && P.ours) cards.push({lab:'Average miss per player game', val: fmt(P.ours.mae,1), small:'pts', who: P.espn && P.espn.mae !== null ? `ESPN's projection: ${fmt(P.espn.mae,1)}` : `${fmt(P.games)} games checked`});
  if (cards.length) html += `<div class="records">${cards.map(c => `<div class="rec"><div class="lab">${esc(c.lab)}</div>
    <div class="val num">${c.val}${c.small ? `<small>${c.small}</small>` : ''}</div><div class="when">${esc(c.who)}</div></div>`).join('')}</div>`;

  if (byDay.length) html += `<h2 class="subhead">Weekly forecasts by day</h2>
    <p class="lede">The same week checked from each day's forecast. Later forecasts know more, so they should do better. The Brier score measures win chances: 0 is perfect and 0.25 is a coin flip.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Forecast made</th><th scope="col">Favourite won</th>
      <th scope="col">Brier score</th><th scope="col">Average miss</th><th scope="col" class="opt">Actual minus forecast</th><th scope="col">In 80% range</th></tr></thead><tbody>${
      byDay.map(r => `<tr><td class="l">${esc(day(r.day))}<span class="sub">${r.team_weeks} team-weeks</span></td>
        <td>${r.favourite_won === null ? '–' : pct(r.favourite_won)}</td><td>${fmt(r.brier,3)}</td>
        <td>${fmt(r.mean_abs_error)}</td><td class="opt">${signed(r.mean_error,0)}</td><td>${pct(r.in_80_range)}</td></tr>`).join('')
    }</tbody></table></div>`;

  if ((C.reliability || []).length) html += `<h2 class="subhead">Do the win chances mean what they say?</h2>
    <p class="lede">All checked forecasts grouped by the win chance they gave. In a well-calibrated forecast, teams given about 70% win about 70% of the time.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Win chance given</th><th scope="col">Forecasts</th>
      <th scope="col">Average given</th><th scope="col">Actually won</th></tr></thead><tbody>${
      C.reliability.map(r => `<tr><td class="l">${esc(r.range)}</td><td>${r.n}</td><td>${pct(r.predicted)}</td><td class="big">${pct(r.actual)}</td></tr>`).join('')
    }</tbody></table></div>`;

  if (P && P.ours) {
    html += `<h2 class="subhead">Player projections</h2>
      <p class="lede">Each player's projected score for his next game against what he actually scored, for players in a fantasy lineup who played. Lower is better.</p>
      <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Projection</th><th scope="col">Average miss</th>
        <th scope="col">Bias</th><th scope="col">Games</th></tr></thead><tbody>
        <tr><td class="l">This forecast</td><td class="big">${fmt(P.ours.mae,2)}</td><td>${signed(P.ours.bias,2)}</td><td>${fmt(P.ours.n)}</td></tr>
        ${P.espn && P.espn.n ? `<tr><td class="l">ESPN's projected average</td><td>${fmt(P.espn.mae,2)}</td><td>${signed(P.espn.bias,2)}</td><td>${fmt(P.espn.n)}</td></tr>` : ''}
        ${P.season_average && P.season_average.n ? `<tr><td class="l">Season average so far</td><td>${fmt(P.season_average.mae,2)}</td><td>${signed(P.season_average.bias,2)}</td><td>${fmt(P.season_average.n)}</td></tr>` : ''}
      </tbody></table></div><p class="note">Bias is projected minus actual: positive means projections ran high.</p>`;
  }
  if ((C.season_by_horizon || []).length) html += `<h2 class="subhead">Season model</h2>
    <p class="lede">Weekly totals forecast one or more weeks ahead, checked against the result.</p>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Forecast</th><th scope="col">Team-weeks</th>
      <th scope="col">Average miss</th><th scope="col">Actual minus forecast</th><th scope="col">Brier score</th></tr></thead><tbody>${
      C.season_by_horizon.map(r => `<tr><td class="l">${r.weeks_ahead} week${r.weeks_ahead > 1 ? 's' : ''} ahead</td><td>${r.team_weeks}</td>
        <td>${fmt(r.mean_abs_error)}</td><td>${signed(r.mean_error,0)}</td><td>${fmt(r.brier,3)}</td></tr>`).join('')
    }</tbody></table></div>`;

  const PK = C.pickups;
  if (PK && PK.overall) {
    const o = PK.overall, better = (o.mae_with || 0) <= (o.mae_without || 0);
    html += `<h2 class="subhead">Do expected pickups help the forecast?</h2>
      <p class="lede">Every forecast is also run without pickups. Checked against the real results over ${fmt(o.team_weeks)} team-weeks, weekly totals were ${better ? 'closer with' : 'closer without'} expected pickups (average miss ${fmt(o.mae_with)} with, ${fmt(o.mae_without)} without).</p>
      <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Forecast made</th><th scope="col">Miss, with pickups</th><th scope="col">Miss, without</th>
        <th scope="col" class="opt">Bias with</th><th scope="col" class="opt">Bias without</th><th scope="col">Brier with</th><th scope="col">Brier without</th></tr></thead><tbody>${
        PK.by_day.map(r => `<tr><td class="l">${esc(day(r.day))}<span class="sub">${r.team_weeks} team-weeks</span></td>
          <td class="${r.mae_with <= r.mae_without ? 'big' : ''}">${fmt(r.mae_with)}</td><td class="${r.mae_without < r.mae_with ? 'big' : ''}">${fmt(r.mae_without)}</td>
          <td class="opt">${signed(r.bias_with,0)}</td><td class="opt">${signed(r.bias_without,0)}</td><td>${fmt(r.brier_with,3)}</td><td>${fmt(r.brier_without,3)}</td></tr>`).join('')
      }</tbody></table></div><p class="note">Miss is the average gap between projected and actual weekly totals; bias is projected minus actual. Both versions here are before the learned corrections.</p>`;
  }
  const lvl = cal.bias || 0, spr = cal.spread || 1;
  html += `<h2 class="subhead">What the forecast has learned</h2>`;
  html += cal.active
    ? `<p class="lede">From ${fmt(cal.team_weeks)} checked team-weeks, the simulation now ${Math.abs(lvl) < .002 ? 'keeps its projected totals as they are' : `${lvl > 0 ? 'raises' : 'lowers'} projected remaining points by ${fmt(Math.abs(lvl)*100,1)}%`} and ${Math.abs(spr-1) < .01 ? 'keeps its ranges as they are' : `makes its ranges ${spr > 1 ? 'wider' : 'narrower'} (×${fmt(spr,2)})`}. Both corrections are deliberately cautious: they move only part of the way toward what the results suggest, and grow as more weeks are checked.</p>`
    : `<p class="lede">No corrections yet: ${esc(cal.reason || 'not enough finished weeks')}. Once enough results are in, the simulation will adjust the level and width of its weekly projections if they've been consistently off.</p>`;
  if ((C.player_biggest_misses || []).length) html += `<h2 class="subhead">Biggest player surprises</h2>
    <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="l">Player</th><th scope="col" class="l opt">Date</th>
      <th scope="col">Projected</th><th scope="col">Actual</th></tr></thead><tbody>${
      C.player_biggest_misses.map(r => `<tr><td class="l">${esc(r.player)}</td><td class="l opt">${esc(dateLabel(r.date))}</td>
        <td>${fmt(r.projected,1)}</td><td class="big">${fmt(r.actual,1)}</td></tr>`).join('')
    }</tbody></table></div>`;
  return html;
}

function renderRosters(){
  const names = Object.keys(D.rosters).sort((a,b) => (b===mine) - (a===mine) || a.localeCompare(b));
  return `<h2>Rosters</h2><p class="lede">Each player's projected fantasy points while in the active lineup for the rest of this week.</p>` +
    names.map(n => {
      const ps = D.rosters[n];
      const hurt = ps.filter(p => statusChip(p.status)).length;
      return `<details${n===mine?' open':''}><summary><span>${esc(n)}</span><span class="meta">${ps.length} players${hurt ? `, ${hurt} with an injury designation` : ''}</span></summary>
        <div class="tablewrap"><table class="num"><thead><tr><th scope="col">Player</th><th scope="col">NBA</th><th scope="col">Games left</th>
        <th scope="col">Projected points</th><th scope="col" class="opt">80% range</th></tr></thead><tbody>${
          ps.map(p => `<tr><td>${esc(p.name)}${statusChip(p.status)}${p.slot==='IR' ? '<span class="chip ir">IR</span>' : ''}${p.drop ? '<span class="chip">Expected drop</span>' : ''}</td>
            <td>${esc(p.nba)}</td><td>${p.games}</td><td class="big">${fmt(p.proj)}</td><td class="opt">${fmt(p.lo)} to ${fmt(p.hi)}</td></tr>`).join('')
        }</tbody></table></div></details>`;
    }).join('');
}

const who = (team, manager) => manager ? `${esc(manager)}<span class="sub">${esc(team)}</span>` : esc(team);
let pppSort = {key:'season', dir:-1}, pppRel = false;
function renderStats(){
  const S = D.stats || {};
  if (!(S.ppp || []).length) return `<h2>PPP and records</h2><p class="empty">Season stats appear after the ESPN download has collected finished days.</p>`;
  const R = pppRel ? 'Rel' : '';           // PPP +/- columns end in "Rel"
  const rows = [...S.ppp].sort((a,b) => {
    const k = pppSort.key === 'name' ? 'name' : pppSort.key + R;
    if (k === 'name') return pppSort.dir * (a.manager || a.team).localeCompare(b.manager || b.team) * -1;
    return pppSort.dir * (((a[k] ?? -999) - (b[k] ?? -999)));
  });
  const th = (k, label) => `<th scope="col" class="sort${k==='name'?' l':''}" data-sort="${k}" tabindex="0"
      aria-sort="${pppSort.key===k ? (pppSort.dir < 0 ? 'descending' : 'ascending') : 'none'}">${label}</th>`;
  const best = k => Math.max(...S.ppp.map(r => r[k] ?? -Infinity));
  const relCls = v => v === null || v === undefined ? '' : v >= 1 ? 'wl-w' : v <= -1 ? 'wl-l' : '';
  const sgn = v => v === null || v === undefined ? fmt(v, 1) : (v > 0.05 ? '+' : v < -0.05 ? '\u2212' : '') + fmt(Math.abs(v), 1);
  const sgnInt = v => { const r = Math.round(v || 0); return r > 0 ? '+' + r : r < 0 ? '\u2212' + Math.abs(r) : '0'; };
  const cell = (v, n, k) => `<td class="${v !== null && v === best(k) ? 'big' : ''}${pppRel ? ' ' + relCls(v) : ''}">${pppRel ? sgn(v) : fmt(v, 1)}<span class="sub opt">${pppRel ? sgnInt(n) + (Math.abs(Math.round(n || 0)) === 1 ? ' player' : ' players') : n + ' starts'}</span></td>`;
  const preWeek = S.ppp.every(r => !r.weekStarts) && S.ppp.some(r => r.lastWeekStarts);
  const wk = preWeek ? 'lastWeek' : 'week';
  let html = `<h2>Points per player</h2>
    <p class="lede">Fantasy points divided by games played by players in the active lineup, from ESPN's actual scores. ${preWeek ? '' : '"Last 3 weeks" includes this week so far.'}${preWeek ? " This week's games haven't started yet, so the first column shows last week and \"Last 3 weeks\" is the three weeks before this one." : ''}</p>
    <div class="seg" role="group" aria-label="Measure">${[[false,'PPP'],[true,'PPP +/\u2212']].map(([v,l]) => `<button type="button" data-rel="${v}" aria-pressed="${v === pppRel}">${l}</button>`).join('')}</div>
    ${pppRel ? `<p class="lede">PPP +/\u2212 is a team's PPP minus the whole league's PPP in the same weeks, so <b>0 is league average</b>: +2.0 means each start scored 2 points more than the league's average start. Over several weeks, each week is weighted by that team's starts, so a low-scoring week for everyone doesn't count against anyone. Under each number, <b>players</b> is how many more (or fewer) players that team got into its lineup than the average team in the same weeks.</p>` : ''}
    <div class="tablewrap"><table class="num tight" id="ppp-table"><thead><tr>${th('name','Manager')}${th(wk, preWeek ? 'Last week' : 'This week')}${th('last3','Last 3 weeks')}${th('season','Season')}</tr></thead><tbody>${
      rows.map(r => `<tr class="${r.team===mine?'mine':''}"><td class="l wrapcell">${who(r.team, r.manager)}</td>
        ${cell(r[wk + R], r[wk + 'Starts' + R], wk + R)}${cell(r['last3' + R], r['last3Starts' + R], 'last3' + R)}${cell(r['season' + R], r['seasonStarts' + R], 'season' + R)}</tr>`).join('')
    }</tbody></table></div>
    <p class="note">The best value in each column is in bold${pppRel ? '; green is 1 point or more above average, red 1 point or more below' : ''}. Click a column heading to sort.</p>`;
  const recs = S.records || [];
  html += `<h2 style="margin-top:28px">League records</h2>
    <p class="lede">From every finished day this season.${S.weeksDone ? '' : ' Weekly records start once the first full week is finished.'}</p>`;
  html += recs.length ? `<div class="records">${recs.map(r => `<div class="rec">
      <div class="lab">${esc(r.label)}</div>
      <div class="val num">${fmt(r.value,1)}<small>${esc(r.unit)}</small></div>
      <div class="who">${r.player ? esc(r.player) : esc(r.manager || r.team)}</div>
      <div class="when">${r.player ? esc(r.manager ? `${r.manager}, ${r.team}` : r.team) + '. ' : (r.manager ? esc(r.team) + '. ' : '')}${esc(dateLabel(r.when))}${r.note ? '. ' + esc(r.note) : ''}</div>
    </div>`).join('')}</div>` : '';
  if ((S.topGames || []).length) {
    html += `<h2>Highest-scoring games</h2><p class="lede">Single games by players in a fantasy lineup.</p>
      <div class="tablewrap"><table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="l">Player</th>
        <th scope="col" class="l">Manager</th><th scope="col" class="l opt">Date</th><th scope="col">Points</th></tr></thead><tbody>${
        S.topGames.map((g,i) => `<tr class="${g.team===mine?'mine':''}"><td class="rank">${i+1}</td><td class="l">${esc(g.player)}</td>
          <td class="l">${who(g.team, g.manager)}</td><td class="l opt">${esc(dateLabel(g.when))}</td><td class="big">${fmt(g.points,1)}</td></tr>`).join('')
      }</tbody></table></div>`;
  }
  return html;
}
function bindStats(){
  document.querySelectorAll('#panel-stats .seg button[data-rel]').forEach(b => b.addEventListener('click', () => {
    pppRel = b.dataset.rel === 'true';
    document.getElementById('panel-stats').innerHTML = renderStats();
    bindStats();
  }));
  document.querySelectorAll('#ppp-table th.sort').forEach(h => {
    const go = () => {
      const k = h.dataset.sort;
      pppSort = {key:k, dir: pppSort.key === k ? -pppSort.dir : -1};
      document.getElementById('panel-stats').innerHTML = renderStats();
      bindStats();
    };
    h.addEventListener('click', go);
    h.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
  });
}

function renderStandings(){
  const el = $('#standings');
  if (!D.standings.length) { el.innerHTML = `<p class="lede">Standings appear after the ESPN matchup download runs.</p>`; return; }
  const po = D.standings.some(s => s.playoff !== null && s.playoff !== undefined);
  el.innerHTML = `<table class="num"><thead><tr><th scope="col" class="rank">#</th><th scope="col" class="team">Team</th><th scope="col">W-L</th><th scope="col">${po ? 'Week' : 'This week'}</th>${po ? '<th scope="col">Playoffs</th>' : ''}</tr></thead><tbody>${
    D.standings.map(s => `<tr class="${s.name===mine?'mine':''}"><td class="rank">${s.rank}</td>
      <td class="team">${esc(s.name)}<span class="sub">${fmt(s.pf)} PF</span></td>
      <td>${s.w}-${s.l}${s.t ? '-' + s.t : ''}</td><td>${pct(s.win)}</td>${po ? `<td>${pct(s.playoff)}</td>` : ''}</tr>`).join('')
  }</tbody></table>`;
}

function renderAll(){
  PANELS.forEach(p => { document.getElementById(`panel-${p.id}`).innerHTML = p.render(); });
  document.querySelectorAll('#panel-players .seg button').forEach(b => b.addEventListener('click', () => {
    playerFilter = b.dataset.filter;
    document.getElementById('panel-players').innerHTML = renderTopPlayers();
    renderAllFilters();
  }));
  bindStats();
  bindHistory();
  bindLuck();
  bindSeason();
  bindDaily();
  bindMatchupView();
  document.querySelectorAll('#panel-matchups [data-dmatch]').forEach(b => b.addEventListener('click', () => {
    dailyMatch = +b.dataset.dmatch;
    const el = document.getElementById('daily');
    if (el) { el.outerHTML = renderDaily(); bindDaily(); document.getElementById('daily').scrollIntoView({behavior:'smooth', block:'start'}); }
  }));
  renderStandings();
}
function renderAllFilters(){
  document.querySelectorAll('#panel-players .seg button').forEach(b => b.addEventListener('click', () => {
    playerFilter = b.dataset.filter;
    document.getElementById('panel-players').innerHTML = renderTopPlayers();
    renderAllFilters();
  }));
}

header();
buildTabs();
renderAll();
</script>
</body>
</html>
"""


def main():
    payload = load_payload()
    os.makedirs(SITE_DIR, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML.replace("__TITLE__", payload["title"]).replace("__DATA__", data)
    out = os.path.join(SITE_DIR, "index.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"Dashboard written: {out} ({len(payload['matchups'])} matchups, {len(payload['teams'])} teams, "
          f"{len(payload['freeAgents'])} free agents, {len(payload['plan'])} expected moves)")


if __name__ == "__main__":
    main()
