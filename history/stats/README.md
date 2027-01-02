# League stats for questions

Saved after every hourly run of the forecast (newest only). League: ESPN fantasy basketball,
H2H points, league id 1421453942, season 2026-27 (ESPN calls it 2027).

Scoring: FP = PTS + REB + 2*AST + 4*STL + 4*BLK - 2*TO + 2*FGM - FGA + 3PM.
(2023-24 also had +2 per free throw made and -1 per attempt.)
Lineup: PG, SG, SF, PF, C, G, F, UTIL x3 (slot ids 0,1,2,3,4,5,6,11; 12 bench, 13 IR).
A "start" is a player in an active slot who played. PPP = points / starts.
PPP +/- = (a team's points - sum over weeks of (its starts that week x the whole league's
PPP that week)) / its starts. 0 = league average, +2.0 = 2 points per start above it, so
seasons and weeks compare fairly.

Dates: league files use US Eastern dates. NBA box scores use UTC dates, so most evening games
appear one day later there; match a game to a league day by player points, not by date.

Managers: `teams.csv` maps each ESPN team id to its current name, ESPN manager and the name
used in the league spreadsheets (History tab). Spreadsheet aliases: {"Hammer": "Hamish"}. Mid-season takeovers (season, first week, last week, spreadsheet name, real manager): [["2025-26", 1, 9, "Jay", "Smit"]].

## Files

- `teams.csv`: ESPN team id, team name, ESPN manager, spreadsheet (History) name.
- `standings.csv`: This week: every team's id, name, ESPN manager, record before this week (wins/losses/ties), points for/against, points so far this week, opponent id.
- `league_schedule.csv`: Every matchup of the season: matchup_period (week), home_id, away_id, playoff_tier (NONE = regular season).
- `league_settings.json`: ESPN league settings (playoff teams, regular-season weeks, tiebreak).
- `league_team_days.csv`: Each team's ESPN points and starts for every finished day: fantasy_team_id, date (US Eastern), matchup_period, espn_points, starts.
- `league_daily_starts.csv.gz`: Every player in an ACTIVE lineup slot on every finished day: date, matchup_period, fantasy_team_id, player_id, player_name, lineup_slot_id, played, points (what counted).
- `league_daily_rosters.csv.gz`: Every rostered player every finished day, bench (slot 12) and IR (13) included: date, matchup_period, fantasy_team_id, player_id, player_name, lineup_slot_id, nba_team, played, points.
- `league_history_2024_2026.csv`: Every week of 2024-25 and 2025-26 from the league spreadsheets: season, week, manager, opponent, points, opp, result, starts, playoffs, long_week.
- `nba_box_scores_2026_27.csv.gz`: Every NBA player-game this season (players who played): date (UTC: evening US games are dated the NEXT day), game_id, player_id, player_name, nba_team, minutes, box stats, fantasy_points (league scoring).
- `forecast_meta.json`: This run: week dates, finished days, simulated days, number of simulations, settings.
- `forecast_teams.csv`: Each team's projected final (mean, median, p10, p90), points and starts so far, projected starts and PPP for the rest of the week.
- `forecast_matchups.csv`: Each matchup's win chances and projected margin.
- `forecast_players.csv`: Each rostered player's projected fantasy points this week (in the active lineup), games and range.
- `forecast_player_days.csv.gz`: Each player's projection for each remaining day: expected_fp, fp_if_plays, play_prob, start_prob, expected_fp_active (what counts for his team), opponent.
- `forecast_team_days.csv`: Each team's projected points for each remaining day.
- `free_agents.csv`: Free agents with projected points for the rest of the week.
- `pickup_advice.csv`: Suggested adds and drops for each team.
- `season_forecast.csv`: Season simulation: each team's projected wins, playoff/bye/final/title chances, and last_place_prob ("cage chance" on the site).
- `season_weeks.csv`: Season simulation: each future week's projected score and win chance per team.
- `season_title_paths.csv`: Season simulation: for each team, one randomly chosen simulated season in which it wins the title - its score and result every remaining week, final record and seed, and every playoff round.
- `season_title_runs.json`: Season simulation: the same title-winning seasons in full - every matchup's scores each remaining week, final standings with seeds, and the whole playoff bracket (team ids as in teams.csv).
- `season_meta.json`: Season simulation settings: playoff teams, byes, weeks left, number of simulations.
