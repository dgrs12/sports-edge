from sports_edge.live import parse_absences, parse_fixtures, parse_odds
from sports_edge.names import canon


def test_canon():
    assert canon("Manchester United") == "Man United" and canon("Arsenal") == "Arsenal"


def test_parse_odds():
    ev = [{"home_team": "Arsenal", "away_team": "Manchester United", "commence_time": "2026-12-20T16:30:00Z",
           "bookmakers": [
               {"markets": [{"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 1.40}, {"name": "Manchester United", "price": 8.0}, {"name": "Draw", "price": 5.0}]},
                            {"key": "totals", "outcomes": [{"name": "Over", "price": 1.8, "point": 2.5}, {"name": "Under", "price": 2.0, "point": 2.5}]}]},
               {"markets": [{"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 1.44}, {"name": "Manchester United", "price": 7.0}, {"name": "Draw", "price": 5.2}]}]}]}]
    o = parse_odds(ev)[("Arsenal", "Man United")]
    assert abs(o["avg"]["H"] - 1.42) < 1e-9 and o["max"]["A"] == 8.0 and o["books"] == 2 and o["over_avg"] == 1.8


def test_absences_and_fixtures():
    boot = {"teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Man Utd"}],
            "elements": [
                {"team": 1, "web_name": "Saka", "status": "i", "news": "Thigh", "chance_of_playing_next_round": 0, "expected_goal_involvements": "8", "total_points": 100},
                {"team": 1, "web_name": "Otro", "status": "a", "news": "", "chance_of_playing_next_round": 100, "expected_goal_involvements": "12", "total_points": 300},
                {"team": 1, "web_name": "Ido", "status": "u", "news": "joined X", "chance_of_playing_next_round": 0, "expected_goal_involvements": "5", "total_points": 50},
                {"team": 2, "web_name": "Bruno", "status": "d", "news": "", "chance_of_playing_next_round": None, "expected_goal_involvements": "10", "total_points": 100}]}
    a = parse_absences(boot)
    assert a["Arsenal"]["players"][0]["name"] == "Saka" and all(p["name"] != "Ido" for p in a["Arsenal"]["players"])
    assert a["Arsenal"]["loss"] > 0.1 and a["Man United"]["players"][0]["chance"] == 50
    fx = parse_fixtures(boot, [{"finished": False, "kickoff_time": "2026-12-26T12:30:00Z", "team_h": 1, "team_a": 2, "event": 17},
                               {"finished": True, "kickoff_time": "2026-12-20T12:30:00Z", "team_h": 2, "team_a": 1, "event": 16}])
    assert len(fx) == 1 and fx[0]["home"] == "Arsenal" and fx[0]["away"] == "Man United"
