"""Phase-1 per-family promotion gate tests (paper only, stake always 0).

Covers:
- family_promotion_gate_v1 fail-closed defaults and hard production caps.
- TEAM_TOTALS paper promotion (evidence gate v4_019 = OOS_REVIEW_ELIGIBLE).
- soccer_model.evaluate_market: non-promoted families keep the exact
  historical behaviour (BET/LEAN flattened to WATCH with both permanent
  reasons); paper-promoted TEAM_TOTALS rows emit PAPER_BET paper signals
  through both the new market mapping and the Tier A/S block.
- team_totals_intelligence: additive promotion_gate exposure, money
  invariants (actionable False / decision_weight 0.0) untouched.
"""
from __future__ import annotations

from mcp_gateway import soccer_model
from mcp_gateway import team_totals_intelligence as tt
from mcp_gateway.family_promotion_gate_v1 import (
    family_gate,
    load_registry,
    normalize_family,
    paper_classification,
)


def _raw(**overrides):
    raw = {
        "status": "MODELED_LIMITED",
        "sample": {"minimum_split_sample": 12},
        "raw_home_win_prob": 0.43,
        "raw_draw_prob": 0.27,
        "raw_away_win_prob": 0.30,
        "raw_btts_yes_prob": 0.52,
        "raw_total_goals": 2.9,
        "raw_home_goal_rate": 1.8,
        "raw_away_goal_rate": 1.1,
        "_total_dist": {0: 0.05, 1: 0.15, 2: 0.25, 3: 0.25, 4: 0.17, 5: 0.08, 6: 0.05},
    }
    raw.update(overrides)
    return raw


def _market(rows):
    return {"markets": rows}


# ---------------------------------------------------------------- gate unit


def test_registry_loads_and_team_totals_is_paper_promoted():
    registry = load_registry()
    assert registry["families"]["TEAM_TOTALS"]["state"] == "PAPER_PROMOTED"
    gate = family_gate("TEAM_TOTALS")
    assert gate["paper_promoted"] is True
    assert gate["evidence_status"] == "OOS_REVIEW_ELIGIBLE"
    # Hard caps: paper promotion can never authorize real money.
    assert gate["production_promotion_allowed"] is False
    assert gate["commercial_bet_eligible"] is False
    assert gate["stake_units"] == 0.0


def test_gate_fails_closed_for_unknown_family_and_aliases():
    gate = family_gate("SOME_FUTURE_MARKET")
    assert gate["paper_promoted"] is False
    assert gate["state"] == "RESEARCH"
    assert normalize_family("TOTAL") == "FT_TOTALS"
    assert normalize_family("HOME_TT") == "TEAM_TOTALS"
    assert family_gate("1X2")["paper_promoted"] is False
    assert family_gate("FT_CORNERS")["paper_promoted"] is False


def test_paper_classification_mapping():
    promoted = family_gate("TEAM_TOTALS")
    blocked = family_gate("1X2")
    assert paper_classification("BET", promoted) == "PAPER_BET"
    assert paper_classification("LEAN", promoted) == "PAPER_LEAN"
    assert paper_classification("BET", blocked) == "WATCH"
    assert paper_classification("LEAN", blocked) == "WATCH"
    assert paper_classification("PASS", promoted) == "PASS"


# ------------------------------------------------------- decision route 1X2


def test_evaluate_market_non_promoted_family_behaviour_unchanged():
    market = _market([
        {"market": "Match Winner", "bookmaker": "ProxyBook", "values": [
            {"selection": "Home", "price": 3.10},
            {"selection": "Draw", "price": 3.30},
            {"selection": "Away", "price": 2.45},
        ]},
    ])
    out = soccer_model.evaluate_market(_raw(), market, {"data_tier": "A"}, 0.95, "T-60", None)
    assert out["bet_eligible"] is False
    assert out["paper_signal_eligible"] is False
    for decision in out["decisions"]:
        assert decision["classification"] in {"WATCH", "PASS"}
        assert decision["stake_units"] == 0.0
        assert decision["commercial_bet_eligible"] is False
        assert decision["paper_promoted"] is False
        assert "DIRECT_EXECUTABLE_BOOKMAKER_QUOTE_NOT_VERIFIED" in decision["reasons"]
        assert "INDEPENDENT_FAMILY_OOS_AND_SETTLEMENT_GATE_NOT_PROMOTED" in decision["reasons"]


# ------------------------------------------------- decision route TEAM_TOTALS


def test_evaluate_market_team_totals_emits_paper_bet():
    # Home lambda 1.8 vs fair over(1.5) ~0.403 -> Tier B edge after shrinkage.
    market = _market([
        {"market": "Total - Home", "bookmaker": "ProxyBook", "values": [
            {"selection": "Over 1.5", "price": 2.40},
            {"selection": "Under 1.5", "price": 1.62},
        ]},
    ])
    out = soccer_model.evaluate_market(_raw(), market, {"data_tier": "A"}, 0.95, "T-60", None)
    tt = [d for d in out["decisions"] if d["family"] == "TEAM_TOTALS"]
    assert tt, "team totals market must now be mapped into the decision route"
    best = tt[0]
    assert best["team_role"] == "HOME"
    assert best["classification"] == "PAPER_BET"
    assert best["paper_promoted"] is True
    assert best["family_promotion_state"] == "PAPER_PROMOTED"
    assert best["family_oos_verified"] is True
    # Paper only: no real money, ever.
    assert best["stake_units"] == 0.0
    assert best["commercial_bet_eligible"] is False
    assert best["production_promotion_allowed"] is False
    assert "INDEPENDENT_FAMILY_OOS_AND_SETTLEMENT_GATE_NOT_PROMOTED" not in best["reasons"]
    assert out["paper_signal_eligible"] is True
    assert out["bet_eligible"] is False


def test_evaluate_market_team_totals_derivative_markets_never_mapped():
    market = _market([
        {"market": "Total Corners - Home", "bookmaker": "ProxyBook", "values": [
            {"selection": "Over 4.5", "price": 2.10},
            {"selection": "Under 4.5", "price": 1.75},
        ]},
        {"market": "Total - Home First Half", "bookmaker": "ProxyBook", "values": [
            {"selection": "Over 0.5", "price": 1.90},
            {"selection": "Under 0.5", "price": 1.95},
        ]},
    ])
    out = soccer_model.evaluate_market(_raw(), market, {"data_tier": "A"}, 0.95, "T-60", None)
    assert [d for d in out["decisions"] if d["family"] == "TEAM_TOTALS"] == []


# ------------------------------------------------------- team totals module


def test_team_totals_intelligence_exposes_gate_and_keeps_money_invariants():
    event = {
        "fixture": {"fixture_id": 1, "home_team": "Home FC", "away_team": "Away FC"},
        "raw_projection": {"raw_home_goal_rate": 1.8, "raw_away_goal_rate": 1.1},
        "stage": "T-60",
        "market": {"markets": [
            {"market": "Total - Home", "bookmaker": "ProxyBook", "values": [
                {"selection": "Over 1.5", "price": 2.40},
                {"selection": "Under 1.5", "price": 1.62},
            ]},
        ]},
    }
    out = tt.build(event)
    assert out["promotion_gate"]["paper_promoted"] is True
    assert out["promotion_gate"]["production_promotion_allowed"] is False
    # Money invariants from the original module are untouched.
    assert out["actionable"] is False
    assert out["decision_weight"] == 0.0
    assert out["production_status"] == "RESEARCH_ONLY_NOT_ACTIONABLE"
    rows = out["observed_exact_market_rows"]
    assert rows, "observed team-total rows expected"
    for row in rows:
        assert row["actionable"] is False
        assert row["decision_weight"] == 0.0
        assert row["classification"] == "RESEARCH_ONLY"
        assert row["paper_classification"] == "PAPER_SIGNAL"
        assert row["paper_promoted"] is True
        assert row["production_promotion_allowed"] is False
