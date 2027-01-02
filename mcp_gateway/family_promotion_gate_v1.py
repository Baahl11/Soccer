"""Per-family promotion gate for the Soccer Edge canonical engine (v1).

Why this module exists
----------------------
Historically every market family was flattened by one unconditional
kill-switch in ``soccer_model.evaluate_market``: any BET/LEAN became WATCH
with two permanent reasons, regardless of how much OOS/CLV/settlement
evidence the family had accumulated. Promotion was therefore impossible
even for a family whose own validator reported full evidence
(e.g. TEAM_TOTALS, ticket v4_019, ``OOS_REVIEW_ELIGIBLE``).

This gate replaces the global switch with a *data-driven, per-family*
decision backed by ``family_promotion_registry_v1.json``:

* A family whose evidence gate is fully passed may be **paper-promoted**:
  its BET/LEAN classifications become ``PAPER_BET`` / ``PAPER_LEAN``
  instead of being flattened to WATCH, so the system can emit real
  paper-trading signals and keep accumulating settled sample.
* Paper promotion is **not** production promotion. This gate hard-caps
  every answer: ``production_promotion_allowed`` is always ``False``,
  ``commercial_bet_eligible`` is always ``False`` and ``stake_units``
  is always ``0.0``. Real-money tiers (B/A/S) still require Guillermo's
  explicit manual approval and a verified executable bookmaker quote
  source, delivered in a separate reviewed change.
* Fail-closed: an unknown family, a missing registry file or a corrupt
  registry file all resolve to the non-promoted RESEARCH default.
"""
from __future__ import annotations

import json
import os
from typing import Any

MODEL_VERSION = "SOCCER_FAMILY_PROMOTION_GATE_V1_1.0.0"
REGISTRY_FILENAME = "family_promotion_registry_v1.json"

# Families are keyed by the promotion-framework names; the decision route
# in soccer_model uses "TOTAL" for full-time goals over/under.
_FAMILY_ALIASES = {
    "TOTAL": "FT_TOTALS",
    "FT_GOALS": "FT_TOTALS",
    "GOALS": "FT_TOTALS",
    "CORNERS": "FT_CORNERS",
    "FT_CORNERS": "FT_CORNERS",
    "TEAM_CORNERS": "TEAM_CORNERS",
    "TEAM_TOTALS": "TEAM_TOTALS",
    "HOME_TT": "TEAM_TOTALS",
    "AWAY_TT": "TEAM_TOTALS",
    "1X2": "1X2",
    "BTTS": "BTTS",
    "1H": "1H",
    "2H": "2H",
    "CARDS": "CARDS",
    "PLAYER_PROPS": "PLAYER_PROPS",
}

_DEFAULT_ENTRY: dict[str, Any] = {
    "state": "RESEARCH",
    "evidence_status": "NO_REGISTRY_ENTRY",
    "evidence_source": "",
    "paper_promotion": {"approved": False},
    "production_blockers": [
        "FAMILY_NOT_PAPER_PROMOTED",
        "DIRECT_EXECUTABLE_BOOKMAKER_QUOTE_NOT_VERIFIED",
        "PRODUCTION_MANUAL_APPROVAL_MISSING_GUILLERMO",
    ],
}


def normalize_family(family: Any) -> str:
    key = " ".join(str(family or "").strip().upper().split())
    return _FAMILY_ALIASES.get(key, key)


def _registry_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), REGISTRY_FILENAME)


def load_registry(path: str | None = None) -> dict[str, Any]:
    """Load the promotion registry; any failure returns an empty registry
    (every family then resolves to the fail-closed default entry)."""
    try:
        with open(path or _registry_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _entry_for(family: str, registry: dict[str, Any] | None) -> dict[str, Any]:
    reg = registry if isinstance(registry, dict) else load_registry()
    families = reg.get("families") if isinstance(reg.get("families"), dict) else {}
    entry = families.get(family)
    return entry if isinstance(entry, dict) else dict(_DEFAULT_ENTRY)


def family_gate(
    family: Any,
    *,
    executable_quote_verified: bool = False,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the promotion gate for one market family.

    ``paper_promoted`` is True only when the registry entry for the family
    is in state ``PAPER_PROMOTED`` *and* carries an explicit paper
    promotion approval record. Production fields are hard-capped off.
    """
    fam = normalize_family(family)
    entry = _entry_for(fam, registry)
    paper_block = entry.get("paper_promotion") if isinstance(entry.get("paper_promotion"), dict) else {}
    paper_promoted = entry.get("state") == "PAPER_PROMOTED" and paper_block.get("approved") is True

    blockers = [str(value) for value in (entry.get("production_blockers") or []) if value]
    if executable_quote_verified and "DIRECT_EXECUTABLE_BOOKMAKER_QUOTE_NOT_VERIFIED" in blockers:
        blockers.remove("DIRECT_EXECUTABLE_BOOKMAKER_QUOTE_NOT_VERIFIED")
    if not paper_promoted and "FAMILY_NOT_PAPER_PROMOTED" not in blockers:
        blockers = ["FAMILY_NOT_PAPER_PROMOTED", *blockers]

    return {
        "family": fam,
        "state": entry.get("state") or "RESEARCH",
        "evidence_status": entry.get("evidence_status") or "UNKNOWN",
        "evidence_source": entry.get("evidence_source") or "",
        "paper_promoted": paper_promoted,
        "paper_scope": "PAPER_ONLY_STAKE_0" if paper_promoted else None,
        "paper_promotion": dict(paper_block) if paper_promoted else {"approved": False},
        # Hard caps for v1: this gate can never authorize real money.
        "production_promotion_allowed": False,
        "commercial_bet_eligible": False,
        "stake_units": 0.0,
        "executable_quote_verified": bool(executable_quote_verified),
        "production_blockers": blockers,
        "gate_version": MODEL_VERSION,
    }


def paper_classification(classification: str, gate: dict[str, Any]) -> str:
    """Map a raw classification through the family gate.

    Non-promoted families keep the historical behaviour (BET/LEAN flatten
    to WATCH). Paper-promoted families keep the signal as PAPER_BET /
    PAPER_LEAN so it can be tracked and settled as a paper signal.
    """
    if classification in {"BET", "LEAN"}:
        if gate.get("paper_promoted"):
            return "PAPER_BET" if classification == "BET" else "PAPER_LEAN"
        return "WATCH"
    return classification
