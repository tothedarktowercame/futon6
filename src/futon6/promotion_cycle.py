"""Measured promotion-cycle records and loss-of-loss stopping decisions."""

from __future__ import annotations

import math
from statistics import median


SCHEMA = "futon6/structure-seed-promotion-cycle-v1"
DEFAULT_EPSILON = 0.01


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def paper_record(
    paper_id: str,
    *,
    structure_loss_before: int,
    structure_loss_after: int,
    outer_terms_before: int,
    outer_terms_after: int,
) -> dict:
    """Record both loss and the directly observable term frontier for one paper."""
    if not isinstance(paper_id, str) or not paper_id:
        raise ValueError("paper_id must be a non-empty string")
    loss_before = _nonnegative_int(structure_loss_before, "structure_loss_before")
    loss_after = _nonnegative_int(structure_loss_after, "structure_loss_after")
    outer_before = _nonnegative_int(outer_terms_before, "outer_terms_before")
    outer_after = _nonnegative_int(outer_terms_after, "outer_terms_after")
    rate = ((outer_before - outer_after) / outer_before) if outer_before else None
    return {
        "paper_id": paper_id,
        "structure_loss": {
            "before": loss_before,
            "after": loss_after,
            "reduction": loss_before - loss_after,
        },
        "outer_terms": {
            "before": outer_before,
            "after": outer_after,
            "reduction": outer_before - outer_after,
        },
        "inhabitation_rate": rate,
    }


def _validate_paper_record(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("every evaluated paper must have a promotion-cycle record")
    paper_record(
        record.get("paper_id"),
        structure_loss_before=(record.get("structure_loss") or {}).get("before"),
        structure_loss_after=(record.get("structure_loss") or {}).get("after"),
        outer_terms_before=(record.get("outer_terms") or {}).get("before"),
        outer_terms_after=(record.get("outer_terms") or {}).get("after"),
    )


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {"minimum": None, "median": None, "maximum": None}
    ordered = sorted(values)
    return {
        "minimum": ordered[0],
        "median": median(ordered),
        "maximum": ordered[-1],
    }


def _below_threshold_episode_durations(reports: list[dict], epsilon: float) -> list[int]:
    durations = []
    current = 0
    for report in reports:
        rate = (report.get("aggregate") or {}).get("inhabitation_rate")
        if isinstance(rate, (int, float)) and rate < epsilon:
            current += 1
        elif current:
            durations.append(current)
            current = 0
    if current:
        durations.append(current)
    return durations


def build_cycle_report(
    records: list[dict],
    *,
    epsilon: float = DEFAULT_EPSILON,
    prior_reports: list[dict] | None = None,
) -> dict:
    """Aggregate a measured cycle and decide whether another cycle is warranted."""
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool):
        raise ValueError("epsilon must be numeric")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite and between zero and one")
    if not isinstance(records, list) or not records:
        raise ValueError("at least one evaluated paper record is required")
    for record in records:
        _validate_paper_record(record)

    outer_before = sum(row["outer_terms"]["before"] for row in records)
    outer_after = sum(row["outer_terms"]["after"] for row in records)
    structure_before = sum(row["structure_loss"]["before"] for row in records)
    structure_after = sum(row["structure_loss"]["after"] for row in records)
    rate = ((outer_before - outer_after) / outer_before) if outer_before else 0.0
    stop = outer_before == 0 or rate < epsilon
    reason = "frontier-empty" if outer_before == 0 else (
        "inhabitation-below-epsilon" if stop else "inhabitation-meets-epsilon"
    )

    paper_rates = [row["inhabitation_rate"] for row in records
                   if row["inhabitation_rate"] is not None]
    checks = {
        "all_papers_record_structure_loss": all("structure_loss" in row for row in records),
        "all_papers_record_outer_terms": all("outer_terms" in row for row in records),
        "inhabitation_rate_reported": True,
        "documented_epsilon_applied": True,
        "stop_decision_recorded": True,
        "stopping_threshold_met": stop,
    }
    aggregate = {
        "papers_evaluated": len(records),
        "structure_loss_before": structure_before,
        "structure_loss_after": structure_after,
        "outer_terms_before": outer_before,
        "outer_terms_after": outer_after,
        "inhabitation_rate": rate,
    }
    report = {
        "schema": SCHEMA,
        "epsilon": epsilon,
        "papers": records,
        "aggregate": aggregate,
        "readiness": {
            "defined_by_checks": list(checks),
            "passing_checks": sum(checks.values()),
            "total_checks": len(checks),
            "ready": all(checks.values()),
            "first_all_passing_cycle_stops": all(checks.values()) == stop,
        },
        "stop_decision": {"stop": stop, "reason": reason},
        "stopped_loop_record": {
            "stopped": stop,
            "last_output": aggregate,
            "restart_condition": {
                "condition": "new-patterns-or-corpus-change",
                "requires_expected_inhabitation_rate_at_least": epsilon,
            },
        },
        "threshold_sensitivity": {
            "paper_rate_distribution": _quantiles(paper_rates),
            "decisions": [
                {"epsilon": epsilon / 2, "stop": rate < epsilon / 2},
                {"epsilon": epsilon, "stop": stop},
                {"epsilon": min(1.0, epsilon * 2), "stop": rate < min(1.0, epsilon * 2)},
            ],
            "tail_rate_above_epsilon": (
                sum(value >= epsilon for value in paper_rates) / len(paper_rates)
                if paper_rates else 0.0
            ),
        },
    }
    history = [*(prior_reports or []), report]
    durations = _below_threshold_episode_durations(history, epsilon)
    report["threshold_sensitivity"]["below_threshold_episode_durations"] = durations
    report["threshold_sensitivity"]["episode_duration_distribution"] = _quantiles(durations)
    report["stopped_loop_record"]["non_reappearance_check"] = {
        "checked_reports": len(history),
        "passed": not any(
            (earlier.get("stop_decision") or {}).get("stop")
            for earlier in history[:-1]
        ),
    }
    return report
