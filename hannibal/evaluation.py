"""Scoring finished games: four performance scores (drawn as a radar chart) and Elo."""

import numpy as np
from matplotlib import pyplot as plt


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _saturating_score(value: float, scale: float) -> float:
    if value <= 0:
        return 0.0
    return value / (value + scale)


def evaluate_agent(metrics: dict) -> dict:
    """Economic, military, macro and production scores from 0 to 100, from a game's
    performance metrics (Scaffold.get_performance_metrics)."""
    time_min = max(metrics.get("game_time", 0.0) / 60.0, 1.0)

    eco = metrics["economic"]
    mil = metrics["military"]
    res = metrics["resources"]
    prod = metrics["production"]
    avg = metrics.get("averages", {})

    avg_income = _clamp(avg.get("income_rate", 0.0), 0.0, 1.0)
    avg_workers = _clamp(avg.get("workers", 0.0), 0.0, 60.0) / 60.0
    avg_supply_used = float(avg.get("supply_used", 0.0))
    avg_supply_cap = max(float(avg.get("supply_cap", 0.0)), 1.0)
    avg_supply_util = _clamp(avg_supply_used / avg_supply_cap, 0.0, 1.0)
    avg_tech = _clamp(avg.get("tech_level", 0.0), 0.0, 2.0) / 2.0
    avg_army_supply = max(avg_supply_used - float(avg.get("workers", 0.0)), 0.0)
    avg_army_score = _clamp(avg_army_supply / 100.0, 0.0, 1.0)
    avg_structures = _clamp(avg.get("structures", 0.0), 0.0, 20.0) / 20.0

    mineral_eff = _clamp(eco.get("mineral_collection_efficiency", 0.0), 0.0, 5.0) / 5.0
    idle_worker_rate = _clamp(eco.get("idle_worker_time", 0.0) / time_min, 0.0, 60.0)
    idle_prod_rate = _clamp(eco.get("idle_production_time", 0.0) / time_min, 0.0, 60.0)

    eco_pts = (
        mineral_eff * 40.0
        + (1.0 - idle_worker_rate / 60.0) * 30.0
        + (1.0 - idle_prod_rate / 60.0) * 30.0
        + avg_income * 10.0
        + avg_workers * 5.0
    )

    damage_ratio = _clamp(mil.get("damage_ratio", 0.0), 0.0, 3.0) / 3.0
    kill_value_ratio = _clamp(mil.get("kill_value_ratio", 0.0), 0.0, 2.0) / 2.0
    damage_per_min = (mil.get("total_damage_dealt", 0.0) / time_min)
    damage_rate_score = _saturating_score(damage_per_min, 500.0)

    mil_pts = (
        damage_ratio * 40.0
        + kill_value_ratio * 40.0
        + damage_rate_score * 20.0
        + avg_army_score * 10.0
    )

    spending_rate = _clamp(res.get("resource_spending_rate", 0.0), 0.0, 1.2) / 1.2
    retained_score = _saturating_score(prod.get("net_value_retained", 0.0), 4000.0)
    macro_pts = (
        spending_rate * 60.0
        + retained_score * 40.0
        + avg_supply_util * 5.0
        + avg_tech * 10.0
    )

    created_score = _saturating_score(prod.get("total_value_created", 0.0), 5000.0)
    structure_score = _saturating_score(prod.get("total_structure_value", 0.0), 1500.0)
    loss_penalty = _clamp(prod.get("value_lost_structures", 0.0) / 2000.0, 0.0, 1.0)
    prod_pts = (
        created_score * 45.0
        + structure_score * 35.0
        + (1.0 - loss_penalty) * 20.0
        + avg_structures * 5.0
    )

    scores = {
        "economic_score": round(_clamp(eco_pts, 0.0, 100.0), 2),
        "military_score": round(_clamp(mil_pts, 0.0, 100.0), 2),
        "macro_score": round(_clamp(macro_pts, 0.0, 100.0), 2),
        "production_score": round(_clamp(prod_pts, 0.0, 100.0), 2),
    }
    return scores


def update_elo(player_elo, opponent_elo, actual_score, elo_k = 32):
    """The player's new rating after a game it scored actual_score in (1 win, 0.5 tie, 0 loss)."""
    expected = 1 / (1 + 10 ** ((opponent_elo - player_elo) / 400))
    return player_elo + elo_k * (actual_score - expected)


def plot_radar_chart(scores: dict, output_path: str | None = None):
    """Draw the four performance scores on a radar chart. With output_path, save it there
    and close it; without, return the figure for the caller to log and close."""
    categories = ["Economic", "Military", "Macro", "Production"]
    values = [
        scores.get("economic_score", 0.0),
        scores.get("military_score", 0.0),
        scores.get("macro_score", 0.0),
        scores.get("production_score", 0.0),
    ]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], color="#666666", size=9)
    ax.grid(color="#dddddd", linewidth=0.8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)

    ax.plot(angles, values, linewidth=2, linestyle="solid", color="#1f77b4")
    ax.fill(angles, values, color="#1f77b4", alpha=0.15)

    plt.title("Agent Performance Profile", size=14, y=1.08)
    fig.tight_layout()
    if output_path is None:
        return fig
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return None
