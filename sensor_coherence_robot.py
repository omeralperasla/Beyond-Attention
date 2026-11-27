from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

Cell = tuple[int, int]
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))
SIZE = 9
GOAL = (8, 8)
WALLS = frozenset({(2, 0), (2, 1), (2, 2), (2, 4), (2, 5), (2, 6),
                   (4, 2), (4, 3), (4, 4), (4, 5), (4, 7), (4, 8),
                   (6, 0), (6, 1), (6, 3), (6, 4), (6, 5), (6, 6), (6, 7),
                   (7, 6), (8, 6)})
SHIFTED = WALLS - {(6, 5)} | {(6, 2)}
STARTS = ((0, 0), (0, 8), (4, 0), (8, 0), (1, 4), (3, 5))
DISCOUNT = 0.95
COLLISION_COST = 8.0
RELEVANCE = 0.5
HORIZON = 4
# condition: (test map, probability of independently flipping each sensor bit)
CONDITIONS = {"clean": (WALLS, 0.0), "noisy": (WALLS, 0.20),
              "changed": (SHIFTED, 0.20)}
# method: (evidence check in action scoring, conflict-triggered lookahead)
METHODS = {"Fixed fusion": (False, False), "Check only": (True, False),
           "Lookahead only": (False, True), "Full controller": (True, True)}


def target(cell: Cell, action: int) -> Cell:
    dx, dy = MOVES[action]
    return cell[0] + dx, cell[1] + dy


def actions(cell: Cell) -> tuple[int, ...]:
    x, y = cell
    return tuple(i for i, (dx, dy) in enumerate(MOVES)
                 if 0 <= x + dx < SIZE and 0 <= y + dy < SIZE)


def distance(cell: Cell) -> int:
    return abs(cell[0] - GOAL[0]) + abs(cell[1] - GOAL[1])


def transition(cell: Cell, action: int, walls: frozenset[Cell]):
    intended = target(cell, action)
    hit = intended in walls or action not in actions(cell)
    after = cell if hit else intended
    reward = 20.0 if after == GOAL else (-1.0 - COLLISION_COST if hit else -1.0)
    return after, reward, hit


def sense(cell: Cell, walls: frozenset[Cell], draws: tuple[float, ...], flip: float):
    # Out of bounds commands are excluded by the common movement geometry.
    return tuple((target(cell, a) in walls) ^ (draws[a] < flip) for a in range(4))


class WorldModel:
    def __init__(self):
        self.q = defaultdict(lambda: [0.0] * 4)
        self.trials = Counter()
        self.hits = Counter()

    def risk(self, cell: Cell) -> float:
        return (self.hits[cell] + 1) / (self.trials[cell] + 2)

    def value(self, cell: Cell) -> float:
        if cell == GOAL:
            return 0.0
        row = self.q.get(cell, (0.0,) * 4)
        return max(row[a] for a in actions(cell))

    def update(self, cell: Cell, action: int, after: Cell, reward: float):
        old = self.q[cell][action]
        self.q[cell][action] = old + 0.2 * (reward + DISCOUNT * self.value(after) - old)


def train(seed: int, episodes: int) -> WorldModel:
    rng = random.Random(seed)
    model = WorldModel()
    replay = {}
    experienced = []
    for episode in range(episodes):
        cell = STARTS[episode % len(STARTS)]
        epsilon = max(0.14, 0.9 * 0.985 ** episode)
        for _ in range(120):
            choices = actions(cell)
            if rng.random() < epsilon:
                action = rng.choice(choices)
            else:
                best = model.value(cell)
                action = rng.choice([a for a in choices if model.q[cell][a] == best])
            after, reward, hit = transition(cell, action, WALLS)
            intended = target(cell, action)
            model.trials[intended] += 1
            model.hits[intended] += hit
            model.update(cell, action, after, reward)
            key = cell, action
            if key not in replay:
                experienced.append(key)
            replay[key] = after, reward
            for _ in range(5):
                old_state, old_action = rng.choice(experienced)
                model.update(old_state, old_action, *replay[old_state, old_action])
            cell = after
            if cell == GOAL:
                break
    return model


def expected_value(cell: Cell, action: int, risk: float, continuation) -> float:
    intended = target(cell, action)
    moved = 20.0 if intended == GOAL else -1.0 + DISCOUNT * continuation(intended)
    blocked = -1.0 - COLLISION_COST + DISCOUNT * continuation(cell)
    progress = distance(cell) - distance(intended)
    return (1 - risk) * (moved + RELEVANCE * progress) + risk * blocked


@dataclass
class Decision:
    action: int
    conflicts: tuple[int, ...]
    relevant: bool
    searched: bool
    model_calls: int
    changed_action: bool
    prior_risk: float
    sensed_blocked: bool
    fixed_risk: float
    checked_risk: float


def decide(model: WorldModel, cell: Cell, reading: tuple[bool, ...],
           check: bool, lookahead: bool) -> Decision:
    choices = actions(cell)
    fixed, checked, prior = {}, {}, {}
    conflicts = []
    for action in choices:
        candidate = target(cell, action)
        prior[action] = predicted = model.risk(candidate)
        observed = 0.9 if reading[action] else 0.1
        mismatch = ((predicted > 0.5) != reading[action]
                    and model.trials[candidate] >= 3
                    and abs(predicted - observed) >= 0.55)
        fixed[action] = 0.5 * observed + 0.5 * predicted
        checked[action] = 0.2 * observed + 0.8 * predicted if mismatch else fixed[action]
        if mismatch:
            conflicts.append(action)

    fixed_scores = {a: expected_value(cell, a, fixed[a], model.value) for a in choices}
    checked_scores = {a: expected_value(cell, a, checked[a], model.value) for a in choices}
    fixed_best = max(choices, key=fixed_scores.get)
    checked_best = max(choices, key=checked_scores.get)
    # A conflict matters if it changes the leading action, or a disputed move
    # remains within one point of the leader under either weighting.
    relevant = bool(conflicts) and (fixed_best != checked_best or any(
        fixed_scores[fixed_best] - fixed_scores[a] <= 1.0
        or checked_scores[checked_best] - checked_scores[a] <= 1.0
        for a in conflicts
    ))
    first_risks = checked if check else fixed
    best_direct = checked_best if check else fixed_best
    selected = best_direct
    calls = 0
    if lookahead and relevant:
        memo = {}

        def future(position: Cell, depth: int) -> float:
            nonlocal calls
            if position == GOAL or depth == 0:
                return model.value(position)
            key = position, depth
            if key not in memo:
                values = []
                for a in actions(position):
                    calls += 1
                    risk = model.risk(target(position, a))
                    values.append(expected_value(position, a, risk,
                                                 lambda s: future(s, depth - 1)))
                memo[key] = max(values)
            return memo[key]

        imagined = {}
        for a in choices:
            calls += 1
            imagined[a] = expected_value(cell, a, first_risks[a],
                                         lambda s: future(s, HORIZON - 1))
        selected = max(choices, key=imagined.get)
    return Decision(selected, tuple(conflicts), relevant, lookahead and relevant, calls,
                    selected != best_direct, prior[selected], reading[selected],
                    fixed[selected], checked[selected])


def run_episode(model, walls, flip, noise, start, check, lookahead, trace=None):
    cell = start
    collisions = conflicts = relevant = searches = calls = changes = 0
    for step, draws in enumerate(noise, 1):
        reading = sense(cell, walls, draws, flip)
        decision = decide(model, cell, reading, check, lookahead)
        after, _, hit = transition(cell, decision.action, walls)
        collisions += hit
        conflicts += bool(decision.conflicts)
        relevant += decision.relevant
        searches += decision.searched
        calls += decision.model_calls
        changes += decision.changed_action
        if trace is not None:
            trace.append({"step": step, "x": cell[0], "y": cell[1],
                          "action": "NESW"[decision.action], "next_x": after[0],
                          "next_y": after[1], "collision": int(hit),
                          "conflict_actions": "".join("NESW"[a] for a in decision.conflicts),
                          "relevant_conflict": int(decision.relevant),
                          "used_lookahead": int(decision.searched),
                          "changed_action": int(decision.changed_action),
                          "model_calls": decision.model_calls,
                          "selected_sensor_blocked": int(decision.sensed_blocked),
                          "selected_prior_risk": round(decision.prior_risk, 4),
                          "selected_fixed_risk": round(decision.fixed_risk, 4),
                          "selected_checked_risk": round(decision.checked_risk, 4)})
        cell = after
        if cell == GOAL:
            break
    return {"success": int(cell == GOAL), "steps": step, "collisions": collisions,
            "conflict_steps": conflicts, "relevant_steps": relevant,
            "lookahead_steps": searches, "model_calls": calls, "action_changes": changes}


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["method"]].append(row)
    summary = []
    for (condition, method), group in groups.items():
        reached = [row["steps"] for row in group if row["success"]]
        by_seed = defaultdict(list)
        for row in group:
            by_seed[row["seed"]].append(row["collisions"])
        seed_means = [statistics.mean(v) for v in by_seed.values()]
        total = sum(row["steps"] for row in group)
        summary.append({
            "condition": condition, "method": method, "seeds": len(by_seed),
            "episodes": len(group), "success_pct": 100 * statistics.mean(r["success"] for r in group),
            "collisions_per_episode": statistics.mean(seed_means),
            "collisions_seed_sd": statistics.stdev(seed_means) if len(seed_means) > 1 else 0.0,
            "collisions_per_100_steps": 100 * sum(r["collisions"] for r in group) / total,
            "steps_if_reached": statistics.mean(reached) if reached else math.nan,
            "steps_all": statistics.mean(r["steps"] for r in group),
            "conflict_pct_of_steps": 100 * sum(r["conflict_steps"] for r in group) / total,
            "lookahead_pct_of_steps": 100 * sum(r["lookahead_steps"] for r in group) / total,
            "model_calls_per_episode": statistics.mean(r["model_calls"] for r in group),
            "action_changes_per_episode": statistics.mean(r["action_changes"] for r in group),
        })
    return summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--quick", action="store_true", help="Use two seeds and 12 test episodes per condition.")
    cli.add_argument("--output", type=Path, default=Path("sensor_robot_results"))
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds, train_episodes, test_episodes = (2, 55, 12) if args.quick else (10, 180, 60)
    rows, demo = [], []
    for seed in range(seeds):
        model = train(seed, train_episodes)
        for condition, (walls, flip) in CONDITIONS.items():
            for episode in range(test_episodes):
                start = STARTS[episode % len(STARTS)]
                # Pair random draws by seed, episode, timestep and direction.
                rng = random.Random(200_000 + seed * 1000 + episode)
                noise = [tuple(rng.random() for _ in MOVES) for _ in range(100)]
                for method, (check, lookahead) in METHODS.items():
                    trace = [] if seed == 0 and condition != "clean" and episode < len(STARTS) else None
                    result = run_episode(model, walls, flip, noise, start, check, lookahead, trace)
                    tag = {"seed": seed, "condition": condition, "method": method, "episode": episode}
                    rows.append({**tag, **result})
                    if trace is not None:
                        demo.extend({**tag, **step} for step in trace)

    summary = summarise(rows)
    write_rows(args.output / "sensor_robot_summary.csv", summary)
    write_rows(args.output / "sensor_robot_episodes.csv", rows)
    write_rows(args.output / "sensor_robot_trace.csv", demo)
    print(f"{seeds} seeds | {train_episodes} training episodes/seed | {test_episodes} test episodes/seed/condition")
    print(f"{'Condition':9} {'Controller':17} {'Success':>8} {'Hits/ep':>8} {'Steps*':>8} {'Search %':>9}")
    for row in summary:
        print(f"{row['condition']:9} {row['method']:17} {row['success_pct']:7.1f}% "
              f"{row['collisions_per_episode']:8.2f} {row['steps_if_reached']:8.2f} "
              f"{row['lookahead_pct_of_steps']:8.1f}%")
    print(f"*Steps in successful episodes. Three CSV files written to {args.output}.")


if __name__ == "__main__":
    main()
