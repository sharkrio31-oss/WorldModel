"""Trajectory-level experience replay buffer with strict split integrity checks.

Never splits individual timesteps across training, validation, and testing.
Supports balanced sampling across action types and deterministic historical
replay anchoring to mitigate catastrophic forgetting during fine-tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from backend.continuous_learning.experience_store import ExperienceStore, compute_trajectory_hash
from backend.experiments.dataset_generator import _generate_action_sequence
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory


@dataclass(frozen=True)
class ReplaySplit:
    """Strictly isolated trajectory-level train/val/test split."""

    train: list[Trajectory]
    val: list[Trajectory]
    test: list[Trajectory]
    anchor_count: int
    experience_count: int
    integrity_report: dict[str, object]


def verify_split_integrity(
    train: Sequence[Trajectory],
    val: Sequence[Trajectory],
    test: Sequence[Trajectory] = (),
) -> dict[str, object]:
    """Assert zero trajectory ID overlap, zero duplicate hashes, and finite values."""
    train_ids = {t.trajectory_id for t in train}
    val_ids = {t.trajectory_id for t in val}
    test_ids = {t.trajectory_id for t in test}

    if not train_ids.isdisjoint(val_ids):
        raise ValueError(f"Data leakage detected between train and val IDs: {train_ids & val_ids}")
    if not train_ids.isdisjoint(test_ids):
        raise ValueError(f"Data leakage detected between train and test IDs: {train_ids & test_ids}")
    if not val_ids.isdisjoint(test_ids):
        raise ValueError(f"Data leakage detected between val and test IDs: {val_ids & test_ids}")

    def _hashes(trajs: Sequence[Trajectory]) -> set[str]:
        return {
            compute_trajectory_hash(t.theta[:-1], t.omega[:-1], t.actions)
            for t in trajs
        }

    h_train = _hashes(train)
    h_val = _hashes(val)
    h_test = _hashes(test)
    if not h_train.isdisjoint(h_val):
        raise ValueError("Duplicate trajectory content detected between train and val splits.")
    if not h_train.isdisjoint(h_test):
        raise ValueError("Duplicate trajectory content detected between train and test splits.")
    if not h_val.isdisjoint(h_test):
        raise ValueError("Duplicate trajectory content detected between val and test splits.")

    for split_name, trajs in (("train", train), ("val", val), ("test", test)):
        for t in trajs:
            if t.dt <= 0.0:
                raise ValueError(f"Invalid dt={t.dt} in {split_name} trajectory '{t.trajectory_id}'.")
            if not (np.all(np.isfinite(t.theta)) and np.all(np.isfinite(t.omega)) and np.all(np.isfinite(t.actions))):
                raise ValueError(f"Non-finite values in {split_name} trajectory '{t.trajectory_id}'.")

    return {
        "valid": True,
        "train_trajectories": len(train),
        "val_trajectories": len(val),
        "test_trajectories": len(test),
        "train_steps": sum(t.num_steps for t in train),
        "val_steps": sum(t.num_steps for t in val),
        "test_steps": sum(t.num_steps for t in test),
        "disjoint_ids": True,
        "disjoint_hashes": True,
        "all_finite": True,
    }


def generate_historical_replay_anchors(
    count: int = 12,
    dt: float = 0.02,
    duration_sec: float = 4.0,
    seed: int = 8100,
    max_torque: float = 5.0,
) -> list[Trajectory]:
    """Generate deterministic historical anchor trajectories to reduce forgetting.

    Uses a dedicated RNG seed strictly disjoint from the shadow evaluation suite.
    """
    if count <= 0:
        return []
    env = DampedPendulumEnv(dt=dt, substeps=4, seed=seed)
    rng = np.random.default_rng(seed)
    num_steps = int(round(duration_sec / dt))
    action_types = ("zero", "sine", "multisine", "step", "random_pwc")
    anchors: list[Trajectory] = []

    for i in range(count):
        act_type = action_types[i % len(action_types)]
        theta0 = float(rng.uniform(-np.pi, np.pi))
        omega0 = float(rng.uniform(-3.0, 3.0))
        actions = _generate_action_sequence(
            action_type=act_type,
            num_steps=num_steps,
            dt=dt,
            max_torque=max_torque,
            rng=rng,
            is_test=False,
        )
        traj = env.rollout(
            initial_state=(theta0, omega0),
            actions=actions,
            trajectory_id=f"anchor_s{seed}_{i:02d}_{act_type}",
            action_type=act_type,
        )
        anchors.append(traj)
    return anchors


def balanced_sample_trajectories(
    trajectories: Sequence[Trajectory],
    max_count: int,
    seed: int = 42,
) -> list[Trajectory]:
    """Reproducibly sample trajectories balanced across ``action_type`` groups."""
    if len(trajectories) <= max_count:
        return list(trajectories)

    rng = np.random.default_rng(seed)
    groups: dict[str, list[Trajectory]] = {}
    for t in trajectories:
        groups.setdefault(t.action_type, []).append(t)

    group_names = sorted(groups.keys())
    for g in group_names:
        perm = rng.permutation(len(groups[g]))
        groups[g] = [groups[g][int(i)] for i in perm]

    selected: list[Trajectory] = []
    idx = 0
    while len(selected) < max_count:
        added_any = False
        for g in group_names:
            if idx < len(groups[g]):
                selected.append(groups[g][idx])
                added_any = True
                if len(selected) >= max_count:
                    break
        if not added_any:
            break
        idx += 1
    return selected


class PersistentReplayBuffer:
    """Combines stored live experiences with optional historical replay anchors."""

    def __init__(self, store: ExperienceStore) -> None:
        self.store = store

    def build_training_split(
        self,
        session_ids: Sequence[str] | None = None,
        val_fraction: float = 0.25,
        replay_anchor_count: int = 10,
        balanced_limit: int | None = None,
        seed: int = 42,
        min_steps: int = 5,
    ) -> ReplaySplit:
        """Build strictly isolated trajectory-level train/val splits."""
        exp_trajs = self.store.load_trajectories(session_ids=session_ids, min_steps=min_steps)
        if balanced_limit is not None and balanced_limit > 0:
            exp_trajs = balanced_sample_trajectories(exp_trajs, balanced_limit, seed=seed)

        # Deduplicate by content hash while preserving deterministic order.
        unique_exp: list[Trajectory] = []
        seen_hashes: set[str] = set()
        for t in exp_trajs:
            h = compute_trajectory_hash(t.theta[:-1], t.omega[:-1], t.actions)
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique_exp.append(t)

        anchors = generate_historical_replay_anchors(
            count=replay_anchor_count,
            dt=unique_exp[0].dt if unique_exp else 0.02,
            seed=8100 + (seed % 97),
        )
        # Filter any accidental hash collision with experiences.
        unique_anchors = [
            a for a in anchors
            if compute_trajectory_hash(a.theta[:-1], a.omega[:-1], a.actions) not in seen_hashes
        ]

        rng = np.random.default_rng(seed)

        def _split_list(items: list[Trajectory]) -> tuple[list[Trajectory], list[Trajectory]]:
            if len(items) == 0:
                return [], []
            if len(items) == 1:
                return list(items), []
            perm = rng.permutation(len(items))
            n_val = max(1, int(round(len(items) * val_fraction)))
            if n_val >= len(items):
                n_val = len(items) - 1
            val_idx = set(int(i) for i in perm[:n_val])
            tr = [items[i] for i in range(len(items)) if i not in val_idx]
            va = [items[i] for i in range(len(items)) if i in val_idx]
            return tr, va

        exp_tr, exp_va = _split_list(unique_exp)
        anc_tr, anc_va = _split_list(unique_anchors)

        train = exp_tr + anc_tr
        val = exp_va + anc_va

        if not train or not val:
            raise ValueError(
                f"Insufficient distinct trajectories to form disjoint train/val splits "
                f"(experiences={len(unique_exp)}, anchors={len(unique_anchors)})."
            )

        integrity = verify_split_integrity(train=train, val=val, test=())
        return ReplaySplit(
            train=train,
            val=val,
            test=[],
            anchor_count=len(unique_anchors),
            experience_count=len(unique_exp),
            integrity_report=integrity,
        )
