"""Reproducible trajectory dataset generation with strict trajectory splitting.

Generates diverse pendulum trajectories using varied initial conditions and
controlled torque sequences. Splits are strictly by complete trajectory ID —
never by randomly shuffled timesteps — and the test split intentionally
includes unseen action sequence families.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from backend.simulator.pendulum import DampedPendulumEnv, Trajectory


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration controlling trajectory dataset generation and splits."""

    dt: float = 0.02
    episode_duration_sec: float = 6.0
    num_train_trajectories: int = 40
    num_val_trajectories: int = 10
    num_test_trajectories: int = 15
    theta_init_range: tuple[float, float] = (-np.pi, np.pi)
    omega_init_range: tuple[float, float] = (-3.0, 3.0)
    train_action_types: tuple[str, ...] = ("zero", "sine", "multisine", "step", "random_pwc")
    val_action_types: tuple[str, ...] = ("zero", "sine", "multisine", "step", "random_pwc")
    test_action_types: tuple[str, ...] = ("chirp", "square", "impulse_pulse", "multisine", "step")
    max_torque: float = 5.0
    seed: int = 2026

    @property
    def steps_per_episode(self) -> int:
        """Number of discrete control steps per episode."""
        return int(round(self.episode_duration_sec / self.dt))

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration to a JSON-friendly dictionary."""
        data = asdict(self)
        data["theta_init_range"] = list(self.theta_init_range)
        data["omega_init_range"] = list(self.omega_init_range)
        data["train_action_types"] = list(self.train_action_types)
        data["val_action_types"] = list(self.val_action_types)
        data["test_action_types"] = list(self.test_action_types)
        data["steps_per_episode"] = self.steps_per_episode
        return data


@dataclass(frozen=True)
class DatasetSplit:
    """Complete trajectory-level train / validation / test split."""

    train: list[Trajectory]
    val: list[Trajectory]
    test: list[Trajectory]
    config: DatasetConfig

    def summary(self) -> dict[str, object]:
        """Return counts and action-type coverage per split."""
        def _count_types(trajs: list[Trajectory]) -> dict[str, int]:
            counts: dict[str, int] = {}
            for tr in trajs:
                counts[tr.action_type] = counts.get(tr.action_type, 0) + 1
            return counts

        return {
            "train_trajectories": len(self.train),
            "val_trajectories": len(self.val),
            "test_trajectories": len(self.test),
            "train_steps": sum(t.num_steps for t in self.train),
            "val_steps": sum(t.num_steps for t in self.val),
            "test_steps": sum(t.num_steps for t in self.test),
            "train_action_counts": _count_types(self.train),
            "val_action_counts": _count_types(self.val),
            "test_action_counts": _count_types(self.test),
        }


def _generate_action_sequence(
    action_type: str,
    num_steps: int,
    dt: float,
    max_torque: float,
    rng: np.random.Generator,
    is_test: bool = False,
) -> np.ndarray:
    """Generate a single deterministic-given-rng torque sequence."""
    t = np.arange(num_steps, dtype=np.float64) * dt
    duration = num_steps * dt

    if action_type == "zero":
        return np.zeros(num_steps, dtype=np.float64)

    if action_type == "sine":
        amp = rng.uniform(0.3 * max_torque, max_torque)
        freq = rng.uniform(0.2, 1.5)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        return amp * np.sin(2.0 * np.pi * freq * t + phase)

    if action_type == "multisine":
        num_components = int(rng.integers(2, 5))
        signal = np.zeros(num_steps, dtype=np.float64)
        freq_low = 0.25 if not is_test else 0.4
        freq_high = 2.0 if not is_test else 2.6
        for _ in range(num_components):
            freq = rng.uniform(freq_low, freq_high)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            weight = rng.uniform(0.4, 1.0)
            signal += weight * np.sin(2.0 * np.pi * freq * t + phase)
        peak = float(np.max(np.abs(signal)))
        target_amp = rng.uniform(0.45 * max_torque, 1.0 * max_torque)
        if is_test:
            target_amp = rng.uniform(0.65 * max_torque, 1.15 * max_torque)
        return signal * (target_amp / max(peak, 1e-8))

    if action_type == "step":
        level_1 = rng.uniform(-0.9 * max_torque, 0.9 * max_torque)
        level_2 = rng.uniform(-0.9 * max_torque, 0.9 * max_torque)
        switch_idx = int(rng.integers(num_steps // 5, (4 * num_steps) // 5))
        actions = np.full(num_steps, level_1, dtype=np.float64)
        actions[switch_idx:] = level_2
        return actions

    if action_type == "random_pwc":
        segment_len = int(rng.integers(max(5, int(0.2 / dt)), max(10, int(0.8 / dt))))
        actions = np.empty(num_steps, dtype=np.float64)
        idx = 0
        while idx < num_steps:
            end = min(idx + segment_len, num_steps)
            actions[idx:end] = rng.uniform(-max_torque, max_torque)
            idx = end
        return actions

    if action_type == "chirp":
        amp = rng.uniform(0.55 * max_torque, 1.05 * max_torque)
        f0 = rng.uniform(0.15, 0.45)
        f1 = rng.uniform(1.5, 3.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        k_rate = (f1 - f0) / max(duration, 1e-6)
        inst_phase = 2.0 * np.pi * (f0 * t + 0.5 * k_rate * t ** 2) + phase
        return amp * np.sin(inst_phase)

    if action_type == "square":
        amp = rng.uniform(0.5 * max_torque, 1.0 * max_torque)
        freq = rng.uniform(0.25, 1.1)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        return amp * np.sign(np.sin(2.0 * np.pi * freq * t + phase))

    if action_type == "impulse_pulse":
        actions = np.zeros(num_steps, dtype=np.float64)
        num_pulses = int(rng.integers(2, 5))
        pulse_width = int(max(4, round(0.22 / dt)))
        for _ in range(num_pulses):
            start = int(rng.integers(0, max(1, num_steps - pulse_width)))
            sign = -1.0 if rng.random() < 0.5 else 1.0
            amp = rng.uniform(0.7 * max_torque, 1.2 * max_torque)
            actions[start : start + pulse_width] += sign * amp
        return np.clip(actions, -1.2 * max_torque, 1.2 * max_torque)

    raise ValueError(f"Unknown action_type: {action_type!r}")


def _generate_split_trajectories(
    env: DampedPendulumEnv,
    split_name: str,
    count: int,
    action_types: tuple[str, ...],
    config: DatasetConfig,
    seed: int,
    is_test: bool = False,
) -> list[Trajectory]:
    rng = np.random.default_rng(seed)
    trajectories: list[Trajectory] = []
    num_steps = config.steps_per_episode

    for i in range(count):
        action_type = action_types[i % len(action_types)]
        theta0 = float(rng.uniform(*config.theta_init_range))
        omega0 = float(rng.uniform(*config.omega_init_range))
        if action_type == "zero" and abs(omega0) < 0.5:
            # Ensure free-decay trajectories exhibit noticeable velocity for drag signal.
            omega0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.0))

        actions = _generate_action_sequence(
            action_type=action_type,
            num_steps=num_steps,
            dt=config.dt,
            max_torque=config.max_torque,
            rng=rng,
            is_test=is_test,
        )
        traj = env.rollout(
            initial_state=(theta0, omega0),
            actions=actions,
            trajectory_id=f"{split_name}_{i:03d}_{action_type}",
            action_type=action_type,
        )
        trajectories.append(traj)

    return trajectories


def generate_dataset_split(
    env: DampedPendulumEnv,
    config: DatasetConfig,
) -> DatasetSplit:
    """Generate independent train, validation, and test trajectory splits."""
    # Derive strictly separated RNG seeds per split using SeedSequence.
    seed_seq = np.random.SeedSequence(config.seed)
    child_seeds = seed_seq.spawn(3)

    train_trajs = _generate_split_trajectories(
        env=env,
        split_name="train",
        count=config.num_train_trajectories,
        action_types=config.train_action_types,
        config=config,
        seed=int(child_seeds[0].generate_state(1)[0]),
        is_test=False,
    )
    val_trajs = _generate_split_trajectories(
        env=env,
        split_name="val",
        count=config.num_val_trajectories,
        action_types=config.val_action_types,
        config=config,
        seed=int(child_seeds[1].generate_state(1)[0]),
        is_test=False,
    )
    test_trajs = _generate_split_trajectories(
        env=env,
        split_name="test",
        count=config.num_test_trajectories,
        action_types=config.test_action_types,
        config=config,
        seed=int(child_seeds[2].generate_state(1)[0]),
        is_test=True,
    )

    # Sanity assertion guaranteeing zero trajectory-ID leakage.
    train_ids = {t.trajectory_id for t in train_trajs}
    val_ids = {t.trajectory_id for t in val_trajs}
    test_ids = {t.trajectory_id for t in test_trajs}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    return DatasetSplit(train=train_trajs, val=val_trajs, test=test_trajs, config=config)
