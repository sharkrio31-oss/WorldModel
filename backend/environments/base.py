"""Abstract interface and trajectory container for physical simulation environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class EnvironmentSpec:
    """Metadata describing an environment's observable dimensions and bounds.

    Never contains hidden physical parameter values.
    """

    env_id: str
    name: str
    description: str
    state_dim: int
    action_dim: int
    state_names: tuple[str, ...]
    state_units: tuple[str, ...]
    action_names: tuple[str, ...]
    action_units: tuple[str, ...]
    action_bounds: tuple[tuple[float, float], ...]
    position_indices: tuple[int, ...]
    velocity_indices: tuple[int, ...]
    angle_indices: tuple[int, ...]
    default_dt: float
    default_initial_state: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for k in (
            "state_names",
            "state_units",
            "action_names",
            "action_units",
            "position_indices",
            "velocity_indices",
            "angle_indices",
            "default_initial_state",
        ):
            data[k] = list(data[k])
        data["action_bounds"] = [list(b) for b in data["action_bounds"]]
        return data


@dataclass(frozen=True)
class GeneralTrajectory:
    """Recorded episode for any supported environment (observations + actions only)."""

    trajectory_id: str
    env_id: str
    action_type: str
    times: np.ndarray  # shape (T + 1,)
    states: np.ndarray  # shape (T + 1, state_dim)
    actions: np.ndarray  # shape (T, action_dim)
    dt: float

    def __post_init__(self) -> None:
        if self.states.ndim != 2:
            raise ValueError(f"states must be 2-D (T+1, state_dim), got {self.states.shape}")
        if self.actions.ndim != 2:
            raise ValueError(f"actions must be 2-D (T, action_dim), got {self.actions.shape}")
        if len(self.times) != len(self.states):
            raise ValueError("times and states must share length T + 1.")
        if len(self.actions) != len(self.states) - 1:
            raise ValueError("actions must have length T = len(states) - 1.")

    @property
    def num_steps(self) -> int:
        return len(self.actions)

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    @property
    def initial_state(self) -> np.ndarray:
        return self.states[0].copy()


class BasePhysicsEnvironment(ABC):
    """Base contract for all WORLDMODEL physical environments.

    Hidden physical parameters MUST be encapsulated privately inside each
    subclass and never exposed via public attributes, ``spec``, or observations.
    """

    @property
    @abstractmethod
    def spec(self) -> EnvironmentSpec:
        """Observable environment specification (no hidden parameters)."""

    @property
    @abstractmethod
    def dt(self) -> float:
        """Simulation timestep in seconds."""

    @abstractmethod
    def reset(
        self,
        initial_state: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Reset state and return initial observable state vector."""

    @abstractmethod
    def step(self, action: np.ndarray | float) -> np.ndarray:
        """Advance one ``dt`` under bounded ``action`` and return observation."""

    def clip_action(self, action: np.ndarray | float) -> np.ndarray:
        """Enforce documented actuator bounds."""
        arr = np.atleast_1d(np.asarray(action, dtype=np.float64)).reshape(-1)
        if arr.size != self.spec.action_dim:
            raise ValueError(
                f"{self.spec.env_id}: expected action_dim={self.spec.action_dim}, got {arr.size}"
            )
        out = arr.copy()
        for i, (lo, hi) in enumerate(self.spec.action_bounds):
            out[i] = float(np.clip(out[i], lo, hi))
        return out

    def rollout_with_ground_truth(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        trajectory_id: str = "traj",
        action_type: str = "custom",
    ) -> tuple[GeneralTrajectory, GeneralTrajectory]:
        """Return ``(observed_trajectory, clean_ground_truth_trajectory)``."""
        act_arr = np.asarray(actions, dtype=np.float64)
        if act_arr.ndim == 1:
            act_arr = act_arr.reshape(-1, self.spec.action_dim)
        num_steps = act_arr.shape[0]
        obs_states = np.empty((num_steps + 1, self.spec.state_dim), dtype=np.float64)
        gt_states = np.empty((num_steps + 1, self.spec.state_dim), dtype=np.float64)
        applied_actions = np.empty((num_steps, self.spec.action_dim), dtype=np.float64)
        times = np.arange(num_steps + 1, dtype=np.float64) * self.dt

        obs0 = self.reset(initial_state=np.asarray(initial_state, dtype=np.float64))
        obs_states[0] = obs0
        gt_states[0] = self._get_clean_state_for_eval()

        for t in range(num_steps):
            u = self.clip_action(act_arr[t])
            applied_actions[t] = u
            obs_states[t + 1] = self.step(u)
            gt_states[t + 1] = self._get_clean_state_for_eval()

        obs_traj = GeneralTrajectory(
            trajectory_id=trajectory_id,
            env_id=self.spec.env_id,
            action_type=action_type,
            times=times,
            states=obs_states,
            actions=applied_actions,
            dt=self.dt,
        )
        gt_traj = GeneralTrajectory(
            trajectory_id=f"{trajectory_id}_gt",
            env_id=self.spec.env_id,
            action_type=action_type,
            times=times.copy(),
            states=gt_states,
            actions=applied_actions.copy(),
            dt=self.dt,
        )
        return obs_traj, gt_traj

    def rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        trajectory_id: str = "traj",
        action_type: str = "custom",
    ) -> GeneralTrajectory:
        obs_traj, _ = self.rollout_with_ground_truth(
            initial_state=initial_state,
            actions=actions,
            trajectory_id=trajectory_id,
            action_type=action_type,
        )
        return obs_traj

    @abstractmethod
    def _get_clean_state_for_eval(self) -> np.ndarray:
        """Internal ground-truth snapshot strictly for evaluation separation."""
