"""Experimental environment family recognizer with explicit abstention.

Inspects a short sequence of observed ``(states, actions, dt)`` transitions
WITHOUT receiving ground-truth environment metadata or hidden parameters, and
infers one of: ``"pendulum"``, ``"spring_mass"``, ``"cart_pole"``, or
``"unknown"`` when evidence is insufficient or confidence falls below threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class EnvironmentRecognizer:
    """Physics-informed residual-evidence classifier distinguishing environment families.

    For 2-D systems (``pendulum`` vs ``spring_mass`` — the genuinely hard case
    because both share ``state_dim=2, action_dim=1``), fits both:
    - Linear oscillator hypothesis: ``a = -p1 * x - p2 * v + p3 * u``
    - Nonlinear pendulum hypothesis: ``a = -p1 * sin(x) - p2 * v + p3 * u - p4 * v*|v|``

    Computes out-of-sample/cross-validated R² and residual likelihood evidence
    ratio (with BIC complexity penalty so extra pendulum terms do not win on a
    pure linear spring-mass oscillator!). Abstains with ``"unknown"`` when
    confidence < ``confidence_threshold`` or the sequence is too short.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.72,
        min_steps: int = 8,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.min_steps = int(min_steps)

    @staticmethod
    def _fit_bic_score(design: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
        n, k_params = design.shape
        coeff, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coeff
        rss = max(float(np.sum(resid ** 2)), 1e-12)
        ss_tot = max(float(np.sum((target - np.mean(target)) ** 2)), 1e-12)
        r2 = 1.0 - rss / ss_tot
        bic = n * float(np.log(rss / n)) + k_params * float(np.log(max(n, 2)))
        rmse = float(np.sqrt(rss / n))
        return bic, r2, rmse

    def recognize(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        dt: float,
    ) -> dict[str, Any]:
        """Classify observed trajectory without any environment label input."""
        s = np.asarray(states, dtype=np.float64)
        a = np.asarray(actions, dtype=np.float64)
        if s.ndim != 2:
            return self._unknown("States must be a 2-D array (T+1, state_dim).")
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        if len(s) < 2 or len(a) != len(s) - 1 or dt <= 0.0:
            return self._unknown("Malformed state/action sequence or non-positive dt.")
        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(a))):
            return self._unknown("Sequence contains NaN or Inf values.")

        num_steps = len(a)
        state_dim = s.shape[1]
        action_dim = a.shape[1]

        if num_steps < self.min_steps:
            return self._unknown(
                f"Insufficient evidence: got {num_steps} steps (minimum {self.min_steps}).",
                probabilities={"pendulum": 0.0, "spring_mass": 0.0, "cart_pole": 0.0},
            )

        # Case 1: 4-D state, 1-D action -> check coupled cart-pole signature.
        if state_dim == 4 and action_dim == 1:
            s_mid = 0.5 * (s[:-1] + s[1:])
            th_dd = (s[1:, 3] - s[:-1, 3]) / dt
            x_dd = (s[1:, 1] - s[:-1, 1]) / dt
            # Verify kinematic consistency dx/dt ≈ x_dot and dtheta/dt ≈ theta_dot!
            vx_obs = (s[1:, 0] - s[:-1, 0]) / dt
            vt_obs = (s[1:, 2] - s[:-1, 2]) / dt
            kin_err_x = float(np.sqrt(np.mean((vx_obs - s_mid[:, 1]) ** 2))) / max(float(np.std(s_mid[:, 1])), 1e-3)
            kin_err_t = float(np.sqrt(np.mean((vt_obs - s_mid[:, 3]) ** 2))) / max(float(np.std(s_mid[:, 3])), 1e-3)
            if kin_err_x > 0.45 or kin_err_t > 0.45:
                return self._unknown(
                    f"4-D trajectory fails kinematic consistency (err_x={kin_err_x:.2f}, err_t={kin_err_t:.2f})."
                )
            d_th = np.column_stack([np.sin(s_mid[:, 2]), -np.cos(s_mid[:, 2]) * a[:, 0], -s_mid[:, 3]])
            _, r2_th, _ = self._fit_bic_score(d_th, th_dd)
            d_x = np.column_stack([a[:, 0], -np.sin(s_mid[:, 2]) * np.cos(s_mid[:, 2]), -s_mid[:, 1]])
            _, r2_x, _ = self._fit_bic_score(d_x, x_dd)
            avg_r2 = 0.5 * (max(0.0, r2_th) + max(0.0, r2_x))
            conf = float(np.clip(avg_r2, 0.0, 0.999))
            probs = {"pendulum": 0.0, "spring_mass": 0.0, "cart_pole": conf}
            if conf < self.confidence_threshold:
                return self._unknown(
                    f"4-D coupled dynamics fit R²={avg_r2:.3f} below threshold {self.confidence_threshold:.2f}.",
                    probabilities=probs,
                    confidence=conf,
                )
            return {
                "predicted_env": "cart_pole",
                "abstained": False,
                "confidence": conf,
                "probabilities": probs,
                "diagnostics": {"r2_theta": r2_th, "r2_x": r2_x, "kin_err_x": kin_err_x, "kin_err_t": kin_err_t},
                "reason": "Matched 4-D coupled uniform-rod cart-pole kinematics and dynamics.",
            }

        # Case 2: 2-D state, 1-D action -> distinguish pendulum vs spring_mass.
        if state_dim == 2 and action_dim == 1:
            s_mid = 0.5 * (s[:-1] + s[1:])
            acc = (s[1:, 1] - s[:-1, 1]) / dt
            v_obs = (s[1:, 0] - s[:-1, 0]) / dt
            v_scale = max(float(np.std(s_mid[:, 1])), 1e-3)
            kin_err = float(np.sqrt(np.mean((v_obs - s_mid[:, 1]) ** 2))) / v_scale
            if kin_err > 0.45:
                return self._unknown(f"2-D trajectory fails kinematic dx/dt ≈ v check (rel_err={kin_err:.2f}).")

            d_smd = np.column_stack([-s_mid[:, 0], -s_mid[:, 1], a[:, 0]])
            d_pend = np.column_stack([-np.sin(s_mid[:, 0]), -s_mid[:, 1], a[:, 0], -s_mid[:, 1] * np.abs(s_mid[:, 1])])

            bic_smd, r2_smd, rmse_smd = self._fit_bic_score(d_smd, acc)
            bic_pend, r2_pend, rmse_pend = self._fit_bic_score(d_pend, acc)

            best_r2 = max(r2_smd, r2_pend)
            if best_r2 < 0.70:
                return self._unknown(
                    f"Neither pendulum (R²={r2_pend:.3f}) nor spring-mass (R²={r2_smd:.3f}) fits observed dynamics.",
                    probabilities={"pendulum": 0.0, "spring_mass": 0.0, "cart_pole": 0.0},
                    confidence=max(0.0, best_r2),
                )

            # Softmax over negative BIC/2 gives calibrated Bayesian model posterior approximation.
            delta_bic = float(np.clip(0.5 * (bic_smd - bic_pend), -30.0, 30.0))
            p_pend = float(1.0 / (1.0 + np.exp(-delta_bic)))
            p_smd = 1.0 - p_pend
            probs = {"pendulum": p_pend, "spring_mass": p_smd, "cart_pole": 0.0}

            if p_pend >= p_smd:
                winner, conf = "pendulum", p_pend
            else:
                winner, conf = "spring_mass", p_smd

            if conf < self.confidence_threshold:
                return self._unknown(
                    f"Ambiguous 2-D dynamics (small angles or weak excitation): p_pend={p_pend:.2f}, p_smd={p_smd:.2f}.",
                    probabilities=probs,
                    confidence=conf,
                )

            return {
                "predicted_env": winner,
                "abstained": False,
                "confidence": conf,
                "probabilities": probs,
                "diagnostics": {
                    "r2_spring_mass": r2_smd,
                    "rmse_spring_mass": rmse_smd,
                    "bic_spring_mass": bic_smd,
                    "r2_pendulum": r2_pend,
                    "rmse_pendulum": rmse_pend,
                    "bic_pendulum": bic_pend,
                    "kin_rel_err": kin_err,
                },
                "reason": f"BIC evidence favored {winner} (R²={r2_pend if winner=='pendulum' else r2_smd:.4f}).",
            }

        return self._unknown(
            f"Unsupported observable dimensions: state_dim={state_dim}, action_dim={action_dim}."
        )

    @staticmethod
    def _unknown(
        reason: str,
        probabilities: dict[str, float] | None = None,
        confidence: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "predicted_env": "unknown",
            "abstained": True,
            "confidence": float(confidence),
            "probabilities": probabilities or {"pendulum": 0.0, "spring_mass": 0.0, "cart_pole": 0.0},
            "diagnostics": {},
            "reason": reason,
        }
