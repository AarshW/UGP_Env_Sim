"""
drone_env.py

Gymnasium environment backed by the trained neural network dynamics model.

State  (15,): Roll, Pitch, Yaw, x, y, Alt, GrX, GrY, GrZ, AcX, AcY, AcZ, vx, vy, vz
Action  (4,): C1_Roll, C2_Pitch, C3_Throttle, flap_freq  — all in [0, 1]
              flap_freq = C3_Throttle / 32  (enforced automatically if needed)

Usage:
    env = DroneNNEnv("checkpoints/dynamics_model.pt",
                     "checkpoints/normalizer.pkl")
    obs, _ = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch

from dynamics_model import EnsembleDynamicsModel
from dataset import Normalizer, STATE_DIM, ACTION_DIM, STATE_COLS, ACTION_COLS

# State index references for reward / termination logic
IDX_ROLL  = 0
IDX_PITCH = 1
IDX_YAW   = 2
IDX_X     = 3
IDX_Y     = 4
IDX_ALT   = 5
IDX_GRX   = 6
IDX_GRY   = 7
IDX_GRZ   = 8
IDX_ACX   = 9
IDX_ACY   = 10
IDX_ACZ   = 11
IDX_VX    = 12
IDX_VY    = 13
IDX_VZ    = 14

# Action indices
IDX_A_ROLL     = 0
IDX_A_PITCH    = 1
IDX_A_THROTTLE = 2
IDX_A_FLAP     = 3


class DroneNNEnv(gym.Env):
    """
    Neural-network-based dynamics environment for the bird drone.

    Args:
        model_path:            Path to saved EnsembleDynamicsModel weights
        normalizer_path:       Path to saved Normalizer
        max_steps:             Episode length before truncation
        uncertainty_threshold: Terminate if ensemble disagreement exceeds this
        device:                "cpu" or "cuda"
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path:            str,
        normalizer_path:       str,
        max_steps:             int   = 500,
        uncertainty_threshold: float = np.inf,   # set a value to enable early termination
        device:                str   = "cpu",
    ):
        super().__init__()
        self.max_steps             = max_steps
        self.uncertainty_threshold = uncertainty_threshold
        self.device                = device

        # Load normalizer
        self.normalizer = Normalizer.load(normalizer_path)

        # Load dynamics model
        self.model = EnsembleDynamicsModel(
            state_dim  = STATE_DIM,
            action_dim = ACTION_DIM,
            n_members  = 5,
            device     = device,
        )
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        print(f"Loaded dynamics model: {model_path}")
        print(f"  State dim: {STATE_DIM}  |  Action dim: {ACTION_DIM}")

        # Observation space — raw (denormalized) state
        self.observation_space = spaces.Box(
            low  = np.full(STATE_DIM, -np.inf, dtype=np.float32),
            high = np.full(STATE_DIM,  np.inf, dtype=np.float32),
            dtype=np.float32,
        )

        # Action space — all channels in [0, 1]
        self.action_space = spaces.Box(
            low  = np.zeros(ACTION_DIM, dtype=np.float32),
            high = np.ones( ACTION_DIM, dtype=np.float32),
            dtype=np.float32,
        )

        self._state_raw  = None
        self._step_count = 0

    # ── Gym API ───────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Start near the mean state with small noise
        mean  = self.normalizer.state_mean
        std   = self.normalizer.state_std
        noise = self.np_random.normal(0, 0.05, size=STATE_DIM).astype(np.float32)
        self._state_raw  = (mean + noise * std).astype(np.float32)
        self._step_count = 0

        return self._state_raw.copy(), {}

    def step(self, action: np.ndarray):
        action = np.clip(action, 0.0, 1.0).astype(np.float32)

        # Enforce flap_freq = C3_Throttle / 32
        action[IDX_A_FLAP] = action[IDX_A_THROTTLE] / 32.0

        # Normalize for model input
        norm_state  = self.normalizer.normalize_state(self._state_raw)
        norm_action = self.normalizer.normalize_action(action)

        # Uncertainty check
        uncertainty = self.model.uncertainty(norm_state, norm_action)

        # Predict normalized delta → denormalize → next raw state
        norm_delta      = self.model.predict(norm_state, norm_action)
        norm_next_state = norm_state + norm_delta
        next_state_raw  = self.normalizer.denormalize_state(norm_next_state)

        # Reward, termination, truncation
        reward     = self._compute_reward(self._state_raw, action, next_state_raw)
        terminated = self._is_terminated(next_state_raw)
        self._step_count += 1
        truncated  = self._step_count >= self.max_steps

        if uncertainty > self.uncertainty_threshold:
            terminated = True
            reward    -= 1.0

        self._state_raw = next_state_raw

        info = {"uncertainty": uncertainty, "step": self._step_count}
        return next_state_raw.copy(), reward, terminated, truncated, info

    def render(self):
        s = self._state_raw
        print(f"Step {self._step_count:4d} | "
              f"pos=({s[IDX_X]:.2f}, {s[IDX_Y]:.2f}, {s[IDX_ALT]:.2f}) | "
              f"rpy=({s[IDX_ROLL]:.2f}, {s[IDX_PITCH]:.2f}, {s[IDX_YAW]:.2f}) | "
              f"vel=({s[IDX_VX]:.2f}, {s[IDX_VY]:.2f}, {s[IDX_VZ]:.2f})")

    # ── Reward ────────────────────────────────────────────────────────────────
    # TODO: define your task-specific reward here.
    # Current: generic stability reward — penalise drift, reward staying level.

    def _compute_reward(self, state, action, next_state):
        # Altitude: penalise deviation from a target height
        target_alt = self.normalizer.state_mean[IDX_ALT]   # hover near dataset mean
        r_alt  = -abs(next_state[IDX_ALT] - target_alt)

        # Velocity: penalise large velocities
        vel    = next_state[IDX_VX:IDX_VZ+1]
        r_vel  = -0.1 * float(np.linalg.norm(vel))

        # Orientation: penalise large roll/pitch
        r_ori  = -0.1 * (abs(next_state[IDX_ROLL]) + abs(next_state[IDX_PITCH]))

        # Control effort: penalise extremes
        r_ctrl = -0.05 * float(np.linalg.norm(action - 0.5))

        # Alive bonus
        r_alive = 1.0

        return float(r_alt + r_vel + r_ori + r_ctrl + r_alive)

    # ── Termination ───────────────────────────────────────────────────────────
    # TODO: adjust bounds to match your drone's physical limits.

    def _is_terminated(self, state):
        # Crashed
        if state[IDX_ALT] < 0.0:
            return True
        # Too high
        if state[IDX_ALT] > 50.0:
            return True
        # Drifted too far
        if abs(state[IDX_X]) > 200.0 or abs(state[IDX_Y]) > 200.0:
            return True
        # Excessive angular rates
        if np.linalg.norm(state[IDX_GRX:IDX_GRZ+1]) > 50.0:
            return True
        return False
