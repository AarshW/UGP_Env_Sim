"""
dataset.py

Loads the drone transition dataset.

Expected CSV columns (your device's final CSV):
    [ignored]    Unnamed:0       — row index, ignored
    [ignored]    TimeUS_diff     — timing, ignored by model
    [state  0]   Roll
    [state  1]   Pitch
    [state  2]   Yaw
    [state  3]   x_axis
    [state  4]   y_axis
    [state  5]   Alt
    [state  6]   GrX
    [state  7]   GrY
    [state  8]   GrZ
    [state  9]   AcX
    [state 10]   AcY
    [state 11]   AcZ
    [state 12]   vx
    [state 13]   vy
    [state 14]   vz
    [action  0]  C1_Roll
    [action  1]  C2_Pitch
    [action  2]  C3_Throttle
    [action  3]  flap_freq       — C3_Throttle / 32
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
import pickle

# ── Dimensions ───────────────────────────────────────────────────────────────
STATE_DIM  = 15
ACTION_DIM = 4

STATE_COLS = [
    "Roll", "Pitch", "Yaw",
    "x_axis", "y_axis", "Alt",
    "GrX", "GrY", "GrZ",
    "AcX", "AcY", "AcZ",
    "vx", "vy", "vz",
]
ACTION_COLS = ["C1_Roll", "C2_Pitch", "C3_Throttle", "flap_freq"]

# ── Normalizer ────────────────────────────────────────────────────────────────

class Normalizer:
    def __init__(self):
        self.state_mean  = None
        self.state_std   = None
        self.action_mean = None
        self.action_std  = None

    def fit(self, states: np.ndarray, actions: np.ndarray):
        self.state_mean  = states.mean(axis=0).astype(np.float32)
        self.state_std   = (states.std(axis=0) + 1e-8).astype(np.float32)
        self.action_mean = actions.mean(axis=0).astype(np.float32)
        self.action_std  = (actions.std(axis=0) + 1e-8).astype(np.float32)

    def normalize_state(self, s: np.ndarray) -> np.ndarray:
        return ((s - self.state_mean) / self.state_std).astype(np.float32)

    def denormalize_state(self, s: np.ndarray) -> np.ndarray:
        return (s * self.state_std + self.state_mean).astype(np.float32)

    def normalize_action(self, a: np.ndarray) -> np.ndarray:
        return ((a - self.action_mean) / self.action_std).astype(np.float32)

    def denormalize_action(self, a: np.ndarray) -> np.ndarray:
        return (a * self.action_std + self.action_mean).astype(np.float32)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Normalizer":
        with open(path, "rb") as f:
            return pickle.load(f)


# ── Dataset ───────────────────────────────────────────────────────────────────

class DroneTransitionDataset(Dataset):
    """
    Each sample: (norm_state, norm_action, delta)
    where delta = normalize(next_state) - normalize(state)
    """

    def __init__(
        self,
        states:      np.ndarray,
        actions:     np.ndarray,
        next_states: np.ndarray,
        normalizer:  Normalizer,
    ):
        ns  = normalizer.normalize_state(states)
        na  = normalizer.normalize_action(actions)
        nns = normalizer.normalize_state(next_states)

        self.states  = torch.tensor(ns,        dtype=torch.float32)
        self.actions = torch.tensor(na,        dtype=torch.float32)
        self.deltas  = torch.tensor(nns - ns,  dtype=torch.float32)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx], self.deltas[idx]


# ── Loader ────────────────────────────────────────────────────────────────────

def load_dataset(
    csv_path:     str,
    val_fraction: float = 0.1,
    batch_size:   int   = 256,
) -> dict:
    """
    Reads CSV, builds normalizer, returns train/val DataLoaders.
    Columns TimeUS_diff and the row index are automatically ignored.
    flap_freq is computed here if not already present in the CSV.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, index_col=0)   # drops the Unnamed:0 index

    # Drop TimeUS_diff — not used by the model
    if "TimeUS_diff" in df.columns:
        df = df.drop(columns=["TimeUS_diff"])

    # Compute flap_freq if not already present
    if "flap_freq" not in df.columns:
        print("  flap_freq column not found — computing as C3_Throttle / 32")
        df["flap_freq"] = df["C3_Throttle"] / 32.0

    # Validate all required columns exist
    missing_state  = [c for c in STATE_COLS  if c not in df.columns]
    missing_action = [c for c in ACTION_COLS if c not in df.columns]
    if missing_state or missing_action:
        raise ValueError(
            f"Missing state cols: {missing_state}\n"
            f"Missing action cols: {missing_action}\n"
            f"Available: {df.columns.tolist()}")

    states  = df[STATE_COLS].values.astype(np.float32)   # (N, 15)
    actions = df[ACTION_COLS].values.astype(np.float32)  # (N, 4)

    # Consecutive transitions: row i → row i+1
    s      = states[:-1]
    a      = actions[:-1]
    s_next = states[1:]
    N      = len(s)

    print(f"Loaded {N} transitions from {csv_path}")
    print(f"  State  cols ({STATE_DIM}): {STATE_COLS}")
    print(f"  Action cols ({ACTION_DIM}): {ACTION_COLS}")

    # Fit normalizer on training data
    normalizer = Normalizer()
    normalizer.fit(s, a)

    full_ds = DroneTransitionDataset(s, a, s_next, normalizer)

    n_val   = int(N * val_fraction)
    n_train = N - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  drop_last=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, drop_last=False, num_workers=0)

    print(f"  Train: {n_train}  |  Val: {n_val}")

    return {
        "train_loader": train_loader,
        "val_loader":   val_loader,
        "normalizer":   normalizer,
        "state_dim":    STATE_DIM,
        "action_dim":   ACTION_DIM,
        "n_train":      n_train,
        "n_val":        n_val,
    }
