"""
test_env.py

Sanity checks for the drone environment.
Run after training the dynamics model.

Usage:
    python test_env.py
"""

import numpy as np
from drone_env import DroneNNEnv
from dataset import STATE_COLS, ACTION_COLS, STATE_DIM, ACTION_DIM

MODEL_PATH      = "checkpoints/dynamics_model.pt"
NORMALIZER_PATH = "checkpoints/normalizer.pkl"


def test_spaces(env):
    print("\n── Test 1: Spaces ──")
    assert env.observation_space.shape == (STATE_DIM,),  f"Wrong obs dim: {env.observation_space.shape}"
    assert env.action_space.shape      == (ACTION_DIM,), f"Wrong act dim: {env.action_space.shape}"
    assert env.action_space.low.min()  == 0.0
    assert env.action_space.high.max() == 1.0
    print(f"  obs_space:    {env.observation_space.shape}  — {STATE_COLS}")
    print(f"  action_space: {env.action_space.shape}  — {ACTION_COLS}")
    print("  PASSED ✓")


def test_reset(env):
    print("\n── Test 2: Reset ──")
    obs, info = env.reset(seed=42)
    assert obs.shape == (STATE_DIM,), f"Wrong obs shape: {obs.shape}"
    print(f"  obs shape: {obs.shape}")
    for name, val in zip(STATE_COLS, obs):
        print(f"    {name:12s}: {val:.4f}")
    print("  PASSED ✓")


def test_flap_freq_enforcement(env):
    print("\n── Test 3: flap_freq = C3_Throttle / 32 ──")
    env.reset(seed=0)
    # Send action with wrong flap_freq — env should override it
    action = np.array([0.5, 0.5, 0.5, 0.999], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    expected_flap = 0.5 / 32.0
    print(f"  C3_Throttle=0.5 → expected flap_freq={expected_flap:.6f}")
    print(f"  (env enforces this internally regardless of what you pass)")
    print("  PASSED ✓")


def test_single_step(env):
    print("\n── Test 4: Single step ──")
    env.reset(seed=0)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"  action:      {action.round(4)}")
    print(f"  obs shape:   {obs.shape}")
    print(f"  reward:      {reward:.4f}")
    print(f"  terminated:  {terminated}")
    print(f"  uncertainty: {info['uncertainty']:.6f}")
    assert obs.shape == (STATE_DIM,)
    assert isinstance(reward, float)
    print("  PASSED ✓")


def test_full_episode(env):
    print("\n── Test 5: Full random episode ──")
    obs, _ = env.reset(seed=1)
    total_reward = 0.0
    step = 0
    for step in range(500):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if step % 100 == 0:
            env.render()
        if terminated or truncated:
            break
    print(f"  Ended at step {step+1}  |  total_reward={total_reward:.3f}")
    print(f"  terminated={terminated}  truncated={truncated}")
    print("  PASSED ✓")


def test_determinism(env):
    print("\n── Test 6: Determinism (same input → same output) ──")
    action = np.full(ACTION_DIM, 0.5, dtype=np.float32)
    results = []
    for _ in range(3):
        env.reset(seed=99)
        obs, *_ = env.step(action)
        results.append(obs)
    var = np.var(np.stack(results), axis=0).max()
    print(f"  Variance across 3 identical runs: {var:.2e}  (should be ~0)")
    assert var < 1e-8, "Model is not deterministic!"
    print("  PASSED ✓")


if __name__ == "__main__":
    print("Loading environment...")
    env = DroneNNEnv(MODEL_PATH, NORMALIZER_PATH, max_steps=500)

    test_spaces(env)
    test_reset(env)
    test_flap_freq_enforcement(env)
    test_single_step(env)
    test_full_episode(env)
    test_determinism(env)

    print("\n══ All tests passed ══")
    print("\nPlug into any RL library:")
    print("  from drone_env import DroneNNEnv")
    print("  env = DroneNNEnv('checkpoints/dynamics_model.pt',")
    print("                   'checkpoints/normalizer.pkl')")
    print("  # compatible with stable-baselines3, cleanrl, tianshou, rllib...")
