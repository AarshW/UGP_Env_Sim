"""
train_dynamics.py

Trains the probabilistic ensemble dynamics model.

Usage:
    python train_dynamics.py --data path/to/your_dataset_with_velocities.csv

Saves:
    checkpoints/dynamics_model.pt
    checkpoints/normalizer.pkl
"""

import argparse
import os
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import load_dataset
from dynamics_model import EnsembleDynamicsModel


def train_one_epoch(model, loader, optimizers, device):
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for states, actions, deltas in loader:
        states  = states.to(device)
        actions = actions.to(device)
        deltas  = deltas.to(device)
        batch_loss = 0.0
        for member, opt in zip(model.members, optimizers):
            opt.zero_grad()
            mu, log_var = member(states, actions)
            loss = member.gaussian_nll_loss(mu, log_var, deltas)
            loss.backward()
            nn.utils.clip_grad_norm_(member.parameters(), max_norm=1.0)
            opt.step()
            batch_loss += loss.item()
        total_loss += batch_loss / len(model.members)
        n_batches  += 1
    return total_loss / n_batches


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_mse = 0.0
    n_batches  = 0
    for states, actions, deltas in loader:
        states  = states.to(device)
        actions = actions.to(device)
        deltas  = deltas.to(device)
        all_means = []
        for member in model.members:
            mu, _ = member(states, actions)
            all_means.append(mu)
        mean_pred = torch.stack(all_means).mean(dim=0)
        total_mse += ((mean_pred - deltas) ** 2).mean().item()
        n_batches  += 1
    return total_mse / n_batches


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    os.makedirs("checkpoints", exist_ok=True)

    data = load_dataset(args.data, val_fraction=0.1, batch_size=args.batch_size)
    data["normalizer"].save("checkpoints/normalizer.pkl")
    print("Normalizer saved.")

    model = EnsembleDynamicsModel(
        state_dim   = data["state_dim"],
        action_dim  = data["action_dim"],
        n_members   = args.n_members,
        hidden_size = 200,
        device      = device,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Ensemble: {args.n_members} members, {total_params:,} params")
    print(f"  Input dim:  {data['state_dim'] + data['action_dim']}  "
          f"(state {data['state_dim']} + action {data['action_dim']})")
    print(f"  Output dim: {data['state_dim']}  (state delta)")

    optimizers = [Adam(m.parameters(), lr=args.lr, weight_decay=1e-5)
                  for m in model.members]
    schedulers = [CosineAnnealingLR(o, T_max=args.epochs, eta_min=1e-5)
                  for o in optimizers]

    best_val = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, data["train_loader"], optimizers, device)
        val_mse    = validate(model, data["val_loader"], device)
        for s in schedulers:
            s.step()

        print(f"Epoch {epoch:4d}/{args.epochs}  "
              f"train_nll={train_loss:.5f}  "
              f"val_mse={val_mse:.6f}  "
              f"({time.time()-t0:.1f}s)")

        if val_mse < best_val:
            best_val = val_mse
            patience_counter = 0
            torch.save(model.state_dict(), "checkpoints/dynamics_model.pt")
            print(f"  ✓ Saved (val_mse={best_val:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nDone. Best val MSE: {best_val:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       required=True)
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--n_members",  type=int,   default=5)
    parser.add_argument("--patience",   type=int,   default=20)
    args = parser.parse_args()
    main(args)
