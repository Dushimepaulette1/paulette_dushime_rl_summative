"""
Diagnostic: check saved REINFORCE policies for NaN weights and print
their action preference on the starting board. Run from the project
root:

    uv run python check_nan.py

If has_nan is True for a run, or if two different runs print identical
logits, that run's saved model is corrupted and its results.csv row
should not be used in the report until retrained.
"""
import numpy as np
import torch

from training.pg_training import PolicyNet, REINFORCE_EXPERIMENTS

start_obs = np.array([4] * 8 + [0] * 8 + [4] * 8 + [0] * 8,
                     dtype=np.float32) / 64.0

for run in range(1, 11):
    hidden = REINFORCE_EXPERIMENTS[run]["hidden"]
    policy = PolicyNet(hidden=hidden)
    state = torch.load(f"models/pg/reinforce_run_{run}.pt",
                       weights_only=True)
    policy.load_state_dict(state)
    has_nan = any(torch.isnan(p).any().item() for p in policy.parameters())
    with torch.no_grad():
        logits = policy(torch.as_tensor(start_obs))
    best_action = int(torch.argmax(logits).item())
    print(f"run {run:2d}: NaN={has_nan!s:5} best_action={best_action:2d} "
         f"logits={np.round(logits.numpy(), 3)}")
