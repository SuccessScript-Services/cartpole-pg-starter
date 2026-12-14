"""REINFORCE policy-gradient agent for CartPole-v1 (NumPy only).

The team's training script. It trains one small policy network per seed,
evaluates the greedy policy, and appends one row per stage to
"final output 2.csv" so every change is measured the same way.
"""
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "final output 2.csv"

SEEDS = [0, 1, 2]
EPISODES = 1000
GAMMA = 0.99
HIDDEN = 32
LR = 0.01
EVAL_EPISODES = 20
TARGET = 475


# ---------------------------------------------------------------- policy
def init_policy(rng):
    """Two-layer tanh network: 4 state values -> 32 hidden -> 2 action logits."""
    return {
        "W1": rng.normal(0, 1 / np.sqrt(4), (4, HIDDEN)),
        "b1": np.zeros(HIDDEN),
        "W2": rng.normal(0, 0.01, (HIDDEN, 2)),
        "b2": np.zeros(2),
    }


def forward(policy, states):
    """Return hidden activations and action probabilities for a batch of states."""
    hidden = np.tanh(states @ policy["W1"] + policy["b1"])
    logits = hidden @ policy["W2"] + policy["b2"]
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    return hidden, probs / probs.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- learning
def discounted_returns(rewards, gamma=GAMMA):
    """Return G_t, the discounted reward collected from step t to the end."""
    returns = np.zeros(len(rewards))
    running = 0.0
    for t in range(len(rewards)):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def policy_gradient(policy, states, actions, returns):
    """Gradient of sum_t log pi(a_t | s_t) * G_t with respect to every weight."""
    hidden, probs = forward(policy, states)
    dlogits = (np.eye(2)[actions] - probs) * returns[:, None]
    dhidden = (dlogits @ policy["W2"].T) * (1 - hidden ** 2)
    return {
        "W1": states.T @ dhidden,
        "b1": dhidden.sum(axis=0),
        "W2": hidden.T @ dlogits,
        "b2": dlogits.sum(axis=0),
    }


class Adam:
    def __init__(self, policy, lr):
        self.lr, self.t = lr, 0
        self.m = {k: np.zeros_like(v) for k, v in policy.items()}
        self.v = {k: np.zeros_like(v) for k, v in policy.items()}

    def step(self, policy, grads):
        """Move every weight along the gradient to increase expected return."""
        self.t += 1
        for k in policy:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * grads[k] ** 2
            m_hat = self.m[k] / (1 - 0.9 ** self.t)
            v_hat = self.v[k] / (1 - 0.999 ** self.t)
            policy[k] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


# ---------------------------------------------------------------- episodes
def play_episode(env, policy, rng, seed, greedy=False):
    state, _ = env.reset(seed=seed)
    states, actions, rewards = [], [], []
    done = False
    while not done:
        _, probs = forward(policy, state[None])
        action = int(np.argmax(probs[0])) if greedy else int(rng.choice(2, p=probs[0]))
        states.append(state)
        actions.append(action)
        state, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
    return np.array(states), np.array(actions), np.array(rewards)


def train(seed, episodes=EPISODES, lr=LR):
    """Train one policy from scratch; return its learning curve and greedy evaluation."""
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    policy = init_policy(rng)
    optimizer = Adam(policy, lr)
    curve = []
    for ep in range(episodes):
        states, actions, rewards = play_episode(env, policy, rng, seed * 10_000 + ep)
        returns = discounted_returns(rewards)
        optimizer.step(policy, policy_gradient(policy, states, actions, returns))
        curve.append(len(rewards))
    evals = [len(play_episode(env, policy, rng, 999_000 + k, greedy=True)[2])
             for k in range(EVAL_EPISODES)]
    return {"seed": seed, "curve": curve, "last100": float(np.mean(curve[-100:])),
            "eval": float(np.mean(evals)), "policy": policy}


def random_baseline(episodes=100):
    """Average episode length of a policy that picks actions uniformly at random."""
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(123)
    lengths = []
    for ep in range(episodes):
        env.reset(seed=500_000 + ep)
        done, n = False, 0
        while not done:
            _, _, terminated, truncated, _ = env.step(int(rng.integers(2)))
            done, n = terminated or truncated, n + 1
        lengths.append(n)
    return float(np.mean(lengths))


# ---------------------------------------------------------------- experiment
def run_experiment(seeds=SEEDS):
    """Train every seed, print one line per seed, and return a summary."""
    start = time.time()
    runs = []
    for seed in seeds:
        run = train(seed)
        status = "SOLVED" if min(run["last100"], run["eval"]) >= TARGET else "not solved"
        print(f"seed {seed}: last-100 mean {run['last100']:6.1f} · greedy eval {run['eval']:6.1f}  {status}")
        runs.append(run)
    seconds = round(time.time() - start, 1)
    solved = sum(min(r["last100"], r["eval"]) >= TARGET for r in runs)
    print(f"Solved {solved}/{len(runs)} seeds in {seconds} s")
    return {"runs": runs, "seconds": seconds, "solved": solved, "lr": LR}


def plot_curves(summary, title=""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for run in summary["runs"]:
        smooth = np.convolve(run["curve"], np.ones(20) / 20, mode="valid")
        ax.plot(smooth, label=f"seed {run['seed']}")
    ax.axhline(TARGET, color="gray", linestyle="--", label=f"target {TARGET}")
    ax.set_xlabel("episode")
    ax.set_ylabel("return (20-episode mean)")
    ax.set_ylim(0, 520)
    ax.set_title(title)
    ax.legend(loc="upper left")
    plt.show()


def report(summary, stage, description):
    """Append one row for this stage to final output 2.csv and print it."""
    runs = summary["runs"]
    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "description": description,
        "seeds": len(runs),
        "episodes_per_seed": EPISODES,
        "learning_rate": summary["lr"],
        "last100_mean_per_seed": " / ".join(f"{r['last100']:.1f}" for r in runs),
        "min_last100_mean": round(min(r["last100"] for r in runs), 1),
        "greedy_eval_per_seed": " / ".join(f"{r['eval']:.1f}" for r in runs),
        "min_greedy_eval": round(min(r["eval"] for r in runs), 1),
        "seeds_solved": summary["solved"],
        "seconds": summary["seconds"],
    }
    new_file = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    for key, value in row.items():
        print(f"{key}: {value}")
    print("Row added to final output 2.csv")
