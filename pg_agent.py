"""REINFORCE policy-gradient agent for CartPole-v1 (NumPy only).

The team's training script. It trains one small policy network per seed,
logs every episode to TensorBoard (runs/<stage>/seed_<n>), evaluates the
greedy policy, and appends one row per stage to "final output 2.csv" so
every change is measured the same way.
"""
import csv
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
from tensorboardX import SummaryWriter

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "final output 2.csv"
RUNS = ROOT / "runs"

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


def log_episode(writer, ep, length, before, after, states):
    """Write the episode length, policy entropy and weight-update size to TensorBoard."""
    _, probs = forward(before, states)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1).mean()
    update = np.sqrt(sum(((after[k] - before[k]) ** 2).sum() for k in after))
    writer.add_scalar("episode/length", length, ep)
    writer.add_scalar("policy/entropy", float(entropy), ep)
    writer.add_scalar("policy/update_size", float(update), ep)


def train(seed, episodes=EPISODES, lr=LR, writer=None):
    """Train one policy from scratch; return its learning curve and greedy evaluation."""
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    policy = init_policy(rng)
    optimizer = Adam(policy, lr)
    curve = []
    for ep in range(episodes):
        states, actions, rewards = play_episode(env, policy, rng, seed * 10_000 + ep)
        returns = discounted_returns(rewards)
        before = {k: v.copy() for k, v in policy.items()}
        optimizer.step(policy, policy_gradient(policy, states, actions, returns))
        curve.append(len(rewards))
        if writer:
            log_episode(writer, ep, len(rewards), before, policy, states)
    evals = [len(play_episode(env, policy, rng, 999_000 + k, greedy=True)[2])
             for k in range(EVAL_EPISODES)]
    return {"seed": seed, "curve": curve, "last100": float(np.mean(curve[-100:])),
            "eval": float(np.mean(evals)), "policy": policy}


def random_baseline(episodes=EPISODES):
    """Average episode length of a policy that picks actions uniformly at random.

    Also logged to TensorBoard as the run 0_random, the floor every stage must beat.
    """
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(123)
    shutil.rmtree(RUNS / "0_random", ignore_errors=True)
    writer = SummaryWriter(str(RUNS / "0_random"))
    lengths = []
    for ep in range(episodes):
        env.reset(seed=500_000 + ep)
        done, n = False, 0
        while not done:
            _, _, terminated, truncated, _ = env.step(int(rng.integers(2)))
            done, n = terminated or truncated, n + 1
        lengths.append(n)
        writer.add_scalar("episode/length", n, ep)
    writer.close()
    return float(np.mean(lengths))


# ---------------------------------------------------------------- experiment
def run_experiment(name, seeds=SEEDS):
    """Train every seed, log each one to TensorBoard as runs/<name>/seed_<n>, return a summary."""
    shutil.rmtree(RUNS / name, ignore_errors=True)
    start = time.time()
    runs = []
    for seed in seeds:
        writer = SummaryWriter(str(RUNS / name / f"seed_{seed}"))
        run = train(seed, writer=writer)
        writer.close()
        status = "SOLVED" if min(run["last100"], run["eval"]) >= TARGET else "not solved"
        print(f"seed {seed}: last-100 mean {run['last100']:6.1f} · greedy eval {run['eval']:6.1f}  {status}")
        runs.append(run)
    seconds = round(time.time() - start, 1)
    solved = sum(min(r["last100"], r["eval"]) >= TARGET for r in runs)
    print(f"Solved {solved}/{len(runs)} seeds in {seconds} s · TensorBoard run: {name}")
    return {"runs": runs, "seconds": seconds, "solved": solved, "lr": LR}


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
