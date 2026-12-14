# CartPole policy-gradient starter

A REINFORCE agent (NumPy policy network + Adam) trained on Gymnasium's CartPole-v1.
It trains, but it never learns to balance the pole.

## Targets
- Every seed (0, 1, 2) solved: mean return over the last 100 training episodes **and** greedy evaluation over 20 episodes ≥ 475
- At most 1000 training episodes per seed
- All seeds trained in ≤ 5 minutes
- The result holds on 5 seeds (0–4)
- One row per stage in `final output 2.csv`

## Run
    python3.12 -m venv .venv && .venv/bin/pip install numpy gymnasium matplotlib notebook ipykernel
    bash scripts/start_notebook.sh      # then open pg_debug.ipynb

`pg_agent.report(summary, stage, description)` appends one row per stage to `final output 2.csv`.
