#!/bin/bash
# Start Jupyter Notebook and TensorBoard on this project, in the background, without opening a browser:
#     bash scripts/start_notebook.sh
# It prints two links to open in the Chrome "Recording" profile:
#     TensorBoard  http://localhost:6006/      (main app: reads runs/)
#     Jupyter      http://localhost:8888/tree?token=...
# Stop both with:
#     pkill -f jupyter-notebook; pkill -f "tensorboard --logdir"
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs
nohup .venv/bin/tensorboard --logdir runs --port 6006 --reload_interval 5 > /tmp/tensorboard-cartpole.log 2>&1 &
disown
nohup .venv/bin/jupyter notebook --no-browser --ServerApp.root_dir="$PWD" > /tmp/jupyter-cartpole.log 2>&1 &
disown
sleep 6
echo "TensorBoard: http://localhost:6006/"
echo "Jupyter:     $(grep -m1 -o 'http://localhost:[0-9]*/tree?token=[a-f0-9]*' /tmp/jupyter-cartpole.log)"
