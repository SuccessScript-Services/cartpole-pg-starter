#!/bin/bash
# Start Jupyter Notebook on this project without opening a browser, in the background:
#     bash scripts/start_notebook.sh
# It prints the link to open in the Chrome "Recording" profile. Stop it with:
#     pkill -f jupyter-notebook
cd "$(dirname "$0")/.." || exit 1
nohup .venv/bin/jupyter notebook --no-browser --ServerApp.root_dir="$PWD" > /tmp/jupyter-cartpole.log 2>&1 &
disown
sleep 5
grep -m1 -o 'http://localhost:[0-9]*/tree?token=[a-f0-9]*' /tmp/jupyter-cartpole.log
