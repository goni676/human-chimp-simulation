# Cluster Setup & Daily Workflow

## 1. Connect to the cluster

```bash
ssh tau
```

NOTE THAT BY DEFAULT - The SSH alias `tau` points to c-006.cs.tau.ac.il.

## 2. Activate the Python environment

On the remote server:

```bash
bash
source /home/schweiger/users/gonicohen/miniforge3/etc/profile.d/conda.sh
conda activate human-chimp
```

## 3. Navigate to the project

```bash
cd /home/schweiger/users/gonicohen/human-chimp-simulation
```

## 4. Work with VS Code

- Open VS Code on the local machine.
- Cmd + Shift + P
- Remote-SSH: Connect to Host
- Select tau.
- Open the project folder.
- Select the human-chimp Python interpreter.
- Select Python (human-chimp) as the Jupyter kernel.

## 5. Persistent terminal sessions (tmux)

List existing sessions:

```bash
tmux ls
```

Create a new session:

```bash
tmux new -s research
```

Reconnect to an existing session:

```bash
tmux attach -t research
```

Detach without terminating the session:
Ctrl+B, then D.

## 6. Slurm

Account: gpu-research
CPU partition: cpu-killable

Test compute node allocation:

```bash
srun --account=gpu-research --partition=cpu-killable --cpus-per-task=1 --mem=1G --time=00:05:00 hostname
```

Monitor jobs:

```bash
squeue -u gonicohen
```

Submit a batch job:

```bash
sbatch job.sh
```

Cancel a job:

```bash
scancel JOB_ID
```

Do not run computationally intensive tasks
directly on the login node.

## 7. paths

Lab storage:
/home/schweiger

Personal directory:
/home/schweiger/users/gonicohen

Python interpreter:
/home/schweiger/users/gonicohen/miniforge3/envs/human-chimp/bin/python

## 8. links

CS Cluster Documentation:
https://www.cs.tau.ac.il/system/slurm
