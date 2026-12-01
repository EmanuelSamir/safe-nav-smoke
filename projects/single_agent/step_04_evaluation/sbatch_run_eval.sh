#!/bin/bash
# =====================================================================
# SLURM CONFIGURATION
# =====================================================================
#SBATCH -p pleiades                         
#SBATCH -w pleiades-0-17                     
#SBATCH --job-name=evaluation_rollout         
#SBATCH --time=12:00:00                     
#SBATCH --cpus-per-task=8                         
#SBATCH --mem=32G    
#SBATCH --gpus=1                          

#SBATCH --output=/home/emunoz/slurm_logs/evaluation_rollout_%j.log
#SBATCH --error=/home/emunoz/slurm_logs/evaluation_rollout_%j.log

# =====================================================================
# ENTORNO DE EJECUCIÓN
# =====================================================================

mkdir -p /home/emunoz/slurm_logs
mkdir -p /data/emunoz/prefect_home
export PREFECT_HOME="/data/emunoz/prefect_home"

cd /home/emunoz/dev/safe-nav-smoke/

# Launch with the specific YAML config
apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/single_agent/step_04_evaluation/generate_rollouts.py