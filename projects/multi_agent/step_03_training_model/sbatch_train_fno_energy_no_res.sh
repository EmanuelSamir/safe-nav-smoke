#!/bin/bash
# =====================================================================
# SLURM CONFIGURATION
# =====================================================================
#SBATCH -p pleiades                         
#SBATCH -w pleiades-0-17                  
#SBATCH --job-name=train_fno_energy         
#SBATCH --time=24:00:00                     
#SBATCH --cpus-per-task=16                   
#SBATCH --gpus=1                            
#SBATCH --mem=64G                           

#SBATCH --output=/home/emunoz/slurm_logs/train_fno_energy_no_res_%j.log
#SBATCH --error=/home/emunoz/slurm_logs/train_fno_energy_no_res_%j.log

# =====================================================================
# ENTORNO DE EJECUCIÓN
# =====================================================================

mkdir -p /home/emunoz/slurm_logs
mkdir -p /data/emunoz/prefect_home
export PREFECT_HOME="/data/emunoz/prefect_home"

cd /home/emunoz/dev/safe-nav-smoke/

# Launch with the specific YAML config
apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_03_training_model/run_fno.py --config fno_config_energy_no_res.yaml
