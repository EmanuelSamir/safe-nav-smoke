#!/bin/bash
# =====================================================================
# SLURM CONFIGURATION
# =====================================================================
#SBATCH -p pleiades                         
#SBATCH -w pleiades-0-17                     
#SBATCH --job-name=run_int_all         
#SBATCH --time=24:00:00                     
#SBATCH --cpus-per-task=8                         
#SBATCH --mem=32G  
#SBATCH --gpus=1                          

#SBATCH --output=/home/emunoz/slurm_logs/run_int_all_%j.log
#SBATCH --error=/home/emunoz/slurm_logs/run_int_all_%j.log

# =====================================================================
# ENTORNO DE EJECUCIÓN
# =====================================================================

mkdir -p /home/emunoz/slurm_logs
mkdir -p /data/emunoz/prefect_home
export PREFECT_HOME="/data/emunoz/prefect_home"

cd /home/emunoz/dev/safe-nav-smoke/

# # Run IGNORANT Mode
# echo "======================================"
# echo "RUNNING IGNORANT MODE"
# echo "======================================"
# apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_07_full_integration/run_integration.py --config config_ignorant.yaml

# # Run PERSISTENT Mode
# echo "======================================"
# echo "RUNNING PERSISTENT MODE"
# echo "======================================"
# apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_07_full_integration/run_integration.py --config config_persistent.yaml

# # Run DISCRETE CBF Mode
# echo "======================================"
# echo "RUNNING DISCRETE CBF MODE"
# echo "======================================"
# apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_07_full_integration/run_integration.py --config config_discrete_cbf.yaml

# Run FNO Mode
echo "======================================"
echo "RUNNING FNO MODE"
echo "======================================"
apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_07_full_integration/run_integration.py --config config_fno.yaml

echo "======================================"
echo "ALL MODES COMPLETED SUCCESSFULLY"
echo "======================================"
