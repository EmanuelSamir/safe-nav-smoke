#!/bin/bash

# Generar un timestamp único para el output_dir compartido
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
PROJECT_ROOT="/home/emunoz/dev/safe-nav-smoke"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/multi_agent_experiment/ensemble/benchmarks/${TIMESTAMP}"

# Crear el directorio base
mkdir -p "$OUTPUT_DIR"
echo "Output directory created: $OUTPUT_DIR"

echo "Submitting a single sequential job..."

sbatch <<EOF
#!/bin/bash
# =====================================================================
# SLURM CONFIGURATION
# =====================================================================
#SBATCH -p pleiades                         
#SBATCH -w pleiades-0-17                     
#SBATCH --job-name=ens_bench         
#SBATCH --time=24:00:00                     
#SBATCH --cpus-per-task=8                         
#SBATCH --mem=32G  
#SBATCH --gpus=1                          

#SBATCH --output=${OUTPUT_DIR}/benchmark_%j.out
#SBATCH --error=${OUTPUT_DIR}/benchmark_%j.err

# =====================================================================
# ENTORNO DE EJECUCIÓN
# =====================================================================

mkdir -p /home/emunoz/slurm_logs
mkdir -p /data/emunoz/prefect_home
export PREFECT_HOME="/data/emunoz/prefect_home"

cd ${PROJECT_ROOT}

# Lista de estrategias a ejecutar secuencialmente. 
# Puedes comentar con '#' las que no quieras correr en este batch.
STRATEGIES=(
    "pure_epistemic"
    "collage"
    "age_heuristic"
    "instantaneous"
)

for STRAT in "\${STRATEGIES[@]}"; do
    echo "=================================================="
    echo "Starting evaluation for strategy: \${STRAT}"
    echo "=================================================="
    
    apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_06_ensemble_evaluation/run_ensemble.py \
        --config projects/multi_agent/step_06_ensemble_evaluation/experiment_cfg.yaml \
        --strategy \${STRAT} \
        --device cuda
        
    echo "Finished evaluation for strategy: \${STRAT}"
    echo ""
done

echo "Job execution completed!"
EOF

echo "Job submitted to SLURM!"
