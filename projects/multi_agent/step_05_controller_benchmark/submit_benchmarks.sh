#!/bin/bash

# Generar un timestamp único para el output_dir compartido por todos los jobs
TIMESTAMP=$(date +"%Y-%m-%d/%H-%M-%S")
PROJECT_ROOT="/home/emunoz/dev/safe-nav-smoke"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/multi_agent_experiment/benchmark_controller/${TIMESTAMP}"

# Crear el directorio base
mkdir -p "$OUTPUT_DIR"
echo "Output directory created: $OUTPUT_DIR"

# Lista de controladores a paralelizar (puedes ajustar esta lista a los 5 que decidas dejar)
CONTROLLERS=(
    # "nominal"
    # "cbf_filter"
    # "cbf_dual_guard"
    # "hj_filter"
    # "hj_dual_guard"
    "hj_online_dual_guard"
    "hj_online_filter"
)

# Enviar un job a SLURM por cada controlador
for CTRL in "${CONTROLLERS[@]}"; do
    echo "Submitting benchmark for controller: $CTRL"
    
    sbatch <<EOF
#!/bin/bash
#SBATCH -p pleiades
#SBATCH -w pleiades-0-17
#SBATCH --job-name=bench_${CTRL}
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/home/emunoz/slurm_logs/bench_${CTRL}_%j.log
#SBATCH --error=/home/emunoz/slurm_logs/bench_${CTRL}_%j.log
#SBATCH --gpus=1

export PREFECT_HOME="/data/emunoz/prefect_home"
export TARGET_CONTROLLER="${CTRL}"
export BENCHMARK_OUTPUT_DIR="${OUTPUT_DIR}"

cd ${PROJECT_ROOT}

apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_05_controller_benchmark/benchmark.py
EOF

done

echo "================================================================"
echo "All jobs submitted successfully to SLURM!"
echo "Check queue status with: squeue -u emunoz"
echo "Output directory for this benchmark run: $OUTPUT_DIR"
echo "================================================================"

