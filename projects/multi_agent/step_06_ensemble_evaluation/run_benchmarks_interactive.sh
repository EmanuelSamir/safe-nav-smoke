#!/bin/bash

echo "Starting interactive benchmark run..."
PROJECT_ROOT="/home/emunoz/dev/safe-nav-smoke"

cd ${PROJECT_ROOT}

# Comenta las estrategias que no desees ejecutar
STRATEGIES=(
    "pure_epistemic"
    "collage"
    "age_heuristic"
    "instantaneous"
)

for STRAT in "${STRATEGIES[@]}"; do
    echo "=================================================="
    echo "Starting evaluation for strategy: ${STRAT}"
    echo "=================================================="
    
    apptainer exec --nv --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_06_ensemble_evaluation/run_ensemble.py \
        --config projects/multi_agent/step_06_ensemble_evaluation/experiment_cfg.yaml \
        --strategy ${STRAT} \
        --device cuda

    # apptainer exec --bind /data/emunoz:/data /data/emunoz/imgs/python_full.sif /data/emunoz/envs/dev_env/bin/python projects/multi_agent/step_06_ensemble_evaluation/run_ensemble.py \
    #     --config projects/multi_agent/step_06_ensemble_evaluation/experiment_cfg.yaml \
    #     --strategy ${STRAT}

    echo "Finished evaluation for strategy: ${STRAT}"
    echo ""
done

echo "All interactive runs completed!"
