import os
import sys
import yaml
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

sys.path.append(os.getcwd())

from projects.multi_agent.step_04_evaluation.schema import EvaluationConfig
from src.models.lightning_conv_lstm import ConvLSTMLightningModule
from src.models.lightning_fno import FNOLightningModule
from src.models.shared.datasets import SequentialDataset
from src.models.shared.base_lightning import make_times
from src.models.shared.schemas import (
    TrainingConfig, FNOTrainingConfig, ConvLSTMTrainingConfig,
    TrainingDataConfig, TrainingLossConfig, TrainingOptimizerConfig, 
    TrainingCheckpointConfig, TrainingVisualizerConfig,
    ModelConfig, FNOConfig, ConvLSTMConfig,
    DiagonalHeadConfig, LowRankHeadConfig
)

torch.serialization.add_safe_globals([
    TrainingConfig, FNOTrainingConfig, ConvLSTMTrainingConfig,
    TrainingDataConfig, TrainingLossConfig, TrainingOptimizerConfig, 
    TrainingCheckpointConfig, TrainingVisualizerConfig,
    ModelConfig, FNOConfig, ConvLSTMConfig,
    DiagonalHeadConfig, LowRankHeadConfig
])

def load_config() -> EvaluationConfig:
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        yaml_data = yaml.safe_load(f) or {}
    return EvaluationConfig.model_validate(yaml_data)

def generate_rollouts():
    cfg = load_config()
    
    output_root = Path(os.getcwd()) / "outputs" / cfg.project_name / cfg.sub_project_name
    output_root.mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset loading
    print(f"Loading dataset from {cfg.data_path}")
    dataset = SequentialDataset(
        data_path=cfg.data_path,
        sequence_length=cfg.sequence_length,
        forecast_horizon=cfg.forecast_horizon,
        mode=cfg.mode,
        max_episodes=cfg.max_episodes,
        dense=cfg.dense
    )
    
    for model_cfg in cfg.models:
        print(f"\nEvaluating model: {model_cfg.name}")
        ckpt_path = Path(os.getcwd()) / model_cfg.checkpoint_path
        if not ckpt_path.exists():
            print(f"  [SKIP] Checkpoint not found: {ckpt_path}")
            continue
            
        with open(Path(os.getcwd()) / model_cfg.config_path, "r") as f:
            t_cfg_data = yaml.safe_load(f)
            t_cfg = TrainingConfig.model_validate(t_cfg_data)
        
        # Load lightning module based on config type
        if t_cfg.model.type == "conv_lstm":
            model = ConvLSTMLightningModule.load_from_checkpoint(
                ckpt_path, t_cfg=t_cfg, H=dataset.H, W=dataset.W, x_size=dataset.x_size, y_size=dataset.y_size
            )
        else:
            model = FNOLightningModule.load_from_checkpoint(
                ckpt_path, t_cfg=t_cfg, H=dataset.H, W=dataset.W, x_size=dataset.x_size, y_size=dataset.y_size
            )
            
        model.to(device)
        model.eval()
        
        model_out_dir = output_root / model_cfg.name
        model_out_dir.mkdir(exist_ok=True)
        
        h_ctx = t_cfg.model.h_ctx
        max_horizon = cfg.max_horizon_eval
        
        # Generate predictions per episode
        for ep_idx in tqdm(range(len(dataset)), desc=f"Rollouts for {model_cfg.name}"):
            # Obtener el episodio completo directamente
            episode_data = dataset.smoke_data[ep_idx] # (T, H, W)
            frames = torch.from_numpy(episode_data).unsqueeze(0).to(device) # (1, T, H, W)
            T = frames.shape[1]
            
            time_steps = list(range(h_ctx - 1, T - max_horizon))
            if not time_steps:
                continue
                
            means = []
            stds = []
            batch_size = getattr(cfg, "batch_size", 16)
            
            # Predict in batches
            with torch.no_grad():
                for i in range(0, len(time_steps), batch_size):
                    batch_t_idx = time_steps[i : i + batch_size]
                    
                    batch_ctx = []
                    seed_t_starts = []
                    for t in batch_t_idx:
                        batch_ctx.append(frames[0, t - h_ctx + 1 : t + 1])
                        seed_t_starts.append(t - h_ctx + 1)
                        
                    ctx_w = torch.stack(batch_ctx) # (B, h_ctx, H, W)
                    seed_t_tensor = torch.tensor(seed_t_starts, dtype=torch.int32, device=device)
                    
                    # Autoregressive rollout!
                    preds = model.model.autoregressive_forecast(
                        ctx_w, seed_t_start=seed_t_tensor, horizon=max_horizon, mode="mean"
                    )
                    
                    B_curr = ctx_w.shape[0]
                    batch_means = np.zeros((B_curr, max_horizon, dataset.H, dataset.W), dtype=np.float32)
                    batch_stds = np.zeros((B_curr, max_horizon, dataset.H, dataset.W), dtype=np.float32)
                    
                    for h_idx in range(max_horizon):
                        if isinstance(preds, list):
                            m = preds[h_idx]["mean"].detach().cpu().numpy()
                            if "std" in preds[h_idx]:
                                s = preds[h_idx]["std"].detach().cpu().numpy()
                            elif "sigma_0" in preds[h_idx]:
                                s = preds[h_idx]["sigma_0"].detach().cpu().numpy()
                            else:
                                s = np.zeros_like(m)
                                
                            if m.ndim == 4 and m.shape[-1] == 1:
                                m = m[..., 0]
                                s = s[..., 0]
                        else:
                            m = preds[:, h_idx].detach().cpu().numpy()
                            s = np.zeros_like(m)
                        
                        batch_means[:, h_idx, :, :] = m
                        batch_stds[:, h_idx, :, :] = s
                        
                    for b in range(B_curr):
                        means.append(batch_means[b])
                        stds.append(batch_stds[b])
            
            if len(time_steps) == 0:
                continue
                
            np.savez_compressed(
                model_out_dir / f"ep_{ep_idx:04d}.npz",
                gt_full=frames[0].cpu().numpy(),
                time_steps=np.array(time_steps),
                mean=np.array(means),     # (N_times, H_max, H, W)
                std=np.array(stds),       # (N_times, H_max, H, W)
                sample=np.expand_dims(np.array(means), axis=2) # Dummy sample dim for script compatibility: (N_times, H_max, 1, H, W)
            )

if __name__ == "__main__":
    generate_rollouts()
