import logging
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from torch.utils.data import DataLoader

from src.models.shared.datasets import SequentialDataset, dense_sequential_collate_fn
from src.models.shared.schemas import TrainingConfig

log = logging.getLogger(__name__)


def clip_grad_norm_(parameters, max_norm):
    """Custom clip_grad_norm_ that supports complex numbers if they exist."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    max_norm = float(max_norm)
    if len(parameters) == 0:
        return torch.tensor(0.0)
    total_norm = 0.0
    for p in parameters:
        g = p.grad.detach()
        if g.is_complex():
            param_norm = torch.sum(g.real**2 + g.imag**2)
        else:
            param_norm = torch.sum(g**2)
        total_norm += param_norm
    total_norm = total_norm.sqrt()

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in parameters:
            p.grad.detach().mul_(clip_coef)
    return total_norm


def make_times(t_offset: int, h_ctx: int, seq_len: int, device, B: int) -> torch.Tensor:
    """Relative times [t_offset .. t_offset+h_ctx-1] normalised to [0,1]. → (B, h_ctx)"""
    t = torch.arange(t_offset, t_offset + h_ctx, device=device, dtype=torch.float32)
    t = t / max(seq_len - 1, 1)
    return t.unsqueeze(0).expand(B, -1)


def log_vis(
    pl_module: "BasePredictorModule",
    loader: DataLoader,
    writer,
    epoch: int,
):
    pl_module.model.eval()
    ctx_obs, trg_obs, _ = next(iter(loader))
    ctx_obs = ctx_obs.to(pl_module.device)

    T = ctx_obs.xs.shape[1]
    h_ctx = pl_module.t_cfg.model.h_ctx
    seq_len = pl_module.t_cfg.data.sequence_length
    cases = min(2, ctx_obs.xs.shape[0])
    rollout_steps = pl_module.t_cfg.visualizer.rollout_steps
    max_step = max(rollout_steps)

    n_cols = len(rollout_steps) * 3
    fig, axes = plt.subplots(cases, n_cols, figsize=(5 * n_cols, 4 * cases))
    if cases == 1:
        axes = axes[None, :]

    frames_all = ctx_obs.values[:, :, :, 0].view(ctx_obs.xs.shape[0], T, pl_module.H, pl_module.W)

    with torch.no_grad():
        for b_idx in range(cases):
            seed = frames_all[b_idx : b_idx + 1, :h_ctx]  # (1, h_ctx, H, W)
            
            # Predict
            preds = pl_module.model.autoregressive_forecast(
                seed, seed_t_start=0, horizon=max_step, mode="mean"
            )

            for j, step in enumerate(rollout_steps):
                idx = step - 1
                
                # Check if it's probabilistic (list of dicts) or deterministic (tensor)
                if isinstance(preds, list):
                    if idx >= len(preds):
                        break
                    mu_img = preds[idx]["mean"][0].detach().cpu().numpy()
                    if "std" in preds[idx]:
                        std_img = preds[idx]["std"][0].detach().cpu().numpy()
                    elif "sigma_0" in preds[idx] and "V_maps" in preds[idx]:
                        sigma_0 = preds[idx]["sigma_0"][0]
                        V_maps = preds[idx]["V_maps"][0]
                        min_std = getattr(pl_module.t_cfg.model, "min_std", 1e-4)
                        marginal_var = (sigma_0**2) * torch.sum(V_maps**2, dim=-1, keepdim=True) + min_std**2
                        std_img = torch.sqrt(marginal_var).detach().cpu().numpy()
                    elif "sigma_0" in preds[idx]:
                        std_img = preds[idx]["sigma_0"][0].detach().cpu().numpy()
                    else:
                        std_img = np.zeros_like(mu_img)
                    
                    if mu_img.ndim == 3 and mu_img.shape[-1] == 1:
                        mu_img = mu_img[..., 0]
                        std_img = std_img[..., 0]
                    has_std = True
                else:
                    if idx >= preds.shape[1]:
                        break
                    mu_img = preds[0, idx].detach().cpu().numpy()
                    std_img = np.zeros_like(mu_img)
                    has_std = False
                    
                mu_img = mu_img.astype("float32")
                std_img = std_img.astype("float32")

                abs_t = h_ctx + idx
                gt_img = (
                    frames_all[b_idx, abs_t].cpu().numpy()
                    if abs_t < T
                    else np.zeros((pl_module.H, pl_module.W), dtype=np.float32)
                )
                err = np.abs(gt_img - mu_img).mean()
                col = j * 3

                extent = [0, pl_module.x_size, 0, pl_module.y_size]

                ax = axes[b_idx, col]
                sc = ax.imshow(
                    gt_img,
                    vmin=0,
                    vmax=1,
                    cmap="rainbow",
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                )
                ax.set_title(f"GT +{step} b={b_idx}")
                plt.colorbar(sc, ax=ax)

                ax = axes[b_idx, col + 1]
                sc2 = ax.imshow(
                    mu_img,
                    vmin=0,
                    vmax=1,
                    cmap="rainbow",
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                )
                ax.set_title(f"μ +{step}  err={err:.3f}")
                plt.colorbar(sc2, ax=ax)

                ax = axes[b_idx, col + 2]
                if has_std:
                    sc3 = ax.imshow(
                        std_img,
                        vmin=0,
                        vmax=1,
                        cmap="hot",
                        origin="lower",
                        extent=extent,
                        aspect="auto",
                    )
                    ax.set_title(f"σ +{step}  μσ={std_img.mean():.3f}")
                    plt.colorbar(sc3, ax=ax)
                else:
                    ax.axis("off")

    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    img_t = torch.from_numpy(np.array(Image.open(buf))).permute(2, 0, 1)
    writer.add_image("Val/Rollout", img_t, epoch)
    plt.close()


class BaseDataModule(L.LightningDataModule):
    def __init__(self, t_cfg: TrainingConfig, data_path: Path):
        super().__init__()
        self.t_cfg = t_cfg
        self.data_path = data_path
        self.train_ds = None
        self.val_ds = None
        self.H = None
        self.W = None
        self.x_size = None
        self.y_size = None

    def setup(self, stage=None):
        h_pred = self.t_cfg.model.h_pred
        seq_len = self.t_cfg.data.sequence_length
        max_ep = self.t_cfg.data.max_samples

        self.train_ds = SequentialDataset(
            data_path=str(self.data_path),
            sequence_length=seq_len,
            forecast_horizon=h_pred,
            mode="train",
            train_split=self.t_cfg.data.train_split,
            max_episodes=max_ep,
            dense=True,
            downsample_factor=self.t_cfg.data.downsample_factor,
        )
        self.val_ds = SequentialDataset(
            data_path=str(self.data_path),
            sequence_length=seq_len,
            forecast_horizon=h_pred,
            mode="val",
            train_split=self.t_cfg.data.train_split,
            max_episodes=max_ep,
            dense=True,
            downsample_factor=self.t_cfg.data.downsample_factor,
        )
        self.H = self.train_ds.H
        self.W = self.train_ds.W
        self.x_size = self.train_ds.x_size
        self.y_size = self.train_ds.y_size

    def train_dataloader(self):
        workers = self.t_cfg.data.num_workers
        if workers == 0 and "SLURM_CPUS_PER_TASK" in os.environ:
            workers = max(1, int(os.environ["SLURM_CPUS_PER_TASK"]) - 1)

        return DataLoader(
            self.train_ds,
            batch_size=self.t_cfg.data.batch_size,
            shuffle=True,
            collate_fn=dense_sequential_collate_fn,
            num_workers=workers,
        )

    def val_dataloader(self):
        workers = self.t_cfg.data.num_workers
        if workers == 0 and "SLURM_CPUS_PER_TASK" in os.environ:
            workers = max(1, int(os.environ["SLURM_CPUS_PER_TASK"]) - 1)

        return DataLoader(
            self.val_ds,
            batch_size=self.t_cfg.data.batch_size,
            shuffle=False,
            collate_fn=dense_sequential_collate_fn,
            num_workers=workers,
        )


class BasePredictorModule(L.LightningModule):
    """
    Base LightningModule that handles all common spatial-temporal predictions:
    - Shared training_step, validation_step
    - Shared loss computations (Energy Score, NLL)
    - Shared Optimizer configuration
    
    Subclasses only need to initialize `self.model` in __init__ and define `forward`.
    """
    
    def __init__(self, t_cfg: TrainingConfig, H: int, W: int, x_size: float, y_size: float):
        super().__init__()
        self.save_hyperparameters(ignore=["H", "W", "x_size", "y_size"])
        self.t_cfg = t_cfg
        self.H = H
        self.W = W
        self.x_size = x_size
        self.y_size = y_size
        self.loss_cfg = t_cfg.loss
        self.opt_cfg = t_cfg.optimizer
        
        # Disable automatic optimization to support custom clipping and gradients
        self.automatic_optimization = False
        
        # Subclasses MUST initialize self.model
        self.model = None

    def on_load_checkpoint(self, checkpoint):
        """Handle backward compatibility for checkpoints saved before the modular heads refactor."""
        state_dict = checkpoint.get("state_dict", {})
        
        # Check if this checkpoint uses the old architecture (direct fc1/fc2 instead of head.fc1/head.fc2)
        has_old_fc1 = any(k.startswith("model.fc1.") for k in state_dict.keys())
        
        if has_old_fc1:
            # Force disable residual and GRF since old weights were trained without them
            if hasattr(self.model, "head"):
                if hasattr(self.model.head, "use_residual"):
                    self.model.head.use_residual = False
            
            # Map old keys to the new modular head structure
            for k in list(state_dict.keys()):
                if k.startswith("model.fc1."):
                    new_k = k.replace("model.fc1.", "model.head.fc1.")
                    state_dict[new_k] = state_dict.pop(k)
                elif k.startswith("model.fc2."):
                    new_k = k.replace("model.fc2.", "model.head.fc2.")
                    state_dict[new_k] = state_dict.pop(k)


    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        opt.zero_grad()

        ctx_obs, trg_obs, _ = batch
        T = ctx_obs.xs.shape[1]
        B_size = ctx_obs.xs.shape[0]
        h_ctx = self.t_cfg.model.h_ctx
        h_pred = self.t_cfg.model.h_pred
        seq_len = self.t_cfg.data.sequence_length

        frames = ctx_obs.values[:, :, :, 0].view(B_size, T, self.H, self.W)
        targets = trg_obs.values.view(B_size, T, self.H, self.W, h_pred)

        rollout = getattr(self.t_cfg.model, "train_rollout_steps", 1)
        valid_starts = list(range(h_ctx - 1, T - h_pred * rollout + 1, h_pred))
        n_win = len(valid_starts) * rollout
        
        if n_win <= 0:
            return

        batch_loss = 0.0
        for t_start in valid_starts:
            ctx_w = frames[:, t_start - h_ctx + 1 : t_start + 1]  # (B, h_ctx, H, W)
            noise_cache = {} if self.t_cfg.model.head.is_probabilistic else None
            rollout_loss = 0.0
            
            for step in range(rollout):
                t = t_start + step * h_pred
                times = make_times(t - h_ctx + 1, h_ctx, seq_len, self.device, B_size)

                if self.t_cfg.model.head.is_probabilistic:
                    dists = self(ctx_w, times)  # List[Normal] of h_pred, (B,H,W,1)
                    step_loss = self.model.head.compute_loss(dists, targets[:, t], self.loss_cfg) / n_win
                    
                    if step < rollout - 1:
                        # Avanzar contexto autoregresivamente
                        _, new_frames = self.model.head.sample(dists, mode="sample", temperature=1.0, noise_cache=noise_cache)
                        new_stack = torch.cat([f.permute(0, 3, 1, 2) for f in new_frames], dim=1) # (B, h_pred, H, W)
                        ctx_w = torch.cat([ctx_w, new_stack], dim=1)[:, -h_ctx:]
                else:
                    preds = self(ctx_w, times)  # Tensor (B, H, W, h_pred)
                    step_loss = self.model.head.compute_loss(preds, targets[:, t], self.loss_cfg) / n_win
                    
                    if step < rollout - 1:
                        new_stack = preds.permute(0, 3, 1, 2)
                        ctx_w = torch.cat([ctx_w, new_stack], dim=1)[:, -h_ctx:]

                rollout_loss = rollout_loss + step_loss
            
            self.manual_backward(rollout_loss)
            batch_loss += rollout_loss.item()

        # Compute and log gradient norm before clipping
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        self.log("Train/GradNorm", total_norm, on_step=True, on_epoch=False, prog_bar=False)

        clip_grad_norm_(self.parameters(), self.opt_cfg.grad_clip)
        opt.step()

        self.log("Train/Loss", batch_loss, on_step=True, on_epoch=True, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        ctx_obs, trg_obs, _ = batch
        T = ctx_obs.xs.shape[1]
        B_size = ctx_obs.xs.shape[0]
        h_ctx = self.t_cfg.model.h_ctx
        h_pred = self.t_cfg.model.h_pred
        seq_len = self.t_cfg.data.sequence_length

        frames = ctx_obs.values[:, :, :, 0].view(B_size, T, self.H, self.W)
        targets = trg_obs.values.view(B_size, T, self.H, self.W, h_pred)

        n_win = T - h_ctx - h_pred + 1
        if n_win <= 0:
            return

        batch_loss = 0.0
        batch_nll = 0.0
        batch_es = 0.0
        for t in range(h_ctx - 1, T - h_pred):
            ctx_w = frames[:, t - h_ctx + 1 : t + 1]
            times = make_times(t - h_ctx + 1, h_ctx, seq_len, self.device, B_size)
            
            if self.t_cfg.model.head.is_probabilistic:
                dists = self(ctx_w, times)
                step_loss = self.model.head.compute_loss(dists, targets[:, t], self.loss_cfg).item()
                batch_loss += step_loss * h_pred  # because compute_loss averages over h_pred
                
                # Compute standardized metrics
                metrics = self.model.head.compute_metrics(dists, targets[:, t])
                if metrics:
                    batch_nll += metrics.get("nll", 0.0) * h_pred
                    batch_es += metrics.get("energy_score", 0.0) * h_pred
            else:
                preds = self(ctx_w, times)
                step_loss = self.model.head.compute_loss(preds, targets[:, t], self.loss_cfg).item()
                batch_loss += step_loss * h_pred

        avg_loss = batch_loss / (h_pred * n_win)
        avg_nll = batch_nll / (h_pred * n_win)
        avg_es = batch_es / (h_pred * n_win)

        self.log("Val/Loss", avg_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("Val/NLL", avg_nll, on_step=False, on_epoch=True)
        self.log("Val/EnergyScore", avg_es, on_step=False, on_epoch=True)

        return avg_loss

    def on_train_epoch_end(self):
        sch = self.lr_schedulers()
        if sch is not None:
            sch.step()
        opt = self.optimizers()
        self.log("Train/LR", opt.param_groups[0]["lr"], on_epoch=True)

    def on_validation_epoch_end(self):
        metrics = self.trainer.callback_metrics
        val_loss = metrics.get("Val/Loss")
        val_nll = metrics.get("Val/NLL")
        val_es = metrics.get("Val/EnergyScore")
        train_loss = metrics.get("Train/Loss")

        if val_loss is not None:
            epoch = self.trainer.current_epoch
            train_str = f"{train_loss:.4f}" if train_loss is not None else "N/A"
            log.info(
                f"Epoch {epoch}: Train={train_str}  Val={val_loss:.4f}  Val_NLL={val_nll:.4f}  Val_ES={val_es:.4f}"
            )

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.opt_cfg.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.opt_cfg.max_epochs, eta_min=self.opt_cfg.min_lr
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }


class BaseVisualizerCallback(L.Callback):
    def __init__(self, visualize_every: int):
        super().__init__()
        self.visualize_every = visualize_every

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if epoch % self.visualize_every != 0:
            return

        val_loader = trainer.val_dataloaders
        if not val_loader:
            return
        if isinstance(val_loader, list):
            val_loader = val_loader[0]

        logger = trainer.logger
        if logger is not None:
            writer = logger.experiment
            log_vis(
                pl_module=pl_module,
                loader=val_loader,
                writer=writer,
                epoch=epoch,
            )
