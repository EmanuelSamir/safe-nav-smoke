import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

def save_diagnostic_snapshot(t, seed_frames, preds, extent, output_dir):
    """
    Saves a diagnostic plot showing the context frames, future predictions,
    and the difference between two ensemble members if available.
    
    seed_frames: (B, h_ctx, H, W) tensor
    preds: List of prediction dicts. Each dict has 'sample' tensor of shape (B, H, W)
    extent: [0, x_size, 0, y_size]
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # We want 3 rows: Context, Predictions, Ensemble Difference
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f"FNO Diagnostic Snapshot (Step {t})", fontsize=16, fontweight="bold")
    
    # Helper to plot on axis
    def plot_map(ax, data, title, cmap="viridis", vmin=0.0, vmax=1.0):
        if torch.is_tensor(data):
            data = data.detach().cpu().numpy()
        im = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        return im

    # --- ROW 1: Context ---
    B, h_ctx, H, W = seed_frames.shape
    # Plot t-4, t-3, t-2, t (or just a selection if h_ctx is different)
    ctx_indices = [-5, -4, -2, -1]
    for i, idx in enumerate(ctx_indices):
        if abs(idx) <= h_ctx:
            data = seed_frames[0, idx]
            title_str = f"Context t{idx+1}" if idx != -1 else "Context t (Current)"
            plot_map(axes[0, i], data, title_str, cmap="Greys")
        else:
            axes[0, i].axis('off')

    # --- ROW 2: Predictions ---
    pred_indices = [0, 4, 5, 9] # +1, +5, +10, +15
    pred_titles = ["Pred t+1", "Pred t+5", "Pred t+10", "Pred t+15"]
    
    for i, idx in enumerate(pred_indices):
        if idx < len(preds):
            data = preds[idx]['mean'][0] # Mean prediction of ensemble 0
            plot_map(axes[1, i], data, pred_titles[i], cmap="rainbow")
        else:
            axes[1, i].axis('off')

    # We plot the difference between member 0 and member 1 at the same future steps (epistemic divergence)
    if B > 1:
        for i, idx in enumerate(pred_indices):
            if idx < len(preds):
                # Usar 'mean' en lugar de 'sample' para ver la divergencia epistémica pura sin ruido aleatorio
                member_0 = preds[idx]['mean'][0]
                member_1 = preds[idx]['mean'][1]
                diff = torch.abs(member_0 - member_1)
                plot_map(axes[2, i], diff, f"Abs Diff (M0 vs M1) {pred_titles[i]}", cmap="viridis", vmin=0.0, vmax=1.0)
            else:
                axes[2, i].axis('off')
    else:
        for i in range(4):
            axes[2, i].axis('off')
            axes[2, i].set_title("No Ensemble (B=1)")

    plt.tight_layout()
    filepath = os.path.join(output_dir, f"diagnostic_step_{t:04d}.png")
    plt.savefig(filepath, dpi=100, bbox_inches="tight")
    plt.close(fig)
