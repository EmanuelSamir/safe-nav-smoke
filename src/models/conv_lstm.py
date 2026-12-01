"""conv_lstm.py — ConvLSTM Baseline Model.

Applies a generic multi-layer Convolutional LSTM to the input sequences.

Usage:
    model = ConvLSTMModel(ConvLSTMConfig(h_ctx=10, h_pred=5))
    dists = model(frames, times)
    preds = model.autoregressive_forecast(seed, horizon=15)
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import model_validator
from torch.distributions import Normal

from src.utils.config_utils import StrictBaseModel
from src.models.shared.schemas import ConvLSTMConfig
from src.models.shared.heads import build_head




class ConvLSTMCell(nn.Module):
    """Basic ConvLSTM cell processing 2D spatial feature maps over time."""

    def __init__(self, in_ch: int, hidden_ch: int, kernel_size: int):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        # Combined convolution for all 4 gates: Input, Forget, Cell, Output
        self.conv = nn.Conv2d(
            in_channels=in_ch + hidden_ch,
            out_channels=4 * hidden_ch,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=True,
        )

    def forward(
        self, x: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:

        B, C, H, W = x.shape

        if state is None:
            h_cur = torch.zeros(B, self.hidden_ch, H, W, device=x.device, dtype=x.dtype)
            c_cur = torch.zeros(B, self.hidden_ch, H, W, device=x.device, dtype=x.dtype)
        else:
            h_cur, c_cur = state

        # Concatenate x and current hidden state
        combined = torch.cat([x, h_cur], dim=1)  # (B, in_ch + hidden_ch, H, W)

        gates = self.conv(combined)  # (B, 4 * hidden_ch, H, W)

        # Split into gates
        i_gate, f_gate, c_gate, o_gate = torch.split(gates, self.hidden_ch, dim=1)

        # Apply activations
        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        o = torch.sigmoid(o_gate)
        c_tilde = torch.tanh(c_gate)

        # Update cell state and hidden state
        c_next = f * c_cur + i * c_tilde
        h_next = o * torch.tanh(c_next)

        return h_next, (h_next, c_next)


class ConvLSTMModel(nn.Module):
    def __init__(self, cfg: ConvLSTMConfig):
        super().__init__()
        self.cfg = cfg

        # Input channels setup
        self.c_in = 1 + (1 if cfg.use_time else 0)
        self.grid_ch = 2 if cfg.use_grid else 0
        self.c_post = cfg.hidden_dim + self.grid_ch

        # ConvLSTM Layers
        cells = []
        for i in range(cfg.n_layers):
            cur_in = self.c_in if i == 0 else cfg.hidden_dim
            cells.append(ConvLSTMCell(cur_in, cfg.hidden_dim, cfg.kernel_size))
        self.cells = nn.ModuleList(cells)

        # Decoder
        self.head = build_head(cfg.head, self.c_post)

    def _build_feat_volume(
        self, frames: torch.Tensor, times: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Build the feature seq fed to ConvLSTM.

        frames : (B, h_ctx, H, W)
        times  : (B, h_ctx) normalised to [0, 1], or None
        returns: (B, h_ctx, C_in, H, W)
        """
        # (B, h_ctx, 1, H, W)
        feat = frames.unsqueeze(2)

        if self.cfg.use_time:
            if times is None:
                B, T = frames.shape[:2]
                times = torch.linspace(0, 1, T, device=frames.device).unsqueeze(0).expand(B, -1)

            B, T, H, W = frames.shape
            # t: (B, h_ctx, 1, 1, 1) → expand to (B, h_ctx, 1, H, W)
            t_feat = times.view(B, T, 1, 1, 1).expand(-1, -1, -1, H, W)
            feat = torch.cat([feat, t_feat.float()], dim=2)  # (B, h_ctx, 2, H, W)

        return feat

    def _build_grid(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """(x, y) normalised grid: (1, 2, H, W)"""
        x = torch.linspace(-1, 1, W, device=device)
        y = torch.linspace(-1, 1, H, device=device)
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack([gx, gy], dim=0).unsqueeze(0)

    def forward(self, frames: torch.Tensor, times: Optional[torch.Tensor] = None) -> list:
        """Frames : (B, h_ctx, H, W) context.

        times  : (B, h_ctx) relative times
        returns: List[Normal] or List[torch.Tensor] len h_pred.
        """
        B, T_c, H, W = frames.shape

        # (B, T_c, C_in, H, W)
        seq = self._build_feat_volume(frames, times)

        # Ensure B == batch_size because states are kept across time steps
        layer_states = [None] * self.cfg.n_layers

        # Temporal Recurrence
        for t in range(T_c):
            # Input for this step (B, C_in, H, W)
            x_t = seq[:, t, :, :, :]

            for layer_idx, cell in enumerate(self.cells):
                h_next, state_next = cell(x_t, layer_states[layer_idx])
                layer_states[layer_idx] = state_next
                x_t = h_next
        x = x_t  # (B, width, H, W)

        if self.cfg.use_grid:
            grid = self._build_grid(H, W, frames.device).expand(B, -1, -1, -1)
            x = torch.cat([x, grid], dim=1)  # (B, width+2, H, W)

        # MLP decoder
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C_post)
        
        last_frame = frames[:, -1]
        return self.head(x, last_frame)

    def autoregressive_forecast(
        self,
        seed_frames: torch.Tensor,  # (B, h_ctx, H, W) or (1, h_ctx, H, W)
        seed_t_start: int | torch.Tensor = 0,  # absolute time index of seed_frames[0]
        horizon: int = 15,
        mode: str = "mean",  # 'mean', 'sample'
        temperature: float = 1.0,
    ) -> List[dict]:
        if seed_frames.dim() == 3:
            seed_frames = seed_frames.unsqueeze(0)

        h_ctx = self.cfg.h_ctx
        h_pred = self.cfg.h_pred
        ref = max(self.cfg.sequence_length - 1, 1)
        device = seed_frames.device
        
        B = seed_frames.shape[0]

        if isinstance(seed_t_start, int):
            t_offset = torch.full((B,), seed_t_start, device=device, dtype=torch.float32)
        else:
            t_offset = seed_t_start.clone().detach().to(device=device, dtype=torch.float32)
            
        preds = []
        noise_cache = {}
        ctx = seed_frames.clone()

        while len(preds) < horizon:
            t_abs = t_offset.unsqueeze(1) + torch.arange(h_ctx, device=device, dtype=torch.float32)
            times = t_abs / ref

            with torch.no_grad():
                out_forward = self.forward(ctx, times)

            step_preds, new_frames_for_ctx = self.head.sample(out_forward, mode=mode, temperature=temperature, noise_cache=noise_cache)
            
            # append only the needed amount
            needed = horizon - len(preds)
            preds.extend(step_preds[:needed])
            new_frames_for_ctx = new_frames_for_ctx[:needed]

            n_slide = len(new_frames_for_ctx)
            new_stack = torch.cat([f.permute(0, 3, 1, 2) for f in new_frames_for_ctx], dim=1)

            ctx = torch.cat([ctx[:, n_slide:], new_stack], dim=1)
            t_offset += n_slide

        return preds


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------


def main():
    print("Starting ConvLSTM sanity check...")
    from src.models.shared.schemas import DiagonalHeadConfig, LowRankHeadConfig
    
    configs_to_test = [
        ("Probabilistic + Residual + GRF", DiagonalHeadConfig(
            type="diagonal", is_probabilistic=True, use_residual=True, use_grf_sampling=True
        )),
        ("Deterministic (No Residual)", DiagonalHeadConfig(
            type="diagonal", is_probabilistic=False, use_residual=False, use_grf_sampling=False
        )),
        ("Low Rank (Energy Score)", LowRankHeadConfig(
            type="low_rank", is_probabilistic=True, use_residual=True, rank_k=4
        ))
    ]

    for desc, head_cfg in configs_to_test:
        print(f"\n--- Testing Configuration: {desc} ---")
        conv_cfg = ConvLSTMConfig(
            h_ctx=5,
            h_pred=5,
            hidden_dim=32,
            n_layers=3,
            kernel_size=3,
            use_grid=True,
            use_time=True,
            min_std=1e-4,
            sequence_length=25,
            is_probabilistic=head_cfg.is_probabilistic,
            head=head_cfg
        )

        model = ConvLSTMModel(conv_cfg)
        n = sum(p.numel() for p in model.parameters())
        print(f"ConvLSTM params: {n:,}  (h_ctx={conv_cfg.h_ctx}, h_pred={conv_cfg.h_pred})")

        B, H, W = 2, 20, 30
        frames = torch.randn(B, conv_cfg.h_ctx, H, W)
        times = torch.linspace(0, 0.4, conv_cfg.h_ctx).unsqueeze(0).expand(B, -1)

        out = model(frames, times)
        if conv_cfg.is_probabilistic:
            assert len(out) == conv_cfg.h_pred
            if isinstance(out[0], dict):
                assert out[0]["mean"].shape == (B, H, W, 1)
                print(f"Forward OK (Probabilistic Low Rank) mu shape={out[0]['mean'].shape}")
            else:
                assert out[0].mean.shape == (B, H, W, 1)
                print(f"Forward OK (Probabilistic Diagonal) mu shape={out[0].mean.shape}")
        else:
            assert out.shape == (B, H, W, conv_cfg.h_pred)
            print(f"Forward OK (Deterministic) out shape={out.shape}")

        seed = torch.randn(3, conv_cfg.h_ctx, H, W)
        preds = model.autoregressive_forecast(seed, horizon=15, mode="sample" if conv_cfg.is_probabilistic else "mean")
        assert len(preds) == 15
        assert preds[0]["sample"].shape == (3, H, W)
        print(f"Rollout OK  horizon=15  sample={preds[0]['sample'].shape}")

    print("\nALL OK")


if __name__ == "__main__":
    main()
