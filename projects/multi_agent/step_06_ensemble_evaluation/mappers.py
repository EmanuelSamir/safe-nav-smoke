import torch
import numpy as np
from abc import ABC, abstractmethod

class BaseMapper(ABC):
    def __init__(self, h_ctx: int, H_grid: int, W_grid: int, half_width: float, num_agents: int, device: str, resolution: float = 0.2, ensemble_size: int = 1, noise_std: float = 0.05):
        self.h_ctx = h_ctx
        self.H = H_grid
        self.W = W_grid
        self.half_width = half_width
        self.num_agents = num_agents
        self.device = device
        self.resolution = resolution
        self.noise_std = noise_std
        self.ensemble_size = ensemble_size
        
        self.contexts = torch.zeros(self.ensemble_size, self.h_ctx, self.H, self.W, device=self.device)

    def _get_fov_mask(self, obs):
        """Extracts all agent FOV readings and maps them to grid indices."""
        all_pos = []
        all_den = []
        for i in range(self.num_agents):
            agent_key = f"agent_{i}"
            if agent_key not in obs:
                continue
            pos = obs[agent_key]["smoke_density_location"]
            den = obs[agent_key]["smoke_density"]
            if hasattr(pos, "cpu"): pos = pos.cpu().numpy()
            if hasattr(den, "cpu"): den = den.cpu().numpy()
            all_pos.append(pos)
            all_den.append(den)
            
        if not all_pos:
            in_fov_grid = np.zeros((self.H, self.W), dtype=bool)
            val_grid = np.zeros((self.H, self.W), dtype=np.float32)
            in_fov_torch = torch.tensor(in_fov_grid, device=self.device, dtype=torch.bool)
            return in_fov_torch, in_fov_grid, torch.tensor(val_grid, dtype=torch.float32, device=self.device)
            
        all_pos = np.concatenate(all_pos, axis=0) # (N, 2)
        all_den = np.concatenate(all_den, axis=0) # (N, 1)
        
        # Map physical coordinates to grid indices
        x_idx = np.clip(np.floor(all_pos[:, 0] / self.resolution).astype(int), 0, self.W - 1)
        y_idx = np.clip(np.floor(all_pos[:, 1] / self.resolution).astype(int), 0, self.H - 1)
        
        # Create a boolean mask and a value grid
        in_fov_grid = np.zeros((self.H, self.W), dtype=bool)
        val_grid = np.zeros((self.H, self.W), dtype=np.float32)
        
        # Due to overlapping FOVs, we just assign the values (could average, but assignment is fine for dense overlap)
        in_fov_grid[y_idx, x_idx] = True
        val_grid[y_idx, x_idx] = all_den.squeeze(-1)
        
        in_fov_torch = torch.tensor(in_fov_grid, device=self.device, dtype=torch.bool)
        return in_fov_torch, in_fov_grid, torch.tensor(val_grid, dtype=torch.float32, device=self.device)

    @abstractmethod
    def update(self, obs, predicted_next_frame=None):
        pass

    def get_contexts(self):
        return self.contexts

    def get_epistemic_map(self):
        return None


class InstantaneousMapper(BaseMapper):
    def update(self, obs, predicted_next_frame=None):
        in_fov_torch, _, val_grid = self._get_fov_mask(obs)
        
        current_map = torch.zeros((self.H, self.W), device=self.device)
        current_map[in_fov_torch] = val_grid[in_fov_torch]
        
        for h in range(self.h_ctx):
            self.contexts[:, h] = current_map


class CollageMapper(BaseMapper):
    def update(self, obs, predicted_next_frame=None):
        in_fov_torch, _, val_grid = self._get_fov_mask(obs)
        
        if predicted_next_frame is not None:
            if isinstance(predicted_next_frame, np.ndarray):
                predicted_next_frame = torch.tensor(predicted_next_frame, device=self.device, dtype=torch.float32)
            if predicted_next_frame.dim() == 2:
                predicted_next_frame = predicted_next_frame.unsqueeze(0)
            self.contexts = torch.cat([self.contexts[:, 1:], predicted_next_frame.unsqueeze(1)], dim=1)
        else:
            self.contexts = torch.roll(self.contexts, shifts=-1, dims=1)
            self.contexts[:, -1] = self.contexts[:, -2].clone()
        
        self.contexts[:, -1, in_fov_torch] = val_grid[in_fov_torch]
        self.contexts = torch.clamp(self.contexts, 0.0, 1.0)


class EnsembleMapper(BaseMapper):
    def __init__(self, h_ctx: int, H_grid: int, W_grid: int, half_width: float, num_agents: int, device: str, resolution: float = 0.2, ensemble_size: int = 1, noise_std: float = 0.05):
        super().__init__(h_ctx, H_grid, W_grid, half_width, num_agents, device, resolution, ensemble_size, noise_std)
        
        from src.models.shared.heads import GaussianRandomFieldGenerator
        self.grf = GaussianRandomFieldGenerator()
        
        # Generate GRF for the initial contexts to have high epistemic uncertainty
        B = self.ensemble_size * self.h_ctx
        noise = self.grf(B, self.H, self.W, self.device)
        noise = noise.squeeze(-1).view(self.ensemble_size, self.h_ctx, self.H, self.W)
        
        # Scale to [0, 1] range centered around 0.5
        self.contexts = torch.clamp((noise * self.noise_std) + 0.5, 0.0, 1.0)
        
        # Set the main member (index 0) to have 0.0 initial noise in unseen regions 
        # so it acts as a clean deterministic predictor
        self.contexts[0] = 0.0

    def update(self, obs, predicted_next_frame=None):
        in_fov_torch, _, val_grid = self._get_fov_mask(obs)

        if predicted_next_frame is not None:
            if isinstance(predicted_next_frame, np.ndarray):
                predicted_next_frame = torch.tensor(predicted_next_frame, device=self.device, dtype=torch.float32)
            
            # If a single frame is provided (e.g. mean of main member), expand it to the ensemble
            if predicted_next_frame.dim() == 2:
                predicted_next_frame = predicted_next_frame.unsqueeze(0).expand(self.ensemble_size, -1, -1)
                
            self.contexts = torch.cat([self.contexts[:, 1:], predicted_next_frame.unsqueeze(1)], dim=1)
        else:
            self.contexts = torch.roll(self.contexts, shifts=-1, dims=1)
            self.contexts[:, -1] = self.contexts[:, -2].clone()

        # Update observed regions for all ensemble members
        self.contexts[:, -1, in_fov_torch] = val_grid[in_fov_torch]
        self.contexts = torch.clamp(self.contexts, 0.0, 1.0)


class AgeHeuristicMapper(BaseMapper):
    def __init__(self, h_ctx: int, H_grid: int, W_grid: int, half_width: float, num_agents: int, device: str, resolution: float = 0.2, ensemble_size: int = 1, noise_std: float = 0.05, max_unc: float = 0.5, half_life: float = 14.0):
        super().__init__(h_ctx, H_grid, W_grid, half_width, num_agents, device, resolution, ensemble_size, noise_std)
        self.age_map = torch.ones((H_grid, W_grid), device=device, dtype=torch.float32) * 100.0 # start very old
        self.max_unc = max_unc
        self.k = np.log(2.0) / half_life if half_life > 0 else 0.05

    def update(self, obs, predicted_next_frame=None):
        in_fov_torch, _, val_grid = self._get_fov_mask(obs)

        if predicted_next_frame is not None:
            if isinstance(predicted_next_frame, np.ndarray):
                predicted_next_frame = torch.tensor(predicted_next_frame, device=self.device, dtype=torch.float32)
            if predicted_next_frame.dim() == 2:
                predicted_next_frame = predicted_next_frame.unsqueeze(0).expand(self.ensemble_size, -1, -1)
            self.contexts = torch.cat([self.contexts[:, 1:], predicted_next_frame.unsqueeze(1)], dim=1)
        else:
            self.contexts = torch.roll(self.contexts, shifts=-1, dims=1)
            self.contexts[:, -1] = self.contexts[:, -2].clone()

        self.contexts[:, -1, in_fov_torch] = val_grid[in_fov_torch]
        self.contexts = torch.clamp(self.contexts, 0.0, 1.0)
        
        # Update age map
        self.age_map += 1.0
        self.age_map[in_fov_torch] = 0.0
        
    def get_epistemic_map(self):
        unc = 1.0 - torch.exp(-self.k * self.age_map)
        return unc * self.max_unc


class DiffusionHeuristicMapper(BaseMapper):
    def __init__(self, h_ctx: int, H_grid: int, W_grid: int, half_width: float, num_agents: int, device: str, resolution: float = 0.2, ensemble_size: int = 1, noise_std: float = 0.05, max_unc: float = 0.5, half_life: float = 14.0):
        super().__init__(h_ctx, H_grid, W_grid, half_width, num_agents, device, resolution, ensemble_size, noise_std)
        self.epistemic_map = torch.ones((1, 1, H_grid, W_grid), device=device, dtype=torch.float32) * max_unc
        
        kernel_size = 5
        sigma = 1.0
        x_coord = torch.arange(kernel_size)
        x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        mean = (kernel_size - 1) / 2.
        variance = sigma**2.
        gaussian_kernel = (1. / (2. * np.pi * variance)) * torch.exp(
            -torch.sum((xy_grid - mean)**2., dim=-1) / (2 * variance)
        )
        gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
        self.kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size).to(device)
        self.padding = kernel_size // 2
        self.max_unc = max_unc
        
        # Linear growth: we want to reach max_unc / 2 in half_life steps
        self.growth_rate = (max_unc / 2.0) / half_life if half_life > 0 else 0.05

    def update(self, obs, predicted_next_frame=None):
        in_fov_torch, _, val_grid = self._get_fov_mask(obs)

        if predicted_next_frame is not None:
            if isinstance(predicted_next_frame, np.ndarray):
                predicted_next_frame = torch.tensor(predicted_next_frame, device=self.device, dtype=torch.float32)
            if predicted_next_frame.dim() == 2:
                predicted_next_frame = predicted_next_frame.unsqueeze(0).expand(self.ensemble_size, -1, -1)
            self.contexts = torch.cat([self.contexts[:, 1:], predicted_next_frame.unsqueeze(1)], dim=1)
        else:
            self.contexts = torch.roll(self.contexts, shifts=-1, dims=1)
            self.contexts[:, -1] = self.contexts[:, -2].clone()

        self.contexts[:, -1, in_fov_torch] = val_grid[in_fov_torch]
        self.contexts = torch.clamp(self.contexts, 0.0, 1.0)
        
        import torch.nn.functional as F
        self.epistemic_map += self.growth_rate
        self.epistemic_map = F.conv2d(self.epistemic_map, self.kernel, padding=self.padding)
        self.epistemic_map[0, 0, in_fov_torch] = 0.0
        self.epistemic_map = torch.clamp(self.epistemic_map, 0.0, self.max_unc)
        
    def get_epistemic_map(self):
        return self.epistemic_map.squeeze()

