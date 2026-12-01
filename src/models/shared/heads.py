import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import List, Optional, Union, Dict, Tuple


class GaussianRandomFieldGenerator(nn.Module):
    """Universal Gaussian Random Field (GRF) generator for spatial operators.
    Introduces smooth spatial correlation.
    """
    def __init__(self, alpha: float = 2.5, tau: float = 5.0):
        super().__init__()
        self.alpha = alpha
        self.tau = tau

    def forward(self, B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        # Create generic frequency meshgrid
        k_y = torch.fft.fftfreq(H, device=device).view(H, 1).expand(H, W // 2 + 1)
        k_x = torch.fft.rfftfreq(W, device=device).view(1, W // 2 + 1).expand(H, W // 2 + 1)
        
        # Magnitude
        k_sq = (k_x * W) ** 2 + (k_y * H) ** 2
        
        # Filter
        inv_spectrum = (k_sq + self.tau**2) ** (-self.alpha / 2.0)
        inv_spectrum[0, 0] = 0.0  # zero mean
        inv_spectrum = inv_spectrum.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W//2+1)
        
        # White noise in complex domain
        noise_ft = torch.randn(B, 1, H, W // 2 + 1, dtype=torch.cfloat, device=device)
        
        # Modulate
        smoothed_ft = noise_ft * inv_spectrum
        
        # Inverse real FFT
        noise_space = torch.fft.irfft2(smoothed_ft, s=(H, W), dim=(-2, -1), norm="ortho")
        
        # Scale to have roughly unit variance
        std = torch.std(noise_space, dim=(-2, -1), keepdim=True) + 1e-8
        noise_space = noise_space / std
        
        return noise_space.permute(0, 2, 3, 1)  # (B, H, W, 1)


class BaseHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, x: torch.Tensor, last_frame: torch.Tensor):
        raise NotImplementedError

    def compute_loss(self, outputs, targets, loss_cfg) -> torch.Tensor:
        raise NotImplementedError
        
    def compute_metrics(self, outputs, targets) -> dict:
        raise NotImplementedError
        
    def sample(self, outputs, mode: str, temperature: float = 1.0, noise_cache: Optional[dict] = None) -> Tuple[List[dict], List[torch.Tensor]]:
        raise NotImplementedError


class DiagonalGaussianHead(BaseHead):
    def __init__(self, cfg, in_channels: int):
        super().__init__(cfg)
        self.h_pred = cfg.h_pred
        self.is_probabilistic = cfg.is_probabilistic
        self.use_residual = getattr(cfg, "use_residual", True)
        self.min_std = cfg.min_std
        self.use_grf = getattr(cfg, "use_grf_sampling", True)
        
        out_features = 2 * self.h_pred if self.is_probabilistic else self.h_pred
        
        self.fc1 = nn.Linear(in_channels, 128)
        self.fc2 = nn.Linear(128, out_features)
        
        if self.use_grf:
            self.grf = GaussianRandomFieldGenerator()
        else:
            self.grf = None

    def forward(self, x: torch.Tensor, last_frame: torch.Tensor) -> Union[List[Normal], torch.Tensor]:
        """
        x: (B, H, W, in_channels)
        last_frame: (B, 1, H, W) or (B, H, W) -> will be reshaped
        """
        x = F.gelu(self.fc1(x))
        out = self.fc2(x) # (B, H, W, out_features)

        if not self.is_probabilistic:
            if self.use_residual:
                # out is (B, H, W, h_pred)
                B, H, W, _ = out.shape
                lf = last_frame.view(B, H, W, 1) if last_frame.dim() == 3 else last_frame.permute(0, 2, 3, 1)
                
                res_list = []
                cur = lf
                for h in range(self.h_pred):
                    delta = out[..., h:h+1]
                    cur = cur + delta
                    res_list.append(cur)
                return torch.cat(res_list, dim=-1) # (B, H, W, h_pred)
            return out

        dists = []
        B, H, W, _ = out.shape
        lf = last_frame.view(B, H, W, 1) if last_frame.dim() == 3 else last_frame.permute(0, 2, 3, 1)
        
        cur = lf
        for h in range(self.h_pred):
            if self.use_residual:
                delta_mu = out[..., 2 * h : 2 * h + 1]
                cur = cur + delta_mu
                mu = cur
            else:
                mu = out[..., 2 * h : 2 * h + 1]
                
            sigma = F.softplus(out[..., 2 * h + 1 : 2 * h + 2]) + self.min_std
            dists.append(Normal(mu, sigma))

        return dists

    def compute_loss(self, outputs, targets, loss_cfg) -> torch.Tensor:
        """
        outputs: List[Normal] of length h_pred OR Tensor (B, H, W, h_pred)
        targets: (B, H, W, h_pred)
        """
        loss = 0.0
        if not self.is_probabilistic:
            if loss_cfg.name == "mse":
                loss = F.mse_loss(outputs, targets)
            elif loss_cfg.name == "mae":
                loss = F.l1_loss(outputs, targets)
            else:
                loss = F.mse_loss(outputs, targets) # fallback
            return loss

        # outputs is List[Normal]
        for h in range(self.h_pred):
            dist = outputs[h]
            gt = targets[..., h:h+1]
            
            if loss_cfg.name == "nll" or loss_cfg.name is None:
                if loss_cfg.beta is not None:
                    var = dist.variance
                    nll = 0.5 * (((dist.mean - gt) ** 2) / var + torch.log(var))
                    weight = var.detach() ** loss_cfg.beta
                    step_loss = (nll * weight).mean()
                else:
                    step_loss = -dist.log_prob(gt).mean()
            elif loss_cfg.name == "energy_score":
                m_samples = loss_cfg.m_samples
                samples = dist.rsample(torch.Size([m_samples])) # (M, B, H, W, 1)
                diff_gt = samples - gt.unsqueeze(0)
                norm_gt = torch.sqrt(torch.mean(diff_gt**2, dim=(-3, -2, -1)) + 1e-8) if loss_cfg.normalize_l2 else torch.sqrt(torch.sum(diff_gt**2, dim=(-3, -2, -1)) + 1e-8)
                term1 = norm_gt.mean(dim=0)
                
                s1 = samples.unsqueeze(1)
                s2 = samples.unsqueeze(0)
                diff_pw = s1 - s2
                norm_pw = torch.sqrt(torch.mean(diff_pw**2, dim=(-3, -2, -1)) + 1e-8) if loss_cfg.normalize_l2 else torch.sqrt(torch.sum(diff_pw**2, dim=(-3, -2, -1)) + 1e-8)
                term2 = norm_pw.sum(dim=(0, 1)) / (2.0 * m_samples * (m_samples - 1))
                
                step_loss = (term1 - term2).mean()
            else:
                step_loss = -dist.log_prob(gt).mean()
                
            loss += step_loss
            
        return loss / self.h_pred

    def compute_metrics(self, outputs, targets) -> dict:
        if not self.is_probabilistic:
            return {}
            
        nll = 0.0
        es = 0.0
        m_samples = 4
        
        for h in range(self.h_pred):
            dist = outputs[h]
            gt = targets[..., h:h+1]
            
            # NLL
            nll += -dist.log_prob(gt).mean().item()
            
            # Energy Score
            samples = dist.rsample(torch.Size([m_samples]))
            diff_gt = samples - gt.unsqueeze(0)
            norm_gt = torch.sqrt(torch.mean(diff_gt**2, dim=(-3, -2, -1)) + 1e-8)
            term1 = norm_gt.mean(dim=0)
            
            diff_pw = samples.unsqueeze(1) - samples.unsqueeze(0)
            norm_pw = torch.sqrt(torch.mean(diff_pw**2, dim=(-3, -2, -1)) + 1e-8)
            term2 = norm_pw.sum(dim=(0, 1)) / (2.0 * m_samples * (m_samples - 1))
            
            es += (term1 - term2).mean().item()
            
        return {"nll": nll / self.h_pred, "energy_score": es / self.h_pred}

    def sample(self, outputs, mode: str, temperature: float = 1.0, noise_cache: Optional[dict] = None) -> Tuple[List[dict], List[torch.Tensor]]:
        import numpy as np
        preds = []
        new_frames = []
        if not self.is_probabilistic:
            # outputs is (B, H, W, h_pred)
            for h in range(self.h_pred):
                sampled = outputs[..., h:h+1]
                # Return tensors instead of numpy to maintain GPU computation graph downstream
                sample_t = sampled[..., 0]
                preds.append({"sample": sample_t, "mean": sample_t})
                new_frames.append(sampled)
            return preds, new_frames

        # outputs is List[Normal]
        epsilon = noise_cache.get("epsilon") if noise_cache is not None else None
        for d in outputs:
            mu = d.mean
            std = d.stddev
            if mode == "mean":
                sampled = mu
            elif mode == "sample" or mode == "sample_with_main":
                if epsilon is None:
                    if self.use_grf and self.grf is not None:
                        epsilon = self.grf(mu.shape[0], mu.shape[1], mu.shape[2], mu.device)
                    else:
                        epsilon = torch.randn_like(mu)
                    if noise_cache is not None:
                        noise_cache["epsilon"] = epsilon
                sampled = mu + std * epsilon * temperature
                if mode == "sample_with_main" and sampled.shape[0] > 1:
                    sampled[0] = mu[0]
            else:
                sampled = mu

            sample_t = sampled[..., 0]
            mu_t = mu[..., 0]
            std_t = (std)[..., 0]
            preds.append({"sample": sample_t, "mean": mu_t, "std": std_t})
            new_frames.append(mu)

        return preds, new_frames


class LowRankGaussianHead(BaseHead):
    def __init__(self, cfg, in_channels: int):
        super().__init__(cfg)
        self.h_pred = cfg.h_pred
        self.is_probabilistic = cfg.is_probabilistic
        self.use_residual = getattr(cfg, "use_residual", True)
        self.min_std = cfg.min_std
        self.K = getattr(cfg, "rank_k", 4)
        
        self.components_per_step = 2 + self.K
        out_features = self.h_pred * self.components_per_step
        
        self.fc1 = nn.Linear(in_channels, 128)
        self.fc2 = nn.Linear(128, out_features)

    def forward(self, x: torch.Tensor, last_frame: torch.Tensor):
        x = F.gelu(self.fc1(x))
        out = self.fc2(x)
        
        B, H, W, _ = out.shape
        lf = last_frame.view(B, H, W, 1) if last_frame.dim() == 3 else last_frame.permute(0, 2, 3, 1)
        
        dists = []
        cur = lf
        for h in range(self.h_pred):
            start = h * self.components_per_step
            
            if self.use_residual:
                delta_mu = out[..., start : start + 1]
                cur = cur + delta_mu
                mu = cur
            else:
                mu = out[..., start : start + 1]
                
            sigma_0 = F.softplus(out[..., start + 1 : start + 2]) + self.min_std
            V_maps = out[..., start + 2 : start + 2 + self.K]
            
            dists.append({
                "mean": mu,
                "sigma_0": sigma_0,
                "V_maps": V_maps
            })
            
        return dists

    def compute_loss(self, outputs, targets, loss_cfg) -> torch.Tensor:
        loss = 0.0
        m_samples = getattr(loss_cfg, "m_samples", 4)
        normalize_l2 = getattr(loss_cfg, "normalize_l2", True)
        name = getattr(loss_cfg, "name", "energy_score")
        
        for h in range(self.h_pred):
            dist = outputs[h]
            mu = dist["mean"]                 # (B, H, W, 1)
            sigma_0 = dist["sigma_0"]         # (B, H, W, 1)
            V_maps = dist["V_maps"]           # (B, H, W, K)
            gt = targets[..., h:h+1]          # (B, H, W, 1)
            
            B, H, W, _ = mu.shape
            device = mu.device
            
            step_loss = 0.0
            
            if name in ["nll", "hybrid"]:
                marginal_var = (sigma_0**2) * torch.sum(V_maps**2, dim=-1, keepdim=True) + self.min_std**2
                
                # Cálculo explícito de NLL
                nll_raw = 0.5 * ((gt - mu)**2 / marginal_var + torch.log(marginal_var))
                
                # Aplicar Beta-NLL si beta está definido
                beta = getattr(loss_cfg, "beta", None)
                if beta is not None and beta > 0:
                    nll_loss = (nll_raw * (marginal_var.detach() ** beta)).mean()
                else:
                    nll_loss = nll_raw.mean()

                if name == "nll":
                    step_loss = nll_loss
                else:
                    # En modo híbrido sin factor ad-hoc, volvemos al balance normal 50/50
                    # ya que Beta-NLL controla la explosión de gradientes.
                    step_loss = 0.5 * nll_loss
            
            if name in ["energy_score", "hybrid"]:
                # Vectorized sampling: (M, B, 1, 1, K)
                epsilon = torch.randn(m_samples, B, 1, 1, self.K, device=device)
                spatial_perturbation = torch.sum(V_maps.unsqueeze(0) * epsilon, dim=-1, keepdim=True)
                
                # Independent pixel-wise noise floor to guarantee min_std
                independent_noise = torch.randn(m_samples, B, H, W, 1, device=device)
                samples = mu.unsqueeze(0) + sigma_0.unsqueeze(0) * spatial_perturbation + self.min_std * independent_noise
                
                diff_gt = samples - gt.unsqueeze(0)
                if normalize_l2:
                    norm_gt = torch.sqrt(torch.mean(diff_gt**2, dim=(-3, -2, -1)) + 1e-8)
                else:
                    norm_gt = torch.sqrt(torch.sum(diff_gt**2, dim=(-3, -2, -1)) + 1e-8)
                term1 = norm_gt.mean(dim=0)
                
                s1 = samples.unsqueeze(1)
                s2 = samples.unsqueeze(0)
                diff_pairwise = s1 - s2
                
                if normalize_l2:
                    norm_pairwise = torch.sqrt(torch.mean(diff_pairwise**2, dim=(-3, -2, -1)) + 1e-8)
                else:
                    norm_pairwise = torch.sqrt(torch.sum(diff_pairwise**2, dim=(-3, -2, -1)) + 1e-8)
                    
                term2 = norm_pairwise.sum(dim=(0, 1)) / (2.0 * m_samples * (m_samples - 1))
                es_loss = (term1 - term2).mean()
                
                if name == "energy_score":
                    step_loss = es_loss
                else:
                    step_loss = step_loss + 0.5 * es_loss
                    
            loss += step_loss
            
        return loss / self.h_pred

    def compute_metrics(self, outputs, targets) -> dict:
        nll = 0.0
        es = 0.0
        m_samples = 4
        
        for h in range(self.h_pred):
            dist = outputs[h]
            mu = dist["mean"]
            sigma_0 = dist["sigma_0"]
            V_maps = dist["V_maps"]
            gt = targets[..., h:h+1]
            
            B, H, W, _ = mu.shape
            device = mu.device
            
            # Approximate NLL using marginal variance (ignoring spatial cross-covariance)
            marginal_var = (sigma_0**2) * torch.sum(V_maps**2, dim=-1, keepdim=True) + self.min_std**2
            marginal_dist = Normal(mu, torch.sqrt(marginal_var) + 1e-8)
            nll += -marginal_dist.log_prob(gt).mean().item()
            
            # Energy Score
            samples_list = []
            for _ in range(m_samples):
                epsilon = torch.randn(B, 1, 1, self.K, device=device)
                spatial_perturbation = torch.sum(V_maps * epsilon, dim=-1, keepdim=True)
                independent_noise = torch.randn(B, H, W, 1, device=device)
                sample = mu + sigma_0 * spatial_perturbation + self.min_std * independent_noise
                samples_list.append(sample)
                
            samples = torch.stack(samples_list, dim=0) # (M, B, H, W, 1)
            diff_gt = samples - gt.unsqueeze(0)
            norm_gt = torch.sqrt(torch.mean(diff_gt**2, dim=(-3, -2, -1)) + 1e-8)
            term1 = norm_gt.mean(dim=0)
            
            diff_pairwise = samples.unsqueeze(1) - samples.unsqueeze(0)
            norm_pairwise = torch.sqrt(torch.mean(diff_pairwise**2, dim=(-3, -2, -1)) + 1e-8)
            term2 = norm_pairwise.sum(dim=(0, 1)) / (2.0 * m_samples * (m_samples - 1))
            
            es += (term1 - term2).mean().item()
            
        return {"nll": nll / self.h_pred, "energy_score": es / self.h_pred}

    def sample(self, outputs, mode: str, temperature: float = 1.0, noise_cache: Optional[dict] = None) -> Tuple[List[dict], List[torch.Tensor]]:
        import numpy as np
        preds = []
        new_frames = []
        epsilon = noise_cache.get("epsilon") if noise_cache is not None else None
        for dist in outputs:
            mu = dist["mean"]
            sigma_0 = dist["sigma_0"]
            V_maps = dist["V_maps"]
            
            if mode == "mean":
                sampled = mu
            elif mode == "sample" or mode == "sample_with_main":
                if epsilon is None:
                    B, H, W, _ = mu.shape
                    epsilon = torch.randn(B, 1, 1, self.K, device=mu.device)
                    if noise_cache is not None:
                        noise_cache["epsilon"] = epsilon
                spatial_perturbation = torch.sum(V_maps * epsilon, dim=-1, keepdim=True)
                independent_noise = torch.randn_like(mu)
                sampled = mu + (sigma_0 * spatial_perturbation + self.min_std * independent_noise) * temperature
                if mode == "sample_with_main" and sampled.shape[0] > 1:
                    sampled[0] = mu[0]
            else:
                sampled = mu
                
            # El verdadero Std Dev marginal de la perturbación (incluyendo el piso de ruido independiente)
            true_std = torch.sqrt((sigma_0**2) * torch.sum(V_maps**2, dim=-1, keepdim=True) + self.min_std**2)
            
            sample_t = sampled[..., 0]
            mu_t = mu[..., 0]
            std_t = true_std[..., 0]
            
            preds.append({"sample": sample_t, "mean": mu_t, "std": std_t})
            new_frames.append(mu)
            
        return preds, new_frames


def build_head(cfg, in_channels: int) -> BaseHead:
    if cfg.type == "diagonal":
        return DiagonalGaussianHead(cfg, in_channels)
    elif cfg.type == "low_rank":
        return LowRankGaussianHead(cfg, in_channels)
    raise ValueError(f"Unknown head type: {cfg.type}")
