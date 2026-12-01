import argparse
import os
import sys
import yaml
import json
import torch
import numpy as np
import logging
from tqdm import tqdm
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.append(os.getcwd())

from src.utils.time_tracker import TimeTracker
from projects.multi_agent.step_06_ensemble_evaluation.diagnostics import save_diagnostic_snapshot
from src.env.smoke_env import SmokeEnv
from src.models.lightning_fno import FNOLightningModule
from src.models.shared.schemas import (
    FNOTrainingConfig, TrainingVisualizerConfig, TrainingDataConfig, 
    TrainingCheckpointConfig, TrainingLossConfig, TrainingOptimizerConfig, 
    FNOConfig, DiagonalHeadConfig, LowRankHeadConfig
)
from src.controllers.multi_agent_hj import MultiAgentHJController
from src.controllers.multi_agent_cbf import MultiAgentCBFController
from src.controllers.base_multi_agent import BaseMultiAgentController

# Local imports
from schema import EnsembleConfig
from mappers import InstantaneousMapper, CollageMapper, EnsembleMapper
from dashboard import Dashboard


class EnsembleEvaluator:
    def __init__(self, config_path: str, strategy_override: str = None):
        self.cfg = self._load_config(config_path)
        if strategy_override is not None:
            self.cfg.mapping.strategy = strategy_override
        self.device = self.cfg.device
        
        self.env = self._setup_env()
        self.fno_model = self._setup_model()
        self.mapper = self._setup_mapper()
        
        if self.cfg.render_dashboard:
            half_width = getattr(self.cfg.sensor, "x_fov_size", 10.0) / 2.0
            self.dashboard = Dashboard(
                self.cfg.env.num_agents, 
                self.env.smoke_simulator.cfg.x_size, 
                self.env.smoke_simulator.cfg.y_size, 
                half_width
            )
        else:
            self.dashboard = None
            
        self.controller = self._setup_controller()
        self.coords_global = self._setup_coordinates()
        
    def _load_config(self, config_path: str) -> EnsembleConfig:
        with open(config_path, "r") as f:
            yaml_data = yaml.safe_load(f) or {}
        return EnsembleConfig.model_validate(yaml_data)
        
    def _setup_env(self) -> SmokeEnv:
        env_cfg_obj = self.cfg.env.model_copy(update={"remove_dead_agents": False})
        robot_cfg = self.cfg.robot.model_copy(update={"device": self.device})
        return SmokeEnv(
            env_cfg=env_cfg_obj,
            robot_cfg=robot_cfg,
            sensor_cfg=self.cfg.sensor,
            simulator_cfg=self.cfg.simulator
        )
        
    def _setup_model(self) -> FNOLightningModule:
        print(f"Loading FNO model from {self.cfg.fno_checkpoint}...")
        try:
            torch.serialization.add_safe_globals([
                FNOTrainingConfig, TrainingVisualizerConfig, TrainingDataConfig, 
                TrainingCheckpointConfig, TrainingLossConfig, TrainingOptimizerConfig, 
                FNOConfig, DiagonalHeadConfig, LowRankHeadConfig
            ])
        except AttributeError:
            pass # older pytorch versions

        with open(self.cfg.fno_config, "r") as f:
            fno_cfg_data = yaml.safe_load(f)
        self.fno_train_cfg = FNOTrainingConfig.model_validate(fno_cfg_data)
        
        H_grid = self.env.smoke_simulator.H
        W_grid = self.env.smoke_simulator.W
        
        fno_model = FNOLightningModule.load_from_checkpoint(
            self.cfg.fno_checkpoint, 
            t_cfg=self.fno_train_cfg, 
            H=H_grid, W=W_grid, 
            x_size=self.env.smoke_simulator.cfg.x_size, 
            y_size=self.env.smoke_simulator.cfg.y_size
        )
        fno_model.to(self.device)
        fno_model.eval()
        return fno_model
        
    def _setup_mapper(self):
        H_grid = self.env.smoke_simulator.H
        W_grid = self.env.smoke_simulator.W
        res = self.env.smoke_simulator.cfg.resolution
        num_agents = self.cfg.env.num_agents
        ensemble_size = self.cfg.mapping.ensemble_size
        noise_std = self.cfg.mapping.noise_std
        half_width = getattr(self.cfg.sensor, "x_fov_size", 10.0) / 2.0
        h_ctx = self.fno_train_cfg.model.h_ctx
        
        if self.cfg.mapping.strategy == "instantaneous":
            return InstantaneousMapper(h_ctx, H_grid, W_grid, half_width, num_agents, self.device, resolution=res, ensemble_size=1, noise_std=noise_std)
        elif self.cfg.mapping.strategy == "collage":
            return CollageMapper(h_ctx, H_grid, W_grid, half_width, num_agents, self.device, resolution=res, ensemble_size=1, noise_std=noise_std)
        elif self.cfg.mapping.strategy in ["ensemble", "pure_epistemic"]:
            return EnsembleMapper(h_ctx, H_grid, W_grid, half_width, num_agents, self.device, resolution=res, ensemble_size=ensemble_size, noise_std=noise_std)
        elif self.cfg.mapping.strategy == "age_heuristic":
            from mappers import AgeHeuristicMapper
            return AgeHeuristicMapper(h_ctx, H_grid, W_grid, half_width, num_agents, self.device, resolution=res, ensemble_size=1, noise_std=noise_std, max_unc=self.cfg.mapping.heuristic_max_unc, half_life=self.cfg.mapping.age_half_life)
        elif self.cfg.mapping.strategy == "diffusion_heuristic":
            from mappers import DiffusionHeuristicMapper
            return DiffusionHeuristicMapper(h_ctx, H_grid, W_grid, half_width, num_agents, self.device, resolution=res, ensemble_size=1, noise_std=noise_std, max_unc=self.cfg.mapping.heuristic_max_unc, half_life=self.cfg.mapping.age_half_life)
        else:
            raise ValueError(f"Unknown strategy: {self.cfg.mapping.strategy}")

    def _setup_controller(self):
        num_agents = self.cfg.env.num_agents
        robot_cfg = self.cfg.robot.model_copy(update={"device": self.device})
        self.cfg.controller.mppi.device = self.device
        ctrl_type = getattr(self.cfg.controller, "type", "nominal")
        
        if ctrl_type == "hj":
            controller = MultiAgentHJController(num_agents=num_agents, robot_config=robot_cfg, config=self.cfg.controller)
            if self.cfg.controller.mode != "online_dual-guard":
                print("Precomputing HJ relative BRT...")
                controller.solve_relative()
        elif ctrl_type == "cbf":
            controller = MultiAgentCBFController(num_agents=num_agents, robot_config=robot_cfg, config=self.cfg.controller, goal_thresh=self.cfg.env.goal_radius)
        else:
            controller = BaseMultiAgentController(num_agents=num_agents, robot_config=robot_cfg, config=self.cfg.controller, goal_thresh=self.cfg.env.goal_radius, dtype=torch.float32)
            
        goals_dict = {f"agent_{i}": np.array(self.cfg.env.goal_locations[i]) for i in range(num_agents)}
        controller.set_goals(goals_dict)
        return controller

    def _setup_coordinates(self):
        H_grid = self.env.smoke_simulator.H
        W_grid = self.env.smoke_simulator.W
        res = self.env.smoke_simulator.cfg.resolution
        x_coords = (np.arange(W_grid) + 0.5) * res
        y_coords = (np.arange(H_grid) + 0.5) * res
        y_grid, x_grid = np.meshgrid(y_coords, x_coords, indexing="ij")
        return np.stack([x_grid, y_grid], axis=-1).reshape(-1, 2)

    def run(self):
        num_agents = self.cfg.env.num_agents
        horizon = self.cfg.controller.mppi.horizon
        H_grid = self.env.smoke_simulator.H
        W_grid = self.env.smoke_simulator.W
        
        from metrics import BenchmarkTracker, EpisodeMetrics
        output_dir = os.path.join(self.cfg.env.save_transitions_path or "outputs/multi_agent_experiment/ensemble", "benchmarks")
        tracker_bench = BenchmarkTracker(output_dir, self.cfg.mapping.strategy)
        episode_summaries = []
        
        for ep in range(self.cfg.episodes):
            print(f"\n--- Starting Episode {ep + 1}/{self.cfg.episodes} ---")
            
            initial_state_list = []
            for i in range(num_agents):
                goal = np.array(self.cfg.env.goal_locations[i])
                start = np.array(self.cfg.env.initial_locations[i])
                heading = np.arctan2(goal[1] - start[1], goal[0] - start[0])
                initial_state_list.append({
                    "location": start.astype(np.float32),
                    "angle": np.array([heading], dtype=np.float32),
                })
                
            obs, _ = self.env.reset(initial_state=initial_state_list, seed=ep)
            
            agent_paths = {f"agent_{i}": [] for i in range(num_agents)}
            smoke_exposures = []
            agent_smoke_history = {f"agent_{i}": [] for i in range(num_agents)}
            ep_rewards = {f"agent_{i}": 0.0 for i in range(num_agents)}
            agent_finished_data = {}
            finished = False
            t = 0
            agent_terminated = {f"agent_{i}": False for i in range(num_agents)}
            prev_pred = None
            
            pbar = tqdm(total=self.cfg.env.max_steps, desc=f"Episode {ep + 1}")
            tracker = TimeTracker()
            
            try:
            
                while not finished and t < self.cfg.env.max_steps:
                    # Update contexts
                    with tracker.track("Mapper Update"):
                        self.mapper.update(obs, predicted_next_frame=prev_pred)
                
                    # Forecast
                    with tracker.track("FNO Forecast"):
                        seed_frames = self.mapper.get_contexts() # (B, h_ctx, H, W)
                    
                        if self.cfg.mapping.strategy == "pure_epistemic":
                            forecast_mode = "mean"
                        else:
                            forecast_mode = "sample_with_main"
                        
                        forecast_temp = self.cfg.mapping.sampling_temperature
                            
                        # Call autoregressive_forecast directly, removing 'num_samples' since B is determined by seed_frames
                        preds = self.fno_model.model.autoregressive_forecast(
                            seed_frames=seed_frames, 
                            seed_t_start=t, 
                            horizon=horizon, 
                            mode=forecast_mode,
                            temperature=forecast_temp
                        )
                
                    # Store the 1-step ahead prediction
                    if self.cfg.mapping.strategy == "ensemble":
                        prev_pred = preds[0]['sample']
                    elif self.cfg.mapping.strategy == "pure_epistemic":
                        prev_pred = preds[0]['mean']
                    elif self.cfg.mapping.strategy in ["age_heuristic", "diffusion_heuristic"]:
                        prev_pred = preds[0]['mean']
                    else:
                        prev_pred = None
                
                    # We perform visualization operations on CPU if dashboard is enabled
                    with tracker.track("Dashboard Data Prep"):
                        if self.dashboard is not None and t % 2 == 0:
                            heuristic_epistemic_map = self.mapper.get_epistemic_map()
                        
                            if self.cfg.mapping.strategy in ["ensemble", "pure_epistemic"]:
                                std_epistemic_vis = preds[0]['mean'].std(dim=0).detach().cpu().numpy().astype(np.float32)
                            elif heuristic_epistemic_map is not None:
                                std_epistemic_vis = heuristic_epistemic_map.detach().cpu().numpy().astype(np.float32)
                            elif self.cfg.mapping.strategy == "collage":
                                std_epistemic_vis = np.zeros_like(seed_frames[0, -1].detach().cpu().numpy().astype(np.float32))
                            else:
                                std_epistemic_vis = np.zeros_like(preds[0]['sample'][0].detach().cpu().numpy().astype(np.float32))
                    
                    with tracker.track("Cost & Maps Prep"):
                        heuristic_epistemic_map = self.mapper.get_epistemic_map()
                        cost_map_vis = None
                    
                        maps_deque = deque(maxlen=horizon)
                        for h in range(horizon):
                            pred_step = min(h, len(preds) - 1)
                        
                            if self.cfg.mapping.strategy in ["ensemble", "pure_epistemic"]:
                                mean_h = preds[pred_step]['mean'][0] # (H, W)
                                std_aleatoric_h = preds[pred_step]['std'].mean(dim=0) # (H, W)
                                std_epistemic_h = preds[pred_step]['mean'].std(dim=0) # (H, W)
                            elif heuristic_epistemic_map is not None:
                                mean_h = preds[pred_step]['mean'][0]
                                std_aleatoric_h = preds[pred_step]['std'][0]
                                std_epistemic_h = heuristic_epistemic_map
                            elif self.cfg.mapping.strategy == "collage":
                                mean_h = seed_frames[0, -1]
                                std_aleatoric_h = torch.zeros_like(mean_h)
                                std_epistemic_h = torch.zeros_like(mean_h)
                            else:
                                mean_h = preds[pred_step]['sample'][0] # (H, W) - tensor
                                std_aleatoric_h = preds[pred_step]['std'][0] # (H, W) - tensor
                                std_epistemic_h = torch.zeros_like(mean_h)
                        
                            # Compute cost using CVaR for aleatoric + tensors for performance
                            from src.wrappers.smoke_forecast_wrapper import _cvar
                            cvar_aleatoric = _cvar(mean_h, std_aleatoric_h, alpha=getattr(self.cfg.mapping, 'cvar_alpha', 0.95))
                            cost_h = cvar_aleatoric - self.cfg.mapping.cost_beta * std_epistemic_h
                            cost_h = torch.clamp(cost_h, 0.0, 1.0)
                            
                            if h == 0 and self.dashboard is not None and t % 2 == 0:
                                cost_map_vis = cost_h.detach().cpu().numpy().astype(np.float32)
                        
                            # Pass the tensor directly to the controller (avoiding CPU transfer)
                            maps_deque.append((self.coords_global, cost_h.view(-1)))
                    
                    # Control
                    with tracker.track("Controller MPPI"):
                        self.controller.set_maps(maps_deque)
                        commands_dict = self.controller.get_commands(obs)
                        step_actions = {k: cmd.detach().cpu().numpy() for k, cmd in commands_dict.items()}
                
                    # Simulation Step
                    with tracker.track("Env Step"):
                        next_obs, reward, terminated, truncated, infos = self.env.step(step_actions)
                
                    for i in range(num_agents):
                        agent_key = f"agent_{i}"
                        if agent_key in obs:
                            loc = obs[agent_key]["location"].copy()
                            agent_paths[agent_key].append(loc)
                            
                            # Also collect smoke density & reward
                            density = self.env.get_smoke_density_in_robot(i)
                            agent_smoke_history[agent_key].append(density)
                        if isinstance(reward, dict) and agent_key in reward:
                            ep_rewards[agent_key] += reward[agent_key]
                            
                    # Check for completed agents to record summaries
                    if isinstance(terminated, dict):
                        for agent_key, term in terminated.items():
                            is_trunc = truncated.get(agent_key, False) if isinstance(truncated, dict) else truncated
                            if (term or is_trunc) and agent_key not in agent_finished_data:
                                agent_finished_data[agent_key] = {
                                    "step": t + 1,
                                    "info": infos.get(agent_key, {}) if isinstance(infos, dict) else {}
                                }
                
                    # Record smoke exposure
                    step_smoke = [self.env.get_smoke_density_in_robot(i) for i in range(num_agents)]
                    smoke_exposures.append(step_smoke)
                
                    # Dashboard Update
                    with tracker.track("Dashboard Rendering"):
                        if self.dashboard is not None and t % 2 == 0:
                            gt_smoke_flat = self.env.smoke_simulator.get_smoke_density(self.coords_global)
                            if torch.is_tensor(gt_smoke_flat):
                                gt_smoke_flat = gt_smoke_flat.detach().cpu().numpy()
                            gt_smoke_map = gt_smoke_flat.reshape(H_grid, W_grid)
                        
                            _, in_fov_grid, _ = self.mapper._get_fov_mask(obs)
                            self.dashboard.update(
                                t, gt_smoke_map, cost_map_vis, std_epistemic_vis, 
                                in_fov_grid, obs, self.cfg.env.goal_locations, agent_paths, controller=self.controller
                            )
                
                    with tracker.track("Diagnostic Plotting"):
                        if self.cfg.save_diagnostic_plots:
                            diag_out = os.path.join(self.cfg.env.save_transitions_path or "outputs/multi_agent_experiment/ensemble", f"diagnostics_ep_{ep}")
                            save_diagnostic_snapshot(t, seed_frames, preds, self.coords_global.extent if hasattr(self.coords_global, 'extent') else [0, self.env.smoke_simulator.cfg.x_size, 0, self.env.smoke_simulator.cfg.y_size], diag_out)
                    
                    obs = next_obs
                
                    # Check termination by accumulating the environment's terminated flags
                    if isinstance(terminated, dict):
                        for k, v in terminated.items():
                            if v:
                                agent_terminated[k] = True
                        all_term = all(agent_terminated.values())
                    else:
                        all_term = terminated
                    
                    any_trunc = any(truncated.values()) if isinstance(truncated, dict) else truncated
                
                    if all_term or any_trunc:
                        if all_term:
                            print(f"\n[Success] All agents terminated (reached goals or other condition) at step {t}!")
                        finished = True
                    
                    t += 1
                    pbar.update(1)
                
                    if self.cfg.dry_run and t >= 1:
                        print("\n[Dry Run] Terminating episode early.")
                        break
                
                pbar.close()
                tracker.pretty_print()
                
                # Build episode summary per agent
                for i in range(num_agents):
                    agent_key = f"agent_{i}"
                    hist = agent_smoke_history[agent_key]
                    fin_data = agent_finished_data.get(agent_key, {"step": t, "info": {}})
                    info_agent = fin_data["info"]
                    
                    ep_row = {
                        "episode": ep,
                        "agent_id": agent_key,
                        "steps_taken": fin_data["step"],
                        "total_reward": ep_rewards[agent_key],
                        "is_success": info_agent.get("is_success", False),
                        "collision": info_agent.get("collision", False),
                        "smoke_death": info_agent.get("smoke_death", False),
                        "smoke_mean": float(np.mean(hist)) if hist else 0.0,
                        "smoke_max": float(np.max(hist)) if hist else 0.0,
                        "smoke_median": float(np.percentile(hist, 50)) if hist else 0.0,
                        "smoke_q1": float(np.percentile(hist, 25)) if hist else 0.0,
                        "smoke_q3": float(np.percentile(hist, 75)) if hist else 0.0,
                    }
                    # Append episode metrics
                    for t_name, v in tracker.summary().items():
                        ep_row[f"{t_name}_mean_ms"] = v["mean (ms)"]
                        ep_row[f"{t_name}_total_ms"] = v["total (ms)"]
                    
                    episode_summaries.append(ep_row)
                
                # Legacy metrics
                all_smoke = np.concatenate(smoke_exposures).flatten()
                mean_smoke = float(np.mean(all_smoke))
                max_smoke = float(np.max(all_smoke))
                print(f"Episode {ep + 1} completed in {t} steps.")
                print(f"Metrics -> Mean Smoke: {mean_smoke:.4f} | Max Smoke: {max_smoke:.4f}")
                
                if self.dashboard is not None:
                    gif_path = os.path.join(
                        self.cfg.env.save_transitions_path if self.cfg.env.save_transitions_path else "outputs/multi_agent_experiment/ensemble", 
                        f"run_persistent_{self.cfg.mapping.strategy}_ep{ep}.gif"
                    )
                    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
                    self.dashboard.save(gif_path)
                
                # Extract smoke tracking logic to metrics
                flat_smoke = [s for sublist in smoke_exposures for s in sublist]
                if len(flat_smoke) > 0:
                    smoke_sum = np.sum(flat_smoke)
                    smoke_mean = np.mean(flat_smoke)
                    smoke_max = np.max(flat_smoke)
                else:
                    smoke_sum = smoke_mean = smoke_max = 0.0
                    
                episode_metrics = EpisodeMetrics(
                    strategy_name=self.cfg.mapping.strategy,
                    episode_idx=ep,
                    success=all_term,
                    steps=t,
                    smoke_mean=smoke_mean,
                    smoke_max=smoke_max,
                    smoke_accumulated=smoke_sum
                )
                tracker_bench.record_episode(episode_metrics)
                
            except KeyboardInterrupt:
                logger.warning("Interrupted by user, stopping episode loop.")
                break
            except Exception as e:
                logger.error(f"Error during episode {ep + 1}: {e}", exc_info=True)

        self.env.close()
        
        # Save per-agent summaries to CSV
        if episode_summaries:
            import pandas as pd
            df_summaries = pd.DataFrame(episode_summaries)
            summaries_file = os.path.join(output_dir, f"episode_summaries_{self.cfg.mapping.strategy}.csv")
            df_summaries.to_csv(summaries_file, index=False)
            logger.info(f"Per-agent summaries saved to {summaries_file}")
            
        logger.info(f"Experiment finished! Results saved in {tracker_bench.csv_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="projects/multi_agent/step_06_ensemble_evaluation/experiment_cfg.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on")
    parser.add_argument("--strategy", type=str, default=None, help="Mapping strategy to use (overrides config)")
    args = parser.parse_args()
    
    evaluator = EnsembleEvaluator(args.config, strategy_override=args.strategy)
    evaluator.run()

if __name__ == "__main__":
    main()
