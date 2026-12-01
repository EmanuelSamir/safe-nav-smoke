import argparse
import logging
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict

import json
import numpy as np
import torch
import yaml
from tqdm import tqdm

sys.path.append(os.getcwd())

from src.agents.dubins_robot import DubinsRobot
from src.controllers.multi_agent_cbf import MultiAgentCBFController
from src.env.smoke_env import SmokeEnv
from src.utils.time_tracker import TimeTracker

from projects.multi_agent.step_07_full_integration.schema import IntegrationConfig
from src.models.shared.schemas import (
    TrainingDataConfig,
    TrainingLossConfig,
    TrainingOptimizerConfig,
    TrainingCheckpointConfig,
    TrainingVisualizerConfig,
    TrainingConfig,
    FNOTrainingConfig,
    ConvLSTMTrainingConfig,
    FNOConfig,
    ConvLSTMConfig,
    ModelConfig
)

# PyTorch 2.6 defaults to weights_only=True, we need to allowlist the config classes saved in the checkpoint
torch.serialization.add_safe_globals([
    TrainingDataConfig,
    TrainingLossConfig,
    TrainingOptimizerConfig,
    TrainingCheckpointConfig,
    TrainingVisualizerConfig,
    TrainingConfig,
    FNOTrainingConfig,
    ConvLSTMTrainingConfig,
    FNOConfig,
    ConvLSTMConfig,
    ModelConfig
])
# Optional imports for FNO mode
try:
    from src.models.lightning_fno import FNOLightningModule
    from src.models.shared.schemas import FNOTrainingConfig
    from src.wrappers.smoke_forecast_wrapper import _cvar
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("run_integration")


def load_config(config_path: str) -> IntegrationConfig:
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), config_path)
    with open(config_path, "r") as f:
        yaml_data = yaml.safe_load(f) or {}
    return IntegrationConfig.model_validate(yaml_data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_persistent.yaml", help="Path to config file")
    parser.add_argument("--test", action="store_true", help="Run in test mode (only 1 episode) to quickly verify")
    args, _ = parser.parse_known_args()

    cfg = load_config(args.config)
    log.info(f"Loaded configuration for experiment_mode: {cfg.experiment_mode}")

    import datetime
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Modify output directory to segregate datasets by experiment mode and add timestamp
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join("outputs", cfg.project_name, cfg.sub_project_name, cfg.experiment_mode, timestamp)
    os.makedirs(save_dir, exist_ok=True)
    cfg.env.save_transitions_path = save_dir
    cfg.env.remove_dead_agents = False

    # 1. Setup Environment first (crucial for PlaybackConfig)
    log.info(f"Initializing SmokeEnv for {cfg.env.num_agents} agents...")
    env = SmokeEnv(
        env_cfg=cfg.env,
        robot_cfg=cfg.robot,
        sensor_cfg=cfg.sensor,
        simulator_cfg=cfg.simulator,
    )

    # 2. Load Predictive Model if FNO mode
    fno_model = None
    if cfg.experiment_mode == "fno":
        log.info("Loading FNO model...")
        with open(cfg.fno_config, "r") as f:
            fno_cfg_data = yaml.safe_load(f)
        fno_train_cfg = TrainingConfig.model_validate(fno_cfg_data)

        # H and W come directly from the Playback simulator
        H = env.smoke_simulator.H
        W = env.smoke_simulator.W
        x_size = env.smoke_simulator.cfg.x_size
        y_size = env.smoke_simulator.cfg.y_size

        if fno_train_cfg.model.type == "conv_lstm":
            from src.models.lightning_conv_lstm import ConvLSTMLightningModule
            fno_model = ConvLSTMLightningModule.load_from_checkpoint(
                cfg.fno_checkpoint, t_cfg=fno_train_cfg, H=H, W=W, x_size=x_size, y_size=y_size
            )
        else:
            fno_model = FNOLightningModule.load_from_checkpoint(
                cfg.fno_checkpoint, t_cfg=fno_train_cfg, H=H, W=W, x_size=x_size, y_size=y_size
            )
        fno_model.to(device)
        fno_model.eval()
        log.info("FNO model loaded successfully.")

    # 3. Setup Controller
    # Initialize MultiAgent controllers
    if cfg.experiment_mode == "discrete_cbf":
        log.info("Initializing MultiAgentDiscreteCBFController...")
        from src.controllers.multi_agent_discrete_cbf import MultiAgentDiscreteCBFController
        controller = MultiAgentDiscreteCBFController(
            config=cfg.discrete_cbf,
            env_config=cfg.env,
            robot_config=cfg.robot,
            num_agents=cfg.env.num_agents
        )
    else:
        log.info("Initializing MultiAgentCBFController (DualGuard)...")
        # DualGuard CBF uses BaseMultiAgentController wiring
        controller = MultiAgentCBFController(
            num_agents=cfg.env.num_agents,
            robot_config=cfg.robot,
            config=cfg.cbf,
            goal_thresh=cfg.env.goal_radius,
            dtype=torch.float32
        )

    # Set goals from config
    goals_dict = {
        f"agent_{i}": np.array(cfg.env.goal_locations[i]) for i in range(cfg.env.num_agents)
    }
    controller.set_goals(goals_dict)

    # 4. Run Simulation Loop
    log.info("Starting simulation loop...")
    # Determine number of episodes
    if args.test:
        num_episodes_to_run = 1
        log.info("Test mode enabled. Running only 1 episode.")
    elif hasattr(env, "smoke_simulator") and hasattr(env.smoke_simulator, "num_episodes"):
        num_episodes_to_run = env.smoke_simulator.num_episodes
    else:
        num_episodes_to_run = 1

    h_ctx = fno_train_cfg.model.h_ctx if cfg.experiment_mode == "fno" else 1
    if cfg.env.max_steps:
        max_steps = cfg.env.max_steps
    else:
        raise Exception("max steps not defined")

    # Initialize TimeTracker
    tracker = TimeTracker()
    episode_summaries = []

    for ep in range(num_episodes_to_run):
        obs, _ = env.reset(seed=ep)
        ep_tracker = TimeTracker()
        ep_rewards = {f"agent_{i}": 0.0 for i in range(cfg.env.num_agents)}
        agent_smoke_history = {f"agent_{i}": [] for i in range(cfg.env.num_agents)}
        agent_finished_data = {}

        # Buffers for FNO context window
        smoke_history = deque(maxlen=h_ctx)

        for step in tqdm(range(max_steps), desc=f"Ep {ep+1}/{num_episodes_to_run}"):
            # Check if any agent is still active, else break
            if not obs:
                break
                
            # Get global smoke from the first available agent
            first_agent_key = next(iter(obs.keys()))
            agent_obs = obs[first_agent_key]

            smoke_density = agent_obs["smoke_density"]
            smoke_positions = agent_obs["smoke_density_location"]
            
            # Grid dimensions from playback
            H = env.smoke_simulator.H
            W = env.smoke_simulator.W
            
            if cfg.experiment_mode == "discrete_cbf":
                with tracker.track("discrete_cbf_control"), ep_tracker.track("discrete_cbf_control"):
                    cmd_dict = controller.get_commands(obs)
                    action = cmd_dict
            else:
                # MPPI logic for maps
                maps_deque = deque(maxlen=cfg.cbf.mppi.horizon)
                
                if cfg.experiment_mode == "persistent":
                    # Duplicate current smoke density across the entire horizon
                    for _ in range(cfg.cbf.mppi.horizon):
                        maps_deque.append((smoke_positions, smoke_density.flatten()))
                        
                elif cfg.experiment_mode == "ignorant":
                    # Ignorant baseline: provide zero smoke so agents navigate purely ignoring smoke
                    zero_smoke = torch.zeros_like(smoke_density.flatten())
                    for _ in range(cfg.cbf.mppi.horizon):
                        maps_deque.append((smoke_positions, zero_smoke))
                        
                elif cfg.experiment_mode == "fno":
                    # Reshape smoke to (H, W) and append to history
                    smoke_grid = smoke_density.reshape(H, W)
                    smoke_history.append(torch.tensor(smoke_grid, dtype=torch.float32, device=device))
                    
                    # If we have enough context frames, run autoregressive prediction
                    if len(smoke_history) == h_ctx:
                        with tracker.track("fno_inference"), ep_tracker.track("fno_inference"):
                            with torch.no_grad():
                                # Stack context: (1, h_ctx, H, W)
                                ctx_w = torch.stack(list(smoke_history)).unsqueeze(0)
                                
                                preds = fno_model.model.autoregressive_forecast(
                                    ctx_w, seed_t_start=0, horizon=cfg.cbf.mppi.horizon, mode="mean"
                                )
                                
                                # Populate maps_deque with forecasted frames
                                for p in preds:
                                    pred_mean = p["mean"][0] # (H, W)
                                    pred_std = p["std"][0]
                                    cvar_grid = _cvar(pred_mean, pred_std, alpha=cfg.fno_cvar_alpha)
                                    maps_deque.append((smoke_positions, cvar_grid.flatten()))
                    else:
                        # Fallback to persistent if context is not yet full
                        for _ in range(cfg.cbf.mppi.horizon):
                            maps_deque.append((smoke_positions, smoke_density.flatten()))

                controller.set_maps(maps_deque)
                
                # get_commands returns Dict[str, torch.Tensor]
                with tracker.track("control"), ep_tracker.track("control"):
                    cmd_dict = controller.get_commands(obs)
                    action = cmd_dict

            # Step the environment
            with tracker.track("env_step"), ep_tracker.track("env_step"):
                obs, rewards, terminations, truncations, infos = env.step(action)
            
            for agent_key, r in rewards.items():
                ep_rewards[agent_key] += r
                
            # Track smoke density on robot position
            for agent_key in obs.keys():
                idx = int(agent_key.split("_")[1])
                smoke_val = float(np.ravel(env.get_smoke_density_in_robot(idx))[0])
                agent_smoke_history[agent_key].append(smoke_val)
            
            # Render
            if cfg.env.render and cfg.env.render != "none":
                with tracker.track("render"), ep_tracker.track("render"):
                    env.render(controller=controller)
                    
            # Check for completed agents to record summaries
            for agent_key, term in terminations.items():
                if (term or truncations.get(agent_key, False)) and agent_key not in agent_finished_data:
                    info_agent = infos.get(agent_key, {})
                    log.info(f"Episode {ep} Agent {agent_key} finished at step {step}. Info: {info_agent}")
                    
                    hist = agent_smoke_history[agent_key]
                    
                    # Build episode summary
                    ep_row = {
                        "episode": ep,
                        "agent_id": agent_key,
                        "steps_taken": step,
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
                    for k, v in ep_tracker.summary().items():
                        ep_row[f"{k}_mean_ms"] = v["mean (ms)"]
                        ep_row[f"{k}_total_ms"] = v["total (ms)"]
                    
                    episode_summaries.append(ep_row)
                    agent_finished_data[agent_key] = True

            # Check if episode should end
            all_term = all(terminations.values()) if isinstance(terminations, dict) else terminations
            any_trunc = any(truncations.values()) if isinstance(truncations, dict) else truncations
            if all_term or any_trunc:
                log.info(f"Episode {ep} finished early at step {step} (all terminated or truncated).")
                break

                
        # Close renderer to finalize the video for this episode
        if getattr(env, "renderer", None) is not None:
            env.renderer.close()

    env.close()
    
    # Save TimeTracker metrics to output directory
    save_dir = cfg.env.save_transitions_path
    timing_file = os.path.join(save_dir, "timing_metrics.json")
    with open(timing_file, "w") as f:
        json.dump(tracker.summary(), f, indent=4)
        
    # Save episode summaries to CSV
    if episode_summaries:
        import pandas as pd
        df_summaries = pd.DataFrame(episode_summaries)
        summaries_file = os.path.join(save_dir, "episode_summaries.csv")
        df_summaries.to_csv(summaries_file, index=False)
        
    tracker.pretty_print()
    log.info(f"Simulation completed. Summaries and transitions saved to {save_dir}")

if __name__ == "__main__":
    main()
