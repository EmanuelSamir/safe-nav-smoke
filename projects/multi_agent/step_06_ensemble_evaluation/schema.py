import torch
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, model_validator

from src.env.schemas import EnvConfig
from src.agents.schemas import RobotConfig, DubinsConfig
from src.env.simulator.schemas import PlaybackConfig, DownwardsSensorConfig
from src.controllers.schemas import BaseMultiAgentConfig, ControllerConfigType

class MappingConfig(BaseModel):
    strategy: str = "instantaneous" # "instantaneous", "collage", "persistent", "epistemic_persistent", "age_heuristic", "diffusion_heuristic"
    cost_alpha: float = 1.0
    cvar_alpha: float = 0.95
    cost_beta: float = 0.5
    ensemble_size: int = 8
    noise_std: float = 0.2
    sampling_temperature: float = 1.0
    
    # Heuristic Mappers parameters
    heuristic_max_unc: float = 0.5
    age_half_life: float = 40.0 # Time steps to reach 50% uncertainty

class EnsembleConfig(BaseModel):
    env: EnvConfig
    device: str = Field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    robot: RobotConfig = Field(default_factory=DubinsConfig)
    simulator: PlaybackConfig = Field(default_factory=lambda: PlaybackConfig(data_path="data/structured_multi_agent_env"))
    sensor: DownwardsSensorConfig = Field(default_factory=DownwardsSensorConfig)
    controller: ControllerConfigType
    mapping: MappingConfig
    fno_checkpoint: str
    fno_config: str
    episodes: int = 100
    render_dashboard: bool = False
    dry_run: bool = False
    save_diagnostic_plots: bool = False

    @model_validator(mode="before")
    @classmethod
    def inject_params(cls, data: Any) -> Any:
        if isinstance(data, dict):
            robot_cfg = data.get("robot", {})
            env_cfg = data.get("env", {})
            ctrl_cfg = data.get("controller", {})
            
            if not ctrl_cfg:
                return data

            state_dim = robot_cfg.get("state_dim", 3)
            action_min = robot_cfg.get("action_min", [0.0, -4.0])
            action_max = robot_cfg.get("action_max", [6.0, 4.0])
            action_dim = robot_cfg.get("action_dim", 2)
            collision_radius = env_cfg.get("collision_radius", 0.8)
            
            if isinstance(ctrl_cfg, dict):
                if "mppi" not in ctrl_cfg:
                    ctrl_cfg["mppi"] = {}
                ctrl_cfg["mppi"]["nx"] = state_dim
                ctrl_cfg["mppi"].setdefault("u_min", action_min)
                ctrl_cfg["mppi"].setdefault("u_max", action_max)
                ctrl_cfg["mppi"].setdefault("alpha_noise_sigma", 10.0)
                
                v_mid = (action_min[0] + action_max[0]) / 2.0
                u_init = [0.0] * action_dim
                u_init[0] = v_mid
                ctrl_cfg["mppi"].setdefault("u_init", u_init)
                
                if "safety" not in ctrl_cfg:
                    ctrl_cfg["safety"] = {}
                ctrl_cfg["safety"].setdefault("robot_radius", collision_radius)
        return data
