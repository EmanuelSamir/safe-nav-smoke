from typing import Any, Dict, List, Optional
from pydantic import Field, model_validator

from src.agents.schemas import AgentConfigType as AgentConfig
from src.utils.config_utils import StrictBaseModel
from src.env.schemas import EnvConfig
from src.env.simulator.schemas import PlaybackConfig, SensorConfigType as SensorConfig
from src.controllers.schemas import ControllerConfigType

class RunConfig(StrictBaseModel):
    episodes: int = 100
    steps: Optional[int] = None
    device: Optional[str] = None
    controllers: Optional[List[str]] = None
    output_dir: Optional[str] = None
    render: str = "none"
    test: bool = False

class BenchmarkConfig(StrictBaseModel):
    """
    Unified strict schema for the benchmark.
    Removes redundancy by defining env, agent, and simulator ONCE.
    Forces playback (no physics simulation allowed).
    """

    agent: AgentConfig
    env: EnvConfig
    sensor: SensorConfig
    playback: PlaybackConfig
    run: RunConfig = Field(default_factory=RunConfig)
    
    # Fully typed configuration imported from core controllers schema
    controllers: Dict[str, ControllerConfigType] = {}

    @model_validator(mode="before")
    @classmethod
    def inject_params(cls, data: Any) -> Any:
        if isinstance(data, dict):
            agent_cfg = data.get("agent", {})
            env_cfg = data.get("env", {})
            controllers = data.get("controllers", {})
            
            if not controllers:
                return data

            state_dim = agent_cfg.get("state_dim", 3)
            action_min = agent_cfg.get("action_min", [0.0, -4.0])
            action_max = agent_cfg.get("action_max", [6.0, 4.0])
            action_dim = agent_cfg.get("action_dim", 2)
            collision_radius = env_cfg.get("collision_radius", 0.8)
            
            for ctrl_name, ctrl_cfg in controllers.items():
                if isinstance(ctrl_cfg, dict):
                    if "mppi" in ctrl_cfg:
                        ctrl_cfg["mppi"]["nx"] = state_dim
                        ctrl_cfg["mppi"].setdefault("u_min", action_min)
                        ctrl_cfg["mppi"].setdefault("u_max", action_max)
                        ctrl_cfg["mppi"].setdefault("alpha_noise_sigma", 10.0)
                        
                        v_mid = (action_min[0] + action_max[0]) / 2.0
                        u_init = [0.0] * action_dim
                        u_init[0] = v_mid
                        ctrl_cfg["mppi"].setdefault("u_init", u_init)
                    
                    if "safety" in ctrl_cfg:
                        ctrl_cfg["safety"].setdefault("robot_radius", collision_radius)
        return data
