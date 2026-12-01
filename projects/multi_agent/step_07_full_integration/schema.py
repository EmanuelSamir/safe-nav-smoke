from typing import Literal, Optional, Union, Any, Dict
import os

from pydantic import Field, model_validator

from src.utils.config_utils import StrictBaseModel
from src.env.schemas import EnvConfig
from src.agents.schemas import RobotConfig, DubinsConfig
from src.env.simulator.schemas import PlaybackConfig, GlobalSensorConfig
from src.controllers.schemas import MultiAgentCBFConfig, CBFSmokeConfig


class IntegrationConfig(StrictBaseModel):
    """Configuration schema for the full multi-agent simulation integration."""
    
    project_name: str = "multi_agent_experiment"
    sub_project_name: str = "integration"
    
    experiment_mode: Literal["persistent", "fno", "ignorant", "discrete_cbf"]
    
    # Core components
    env: EnvConfig = Field(default_factory=EnvConfig)
    robot: Union[DubinsConfig, RobotConfig] = Field(default_factory=DubinsConfig)
    sensor: GlobalSensorConfig = Field(default_factory=GlobalSensorConfig)
    simulator: PlaybackConfig
    
    # Controller (Always DualGuard CBF in this experiment)
    cbf: Optional[MultiAgentCBFConfig] = None
    discrete_cbf: Optional[CBFSmokeConfig] = None
    
    # Neural Predictor (FNO)
    fno_checkpoint: Optional[str] = None
    fno_config: Optional[str] = None
    fno_cvar_alpha: float = 0.9
    
    @model_validator(mode="before")
    @classmethod
    def inject_params(cls, data: Any) -> Any:
        """Inject parameters from environment and robot into controller configs to avoid redundancy."""
        if isinstance(data, dict):
            robot_cfg = data.get("robot", {})
            env_cfg = data.get("env", {})
            cbf_cfg = data.get("cbf", {})
            discrete_cbf_cfg = data.get("discrete_cbf", {})

            state_dim = robot_cfg.get("state_dim", 3)
            action_min = robot_cfg.get("action_min", [0.0, -4.0])
            action_max = robot_cfg.get("action_max", [6.0, 4.0])
            action_dim = robot_cfg.get("action_dim", 2)
            collision_radius = env_cfg.get("collision_radius", 0.8)

            if cbf_cfg and isinstance(cbf_cfg, dict):
                # MPPI params mapping
                if "mppi" in cbf_cfg:
                    cbf_cfg["mppi"]["nx"] = state_dim
                    cbf_cfg["mppi"].setdefault("u_min", action_min)
                    cbf_cfg["mppi"].setdefault("u_max", action_max)
                    cbf_cfg["mppi"].setdefault("alpha_noise_sigma", 10.0)
                    
                    v_mid = (action_min[0] + action_max[0]) / 2.0
                    u_init = [0.0] * action_dim
                    u_init[0] = v_mid
                    cbf_cfg["mppi"].setdefault("u_init", u_init)
                
                # Safety params mapping
                if "safety" in cbf_cfg:
                    cbf_cfg["safety"].setdefault("robot_radius", collision_radius)
                    
        return data

    @model_validator(mode="after")
    def validate_dependencies(self) -> "IntegrationConfig":
        """Asserts that all modes have their required parameters."""
        
        # 1. Controller Config Asserts
        if self.cbf is not None:
            assert self.cbf.mode == "dual-guard", "This integration expects cbf mode to be 'dual-guard'"
            
        # 2. FNO Mode Asserts
        if self.experiment_mode == "fno":
            assert self.fno_checkpoint is not None, "fno_checkpoint must be provided when experiment_mode='fno'"
            assert self.fno_config is not None, "fno_config must be provided when experiment_mode='fno'"
            
            # Use absolute paths if possible, or assume they are relative to project root
            assert os.path.exists(self.fno_checkpoint) or os.path.exists(os.path.join(os.getcwd(), self.fno_checkpoint)), \
                f"FNO checkpoint not found: {self.fno_checkpoint}"
            assert os.path.exists(self.fno_config) or os.path.exists(os.path.join(os.getcwd(), self.fno_config)), \
                f"FNO config not found: {self.fno_config}"
                
        # 3. Environment Asserts
        assert self.env.num_agents > 1, "This integration project expects multi-agent scenario (num_agents > 1)"
        assert self.sensor.sensor_type == "global", "Only global sensor is supported in this integration"
        assert self.env.save_transitions is True, "save_transitions should be True to extract metrics later"
        
        return self
