"""Pydantic Structured Config schemas for all multi-agent controllers.

Each dataclass is registered and validated automatically by Pydantic.
Fields without a default are required.
"""

from typing import List, Literal, Union
from typing_extensions import Annotated
from pydantic import Field

from src.controllers.base.schemas import (
    AbsoluteHJSolverConfig,
    MPPIConfig,
    RelativeHJSolverConfig,
)
from src.utils.config_utils import StrictBaseModel


class SharedSafetyConfig(StrictBaseModel):
    """Safety contract shared across all controllers in an experiment.

    Making this a separate node ensures d_safe, r_sense, and neighbor_mode
    are set once per experiment, not independently per controller.
    """

    robot_radius: float = 0.4
    safe_margin: float = 0.2
    r_sense: float = 8.0
    neighbor_mode: Literal["nearest", "all"] = "nearest"


SafetyMode = Literal["filter", "dual-guard", "online_dual-guard", "penalty", "online_filter", "online_penalty"]


class BaseMultiAgentConfig(StrictBaseModel):
    """Base configuration for multi-agent controllers."""

    safety: SharedSafetyConfig = Field(default_factory=SharedSafetyConfig)
    mppi: MPPIConfig
    mode: SafetyMode = "filter"
    dt: float = 0.1


class NominalControllerConfig(BaseMultiAgentConfig):
    """Configuration for the nominal MPPI controller."""
    type: Literal["nominal"] = "nominal"


class CBFSmokeConfig(StrictBaseModel):
    """Full configuration for the single-agent CBF smoke controller (CBFSmokeController)."""

    smoke_threshold: float = 0.75
    k1: float = 5.0
    k2: float = 5.0
    rho: float = 5.0
    discrete_epsilon: float = 0.5
    gamma: float = 1.0
    R_diag: List[float] = [1.0, 1.0]


class MultiAgentCBFConfig(BaseMultiAgentConfig):
    """Full configuration for ``MultiAgentCBFController``."""
    type: Literal["cbf"] = "cbf"
    k1: float = 1.5
    k2: float = 1.5
    rho: float = 5.0
    conservative_bound: bool = True


class MultiAgentHJConfig(BaseMultiAgentConfig):
    """Full configuration for ``MultiAgentHJController``."""
    type: Literal["hj"] = "hj"
    solver: Union[AbsoluteHJSolverConfig, RelativeHJSolverConfig] = Field(discriminator="mode")
    action_min: List[float] = [0.0, -4.0]
    action_max: List[float] = [6.0, 4.0]
    control_type: Literal["smooth", "bang_bang"] = "smooth"

ControllerConfigType = Annotated[
    Union[NominalControllerConfig, MultiAgentCBFConfig, MultiAgentHJConfig], 
    Field(discriminator="type")
]
