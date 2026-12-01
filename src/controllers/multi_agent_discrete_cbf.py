import logging
from typing import Dict, Any

import numpy as np
import torch

from src.controllers.cbf_smoke import CBFSmokeController
from src.controllers.schemas import CBFSmokeConfig
from src.env.smoke_env import EnvConfig
from src.agents.schemas import RobotConfig

logger = logging.getLogger(__name__)

class MultiAgentDiscreteCBFController:
    """
    A multi-agent wrapper for the discrete CBF controller.
    It manages multiple independent CBFSmokeControllers (one per agent).
    To handle inter-agent collision avoidance within the single-constraint QP architecture,
    it dynamically burns the positions of other agents into each agent's static smoke map 
    as circular obstacles before computing the safe action.
    """
    
    def __init__(
        self,
        config: CBFSmokeConfig,
        env_config: EnvConfig,
        robot_config: RobotConfig,
        num_agents: int = 6,
    ):
        self.num_agents = num_agents
        self.config = config
        self.env_config = env_config
        self.robot_config = robot_config
        
        # We need a goal for each agent, initialized to None here, set via set_goals later
        self.controllers: Dict[str, CBFSmokeController] = {}
        for i in range(self.num_agents):
            agent_key = f"agent_{i}"
            # Initialize with dummy goal, it will be updated
            self.controllers[agent_key] = CBFSmokeController(
                config=self.config,
                env_config=self.env_config,
                robot_config=self.robot_config,
                goal=np.array([0.0, 0.0]),
                num_agents=1  # CBFSmokeController insists on num_agents=1
            )
            
    def set_goals(self, goals: Dict[str, np.ndarray]):
        """Sets the individual goals for each agent."""
        for agent_key, goal in goals.items():
            if agent_key in self.controllers:
                self.controllers[agent_key].goal = np.asarray(goal)
                
    def get_commands(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Computes safe commands for all agents.
        Args:
            obs: Observation dict from SmokeEnv.
        Returns:
            Dict mapping agent keys to safe action numpy arrays [v, w].
        """
        commands = {}
        
        # 1. Extract agent states
        agent_states = {}
        for agent_key, agent_obs in obs.items():
            loc = agent_obs["location"]
            angle = float(np.ravel(agent_obs["angle"])[0])
            agent_states[agent_key] = np.array([loc[0], loc[1], angle])
            
        # 2. Iterate and solve for each active agent
        for agent_key, state in agent_states.items():
            agent_obs = obs[agent_key]
            smoke_density = agent_obs["smoke_density"]
            smoke_positions = agent_obs["smoke_density_location"]
            
            if torch.is_tensor(smoke_density):
                smoke_density = smoke_density.detach().cpu().numpy()
            else:
                smoke_density = np.asarray(smoke_density)
                
            if torch.is_tensor(smoke_positions):
                smoke_positions = smoke_positions.detach().cpu().numpy()
            else:
                smoke_positions = np.asarray(smoke_positions)
                
            # Create a localized copy of the smoke map for this specific agent
            augmented_smoke = smoke_density.copy().flatten()
            
            # 3. Burn other agents into the map as static obstacles
            # We inflate by 2 * collision_radius to account for both agents' physical sizes
            safety_radius = 2.0 * self.env_config.collision_radius
            high_smoke_val = self.config.smoke_threshold + 5.0  # Assuredly an obstacle
            
            for other_key, other_state in agent_states.items():
                if other_key == agent_key:
                    continue
                    
                other_pos = other_state[:2]
                # Compute distance from all grid cells to the other agent
                dists = np.linalg.norm(smoke_positions - other_pos, axis=1)
                
                # Mask cells inside the safety radius
                mask = dists < safety_radius
                augmented_smoke[mask] = high_smoke_val
                
            # 4. Update the fast marching distance field with the augmented map
            controller = self.controllers[agent_key]
            controller.update_h_discrete(augmented_smoke, smoke_positions, state)
            
            # 5. Compute the safe command for this agent
            cmd = controller.get_command(state)
            commands[agent_key] = cmd
            
        return commands
