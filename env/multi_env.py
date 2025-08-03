"""
Multi-Environment Manager for I-GO-Explore Comparison
Supports both MPE Simple Spread and Partial Observation Predator-Prey environments
"""
import numpy as np
from typing import Dict, Any, Tuple, Optional

class EnvironmentManager:
    """Manages different environments for I-GO-Explore testing"""
    
    def __init__(self, env_type: str = "simple_spread"):
        """
        Initialize environment manager
        
        Args:
            env_type: "simple_spread" or "predator_prey"
        """
        self.env_type = env_type
        self.env = None
        self._setup_environment()
    
    def _setup_environment(self):
        """Setup the specified environment"""
        if self.env_type == "simple_spread":
            from env.mpe_env import make_env
            self.env = make_env()
            self.get_state_func = self._get_mpe_state
            self.set_state_func = self._set_mpe_state
            
        elif self.env_type == "predator_prey":
            from env.partial_obs_env import make_predator_prey_env
            self.env = make_predator_prey_env()
            self.get_state_func = self._get_predator_prey_state
            self.set_state_func = self._set_predator_prey_state
            
        else:
            raise ValueError(f"Unknown environment type: {self.env_type}")
    
    def reset(self):
        """Reset environment"""
        return self.env.reset()
    
    def step(self, actions):
        """Step environment"""
        return self.env.step(actions)
    
    def get_state(self):
        """Get environment state"""
        return self.get_state_func()
    
    def set_state(self, state):
        """Set environment state"""
        return self.set_state_func(state)
    
    def close(self):
        """Close environment"""
        return self.env.close()
    
    def action_space(self, agent):
        """Get action space"""
        return self.env.action_space(agent)
    
    def observation_space(self, agent):
        """Get observation space"""
        return self.env.observation_space(agent)
    
    @property
    def agents(self):
        """Get current agents"""
        return getattr(self.env, 'agents', [])
    
    @property
    def possible_agents(self):
        """Get possible agents"""
        return getattr(self.env, 'possible_agents', [])
    
    def _get_mpe_state(self):
        """Get state for MPE environment"""
        try:
            from env.mpe_env import get_state
            return get_state(self.env)
        except:
            # Fallback state representation
            return {
                'env_type': 'simple_spread',
                'step_count': getattr(self.env, 'step_count', 0)
            }
    
    def _set_mpe_state(self, state):
        """Set state for MPE environment"""
        try:
            from env.mpe_env import set_state
            set_state(self.env, state)
        except:
            pass  # Fallback: do nothing
    
    def _get_predator_prey_state(self):
        """Get state for predator-prey environment"""
        return self.env.get_state()
    
    def _set_predator_prey_state(self, state):
        """Set state for predator-prey environment"""
        return self.env.set_state(state)
    
    def get_environment_info(self):
        """Get information about the current environment"""
        info = {
            'env_type': self.env_type,
            'name': self._get_env_name(),
            'description': self._get_env_description(),
            'challenges': self._get_env_challenges(),
            'observation_type': self._get_observation_type(),
            'reward_structure': self._get_reward_structure()
        }
        return info
    
    def _get_env_name(self):
        """Get human-readable environment name"""
        if self.env_type == "simple_spread":
            return "Simple Spread (MPE)"
        elif self.env_type == "predator_prey":
            return "Predator-Prey (Partial Obs)"
        return "Unknown"
    
    def _get_env_description(self):
        """Get environment description"""
        if self.env_type == "simple_spread":
            return "Cooperative navigation task where agents must cover all landmarks"
        elif self.env_type == "predator_prey":
            return "Competitive pursuit task where predators hunt prey with limited visibility"
        return "Unknown environment"
    
    def _get_env_challenges(self):
        """Get list of environment challenges"""
        if self.env_type == "simple_spread":
            return [
                "Coordination between agents",
                "Avoiding collisions", 
                "Covering all landmarks efficiently",
                "Negative distance-based rewards"
            ]
        elif self.env_type == "predator_prey":
            return [
                "Partial observability",
                "Moving targets (prey)",
                "Sparse rewards (only on catch)",
                "Coordination for hunting",
                "Limited view range"
            ]
        return []
    
    def _get_observation_type(self):
        """Get observation type"""
        if self.env_type == "simple_spread":
            return "Full observability"
        elif self.env_type == "predator_prey":
            return "Partial observability (limited range)"
        return "Unknown"
    
    def _get_reward_structure(self):
        """Get reward structure description"""
        if self.env_type == "simple_spread":
            return "Dense negative rewards (distance to landmarks)"
        elif self.env_type == "predator_prey":
            return "Sparse positive rewards (prey capture) + small time penalty"
        return "Unknown"

# Factory functions for backward compatibility
def make_env(env_type: str = "simple_spread"):
    """Create environment manager"""
    return EnvironmentManager(env_type)

def get_state(env_manager):
    """Get state from environment manager"""
    return env_manager.get_state()

def set_state(env_manager, state):
    """Set state in environment manager"""
    return env_manager.set_state(state)
