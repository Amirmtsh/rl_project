"""
Partially Observable Prey-Predator Environment
A challenging multi-agent environment where predators hunt prey with limited observation range.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional, Any
import pygame
import math

class PartialObsPredatorPreyEnv:
    """
    Partially Observable Predator-Prey Environment
    
    Environment Features:
    - 2 Predators (agents that try to catch prey)
    - 3 Prey (targets that try to avoid predators)
    - Limited observation range for all agents
    - Sparse rewards (only when prey is caught)
    - Continuous 2D world with boundaries
    """
    
    def __init__(self, 
                 world_size: float = 2.0,
                 n_predators: int = 2,
                 n_prey: int = 3,
                 observation_range: float = 0.4,
                 catch_radius: float = 0.1,
                 max_steps: int = 50,
                 render_mode: Optional[str] = None):
        
        self.world_size = world_size
        self.n_predators = n_predators
        self.n_prey = n_prey
        
        self.observation_range = observation_range
        self.catch_radius = catch_radius
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Agent properties
        self.predator_speed = 0.05
        self.prey_speed = 0.04
        
        # State tracking
        self.predator_positions = np.zeros((n_predators, 2))
        self.prey_positions = np.zeros((n_prey, 2))
        self.prey_alive = np.ones(n_prey, dtype=bool)
        self.step_count = 0
        
        # Agent names for PettingZoo compatibility
        self.possible_agents = [f"predator_{i}" for i in range(n_predators)]
        self.agents = self.possible_agents.copy()
        
        # Action and observation spaces
        self._setup_spaces()
        
        # Rendering
        self.screen = None
        self.clock = None
        
    def _setup_spaces(self):
        """Setup action and observation spaces"""
        # Action space: [dx, dy] movement
        self.action_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            for agent in self.possible_agents
        }
        
        # Observation space: partial observations within range
        # [own_x, own_y, relative_positions_of_visible_entities...]
        max_visible_entities = self.n_predators + self.n_prey - 1  # All others
        obs_dim = 2 + max_visible_entities * 3  # pos + (rel_x, rel_y, type) for each visible
        
        self.observation_spaces = {
            agent: spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            for agent in self.possible_agents
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset environment to initial state"""
        if seed is not None:
            np.random.seed(seed)
        
        # Reset state
        self.step_count = 0
        self.prey_alive = np.ones(self.n_prey, dtype=bool)
        self.agents = self.possible_agents.copy()
        
        # Random initial positions
        self.predator_positions = np.random.uniform(
            -self.world_size/2, self.world_size/2, (self.n_predators, 2)
        )
        self.prey_positions = np.random.uniform(
            -self.world_size/2, self.world_size/2, (self.n_prey, 2)
        )
        
        # Get initial observations
        observations = self._get_observations()
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos
    
    def step(self, actions: Dict[str, np.ndarray]):
        """Execute one step of the environment"""
        self.step_count += 1
        
        # Move predators based on actions
        for i, agent in enumerate(self.possible_agents):
            if agent in actions:
                action = np.clip(actions[agent], -1, 1)
                movement = action * self.predator_speed
                new_pos = self.predator_positions[i] + movement
                # Keep within bounds
                new_pos = np.clip(new_pos, -self.world_size/2, self.world_size/2)
                self.predator_positions[i] = new_pos
        
        # Move prey (simple avoidance behavior)
        self._move_prey()
        
        # Check for catches
        catches = self._check_catches()
        
        # Calculate rewards
        rewards = self._calculate_rewards(catches)
        
        # Check termination conditions
        terminations = self._get_terminations()
        truncations = self._get_truncations()
        
        # Get observations
        observations = self._get_observations()
        infos = {agent: {"catches": catches} for agent in self.agents}
        
        return observations, rewards, terminations, truncations, infos
    
    def _move_prey(self):
        """Move prey with simple avoidance behavior"""
        for i in range(self.n_prey):
            if not self.prey_alive[i]:
                continue
                
            # Find nearest predator
            distances = np.linalg.norm(
                self.predator_positions - self.prey_positions[i], axis=1
            )
            nearest_predator_idx = np.argmin(distances)
            nearest_distance = distances[nearest_predator_idx]
            
            # If predator is close, move away
            if nearest_distance < self.observation_range * 1.5:
                direction = self.prey_positions[i] - self.predator_positions[nearest_predator_idx]
                if np.linalg.norm(direction) > 1e-6:
                    direction = direction / np.linalg.norm(direction)
                    movement = direction * self.prey_speed
                else:
                    # Random movement if exactly on top
                    movement = np.random.uniform(-1, 1, 2) * self.prey_speed
            else:
                # Random movement
                movement = np.random.uniform(-1, 1, 2) * self.prey_speed * 0.5
            
            # Apply movement and keep within bounds
            new_pos = self.prey_positions[i] + movement
            new_pos = np.clip(new_pos, -self.world_size/2, self.world_size/2)
            self.prey_positions[i] = new_pos
    
    def _check_catches(self) -> int:
        """Check if any prey are caught and return number of catches"""
        catches = 0
        for i in range(self.n_prey):
            if not self.prey_alive[i]:
                continue
                
            # Check distance to all predators
            distances = np.linalg.norm(
                self.predator_positions - self.prey_positions[i], axis=1
            )
            
            if np.any(distances < self.catch_radius):
                self.prey_alive[i] = False
                catches += 1
                
        return catches
    
    def _calculate_rewards(self, catches: int) -> Dict[str, float]:
        """Calculate rewards for all agents"""
        rewards = {}
        
        for agent in self.agents:
            # Sparse reward: positive for catches, small negative for time
            reward = catches * 10.0 - 0.1  # Big reward for catch, small time penalty
            
            # Additional shaping: small negative reward for being far from prey
            agent_idx = int(agent.split('_')[1])
            min_prey_distance = float('inf')
            
            for j in range(self.n_prey):
                if self.prey_alive[j]:
                    distance = np.linalg.norm(
                        self.predator_positions[agent_idx] - self.prey_positions[j]
                    )
                    min_prey_distance = min(min_prey_distance, distance)
            
            if min_prey_distance != float('inf'):
                # Small negative reward proportional to distance to nearest prey
                distance_penalty = -min_prey_distance * 0.1
                reward += distance_penalty
            
            rewards[agent] = reward
            
        return rewards
    
    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Get partial observations for all agents"""
        observations = {}
        
        for i, agent in enumerate(self.agents):
            obs = self._get_agent_observation(i)
            observations[agent] = obs
            
        return observations
    
    def _get_agent_observation(self, agent_idx: int) -> np.ndarray:
        """Get observation for specific agent with limited view range"""
        agent_pos = self.predator_positions[agent_idx]
        
        # Start with agent's own position
        obs = [agent_pos[0], agent_pos[1]]
        
        # Find visible entities (other predators and prey)
        visible_entities = []
        
        # Check other predators
        for j in range(self.n_predators):
            if j != agent_idx:
                other_pos = self.predator_positions[j]
                distance = np.linalg.norm(other_pos - agent_pos)
                
                if distance <= self.observation_range:
                    rel_pos = other_pos - agent_pos
                    visible_entities.append([rel_pos[0], rel_pos[1], 1.0])  # type=1 for predator
        
        # Check prey
        for j in range(self.n_prey):
            if self.prey_alive[j]:
                prey_pos = self.prey_positions[j]
                distance = np.linalg.norm(prey_pos - agent_pos)
                
                if distance <= self.observation_range:
                    rel_pos = prey_pos - agent_pos
                    visible_entities.append([rel_pos[0], rel_pos[1], -1.0])  # type=-1 for prey
        
        # Pad or truncate to fixed size
        max_visible = self.n_predators + self.n_prey - 1
        while len(visible_entities) < max_visible:
            visible_entities.append([0.0, 0.0, 0.0])  # Padding
        
        visible_entities = visible_entities[:max_visible]  # Truncate if needed
        
        # Flatten and add to observation
        for entity in visible_entities:
            obs.extend(entity)
        
        return np.array(obs, dtype=np.float32)
    
    def _get_terminations(self) -> Dict[str, bool]:
        """Check if any agents should terminate"""
        # Episode terminates when all prey are caught
        all_caught = not np.any(self.prey_alive)
        return {agent: all_caught for agent in self.agents}
    
    def _get_truncations(self) -> Dict[str, bool]:
        """Check if episode should be truncated"""
        # Truncate after max steps
        max_steps_reached = self.step_count >= self.max_steps
        return {agent: max_steps_reached for agent in self.agents}
    
    def action_space(self, agent: str):
        """Get action space for agent"""
        return self.action_spaces[agent]
    
    def observation_space(self, agent: str):
        """Get observation space for agent"""
        return self.observation_spaces[agent]
    
    def render(self):
        """Render the environment"""
        if self.render_mode is None:
            return
            
        if self.render_mode == "human":
            return self._render_human()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()
    
    def _render_human(self):
        """Render for human viewing"""
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((800, 800))
            self.clock = pygame.time.Clock()
        
        # Clear screen
        self.screen.fill((255, 255, 255))
        
        # Convert world coordinates to screen coordinates
        def world_to_screen(pos):
            x = int((pos[0] + self.world_size/2) / self.world_size * 800)
            y = int((pos[1] + self.world_size/2) / self.world_size * 800)
            return (x, y)
        
        # Draw observation ranges (light circles)
        for i, pos in enumerate(self.predator_positions):
            screen_pos = world_to_screen(pos)
            radius = int(self.observation_range / self.world_size * 800)
            pygame.draw.circle(self.screen, (200, 200, 255), screen_pos, radius, 1)
        
        # Draw predators (red circles)
        for i, pos in enumerate(self.predator_positions):
            screen_pos = world_to_screen(pos)
            pygame.draw.circle(self.screen, (255, 0, 0), screen_pos, 15)
            # Label
            font = pygame.font.Font(None, 24)
            text = font.render(f"P{i}", True, (0, 0, 0))
            self.screen.blit(text, (screen_pos[0]-10, screen_pos[1]-30))
        
        # Draw prey (blue circles, only if alive)
        for i, pos in enumerate(self.prey_positions):
            if self.prey_alive[i]:
                screen_pos = world_to_screen(pos)
                pygame.draw.circle(self.screen, (0, 0, 255), screen_pos, 10)
                # Label
                font = pygame.font.Font(None, 20)
                text = font.render(f"p{i}", True, (0, 0, 0))
                self.screen.blit(text, (screen_pos[0]-8, screen_pos[1]-25))
        
        # Draw world boundaries
        pygame.draw.rect(self.screen, (0, 0, 0), (0, 0, 800, 800), 2)
        
        # Display step count and alive prey
        font = pygame.font.Font(None, 36)
        text = font.render(f"Step: {self.step_count}, Prey alive: {np.sum(self.prey_alive)}", True, (0, 0, 0))
        self.screen.blit(text, (10, 10))
        
        pygame.display.flip()
        self.clock.tick(60)
    
    def _render_rgb_array(self):
        """Render as RGB array"""
        self._render_human()
        return np.transpose(pygame.surfarray.array3d(self.screen), axes=(1, 0, 2))
    
    def close(self):
        """Close the environment"""
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None
    
    def get_state(self):
        """Get full environment state for archive storage"""
        return {
            'predator_positions': self.predator_positions.copy(),
            'prey_positions': self.prey_positions.copy(),
            'prey_alive': self.prey_alive.copy(),
            'step_count': self.step_count
        }
    
    def set_state(self, state):
        """Set environment state from archive"""
        self.predator_positions = state['predator_positions'].copy()
        self.prey_positions = state['prey_positions'].copy()
        self.prey_alive = state['prey_alive'].copy()
        self.step_count = state['step_count']

def make_predator_prey_env():
    """Factory function to create predator-prey environment"""
    return PartialObsPredatorPreyEnv()

# For compatibility with existing code
def get_state(env):
    """Get environment state"""
    return env.get_state()

def set_state(env, state):
    """Set environment state"""
    return env.set_state(state)
