import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

# === Network Definitions ===

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, final_activation=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.final_activation = final_activation

    def forward(self, x):
        out = self.net(x)
        return self.final_activation(out) if self.final_activation else out

# === MADDPG Agent ===
class MADDPGAgent:
    def __init__(self, obs_dim, act_dim, num_agents, agent_idx, lr=1e-3, gamma=0.95, tau=0.01):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_agents = num_agents
        self.agent_idx = agent_idx
        self.gamma = gamma
        self.tau = tau

        self.actor = MLP(obs_dim, act_dim, final_activation=None)  # No tanh for discrete actions
        self.critic = MLP(obs_dim * num_agents + act_dim * num_agents, 1)
        self.target_actor = MLP(obs_dim, act_dim, final_activation=None)  # No tanh for discrete actions
        self.target_critic = MLP(obs_dim * num_agents + act_dim * num_agents, 1)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        self._hard_update(self.target_actor, self.actor)
        self._hard_update(self.target_critic, self.critic)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def to(self, device):
        self.actor.to(device)
        self.critic.to(device)
        self.target_actor.to(device)
        self.target_critic.to(device)

    def act(self, obs, noise=0.1):
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        action_probs = self.actor(obs_tensor).detach().cpu().numpy()[0]
        
        # For discrete actions, use softmax to get probabilities
        action_probs = torch.softmax(torch.FloatTensor(action_probs), dim=0).numpy()
        
        # Add exploration noise and sample discrete action
        if noise > 0:
            # Add noise to action probabilities for exploration
            action_probs += noise * np.random.random(action_probs.shape)
            action_probs = np.exp(action_probs) / np.sum(np.exp(action_probs))  # Re-normalize
        
        # Sample discrete action from probabilities
        action = np.random.choice(len(action_probs), p=action_probs)
        return action

    def update(self, samples, agent_idx, agents):
        obs, actions, rewards, next_obs = samples

        obs_tensor = torch.FloatTensor(np.concatenate(obs, axis=1)).to(self.device)
        
        # Handle both discrete and continuous actions
        if isinstance(actions[0], np.ndarray) and len(actions[0].shape) > 1 and actions[0].shape[1] > 1:
            # Continuous actions - use directly
            actions_tensor = torch.FloatTensor(np.concatenate(actions, axis=1)).to(self.device)
        else:
            # Discrete actions - convert to one-hot vectors for critic
            actions_one_hot = []
            for i in range(self.num_agents):
                agent_actions = actions[i].squeeze()  # Remove extra dimensions
                if len(agent_actions.shape) == 0:  # scalar
                    agent_actions = np.array([agent_actions])
                one_hot = np.eye(self.act_dim)[agent_actions.astype(int)]
                actions_one_hot.append(one_hot)
            actions_tensor = torch.FloatTensor(np.concatenate(actions_one_hot, axis=1)).to(self.device)
        
        rewards_tensor = torch.FloatTensor(rewards[agent_idx]).to(self.device)
        next_obs_tensor = torch.FloatTensor(np.concatenate(next_obs, axis=1)).to(self.device)

        # Critic update
        next_actions = []
        for i in range(self.num_agents):
            next_obs_i = torch.FloatTensor(next_obs[i]).to(self.device)
            if isinstance(actions[0], np.ndarray) and len(actions[0].shape) > 1 and actions[0].shape[1] > 1:
                # Continuous actions - use actor output directly
                next_action = agents[i].target_actor(next_obs_i)
            else:
                # Discrete actions - use softmax probabilities
                next_action_probs = agents[i].target_actor(next_obs_i)
                next_action = torch.softmax(next_action_probs, dim=1)
            next_actions.append(next_action)
        next_actions_tensor = torch.cat(next_actions, dim=1)
        
        target_q = self.target_critic(torch.cat([next_obs_tensor, next_actions_tensor], dim=1)).squeeze()
        y = rewards_tensor + self.gamma * target_q.detach()

        current_q = self.critic(torch.cat([obs_tensor, actions_tensor], dim=1)).squeeze()
        critic_loss = nn.MSELoss()(current_q, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor update
        current_obs = torch.FloatTensor(obs[agent_idx]).to(self.device)
        if isinstance(actions[0], np.ndarray) and len(actions[0].shape) > 1 and actions[0].shape[1] > 1:
            # Continuous actions
            current_action = self.actor(current_obs)
        else:
            # Discrete actions
            current_action = torch.softmax(self.actor(current_obs), dim=1)
        
        all_actions = []
        for i in range(self.num_agents):
            if i == agent_idx:
                all_actions.append(current_action)
            else:
                if isinstance(actions[0], np.ndarray) and len(actions[0].shape) > 1 and actions[0].shape[1] > 1:
                    # Continuous actions - use directly
                    agent_actions_tensor = torch.FloatTensor(actions[i]).to(self.device)
                else:
                    # Discrete actions - convert to one-hot
                    agent_actions_squeezed = actions[i].squeeze()  # Remove extra dimensions
                    if len(agent_actions_squeezed.shape) == 0:  # scalar
                        agent_actions_squeezed = np.array([agent_actions_squeezed])
                    agent_actions_tensor = torch.FloatTensor(np.eye(self.act_dim)[agent_actions_squeezed.astype(int)]).to(self.device)
                all_actions.append(agent_actions_tensor)
        all_actions_tensor = torch.cat(all_actions, dim=1)
        
        actor_loss = -self.critic(torch.cat([obs_tensor, all_actions_tensor], dim=1)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update target networks
        self._soft_update(self.target_actor, self.actor)
        self._soft_update(self.target_critic, self.critic)

    def _soft_update(self, target, source):
        for t_param, s_param in zip(target.parameters(), source.parameters()):
            t_param.data.copy_(self.tau * s_param.data + (1.0 - self.tau) * t_param.data)

    def _hard_update(self, target, source):
        for t_param, s_param in zip(target.parameters(), source.parameters()):
            t_param.data.copy_(s_param.data)
