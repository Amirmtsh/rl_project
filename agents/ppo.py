import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=128, action_type="discrete"):
        super().__init__()
        self.action_type = action_type
        self.act_dim = act_dim
        
        self.shared_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        if action_type == "continuous":
            # For continuous actions, output mean and log_std
            self.mean_head = nn.Linear(hidden_dim, act_dim)
            self.log_std_head = nn.Linear(hidden_dim, act_dim)
        else:
            # For discrete actions, output action probabilities
            self.action_head = nn.Linear(hidden_dim, act_dim)
    
    def forward(self, x):
        shared_features = self.shared_net(x)
        
        if self.action_type == "continuous":
            mean = self.mean_head(shared_features)
            log_std = self.log_std_head(shared_features)
            log_std = torch.clamp(log_std, -20, 2)  # Prevent extreme values
            return mean, log_std
        else:
            action_logits = self.action_head(shared_features)
            return F.softmax(action_logits, dim=-1)

class Critic(nn.Module):
    def __init__(self, obs_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.net(x)

class PPOAgent:
    def __init__(self, obs_dim, act_dim, agent_idx, action_type="discrete", lr=3e-4, gamma=0.99, 
                 epsilon=0.2, value_coef=0.5, entropy_coef=0.01, max_grad_norm=0.5, gae_lambda=0.95):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.agent_idx = agent_idx
        self.action_type = action_type
        self.gamma = gamma
        self.epsilon = epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.gae_lambda = gae_lambda
        
        # Networks
        self.actor = Actor(obs_dim, act_dim, action_type=action_type)
        self.critic = Critic(obs_dim)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        # Experience storage
        self.reset_rollout()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
    
    def to(self, device):
        self.actor.to(device)
        self.critic.to(device)
    
    def reset_rollout(self):
        """Reset the rollout buffer"""
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
    
    def act(self, obs, deterministic=False):
        """Select action using current policy"""
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if self.action_type == "continuous":
                mean, log_std = self.actor(obs_tensor)
                std = torch.exp(log_std)
                
                if deterministic:
                    action = mean
                else:
                    action_dist = torch.distributions.Normal(mean, std)
                    action = action_dist.sample()
                
                log_prob = action_dist.log_prob(action).sum(dim=-1)
                action_np = action.squeeze(0).cpu().numpy()
                
            else:
                action_probs = self.actor(obs_tensor)
                
                if deterministic:
                    action = torch.argmax(action_probs, dim=1)
                else:
                    action_dist = torch.distributions.Categorical(action_probs)
                    action = action_dist.sample()
                
                log_prob = torch.log(action_probs.squeeze(0)[action.item()])
                action_np = action.item()
            
            value = self.critic(obs_tensor)
        
        return action_np, log_prob.item(), value.item()
    
    def store_transition(self, obs, action, log_prob, reward, value, done):
        """Store transition in rollout buffer"""
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
    
    def compute_returns_and_advantages(self, next_value=0):
        """Compute returns and advantages using GAE"""
        returns = []
        advantages = []
        gae = 0
        
        # Convert to tensors
        values = self.values + [next_value]
        
        for step in reversed(range(len(self.rewards))):
            delta = self.rewards[step] + self.gamma * values[step + 1] * (1 - self.dones[step]) - values[step]
            gae = delta + self.gamma * self.gae_lambda * (1 - self.dones[step]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[step])
        
        return returns, advantages
    
    def update(self, next_obs=None, epochs=4, batch_size=64):
        """Update policy using PPO algorithm"""
        if len(self.observations) < 10:  # Need minimum data for stable updates
            return {}
        
        # Get final value for bootstrap
        if next_obs is not None:
            next_obs_tensor = torch.FloatTensor(next_obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                next_value = self.critic(next_obs_tensor).item()
        else:
            next_value = 0
        
        # Compute returns and advantages
        returns, advantages = self.compute_returns_and_advantages(next_value)
        
        # Convert to tensors
        obs_tensor = torch.FloatTensor(self.observations).to(self.device)
        if self.action_type == "continuous":
            actions_tensor = torch.FloatTensor(self.actions).to(self.device)
        else:
            actions_tensor = torch.LongTensor(self.actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(self.log_probs).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        
        # Normalize advantages
        if advantages_tensor.std() > 1e-8:
            advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)
        
        # PPO update with mini-batches
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0
        
        dataset_size = len(self.observations)
        indices = np.arange(dataset_size)
        
        for epoch in range(epochs):
            np.random.shuffle(indices)
            
            for start in range(0, dataset_size, batch_size):
                end = min(start + batch_size, dataset_size)
                batch_indices = indices[start:end]
                
                # Get batch data
                batch_obs = obs_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                # Forward pass
                if self.action_type == "continuous":
                    mean, log_std = self.actor(batch_obs)
                    std = torch.exp(log_std)
                    action_dist = torch.distributions.Normal(mean, std)
                    new_log_probs = action_dist.log_prob(batch_actions).sum(dim=-1)
                    entropy = action_dist.entropy().sum(dim=-1).mean()
                else:
                    action_probs = self.actor(batch_obs)
                    action_dist = torch.distributions.Categorical(action_probs)
                    new_log_probs = action_dist.log_prob(batch_actions)
                    entropy = action_dist.entropy().mean()
                
                values = self.critic(batch_obs).squeeze()
                
                # Compute ratio
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # Compute surrogate losses
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(values, batch_returns)
                
                # Total loss
                total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Update networks
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                
                total_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy.item()
        
        # Reset rollout buffer
        self.reset_rollout()
        
        num_updates = epochs * max(1, dataset_size // batch_size)
        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy_loss / num_updates
        }
