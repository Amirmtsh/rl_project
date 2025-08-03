import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ICM(nn.Module):
    def __init__(self, obs_dim, act_dim, feature_dim=64, lr=1e-3, beta=0.5):
        super().__init__()
        self.feature_dim = feature_dim
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.beta = beta  # Weight for forward vs inverse loss
        
        # Feature encoder - maps observations to feature space
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
        # Forward model: predicts next state features from current features and action
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + act_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
        # Inverse model: predicts action from current and next state features
        self.inverse_model = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim)
        )
        
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()  # For discrete actions
        
        # Track prediction errors for normalization
        self.prediction_errors = []
        self.max_errors = 1000  # Keep last N errors for normalization
        
    def forward(self, obs, act, next_obs):
        # Encode observations
        feat = self.encoder(obs)
        next_feat = self.encoder(next_obs)
        
        # Forward model prediction
        pred_next_feat = self.forward_model(torch.cat([feat, act], dim=1))
        
        # Inverse model prediction
        pred_act = self.inverse_model(torch.cat([feat, next_feat], dim=1))
        
        return feat, next_feat, pred_next_feat, pred_act
    
    def intrinsic_reward(self, obs, act, next_obs):
        """Calculate intrinsic reward based on prediction error"""
        with torch.no_grad():
            feat = self.encoder(obs)
            next_feat = self.encoder(next_obs)
            pred_next_feat = self.forward_model(torch.cat([feat, act], dim=1))
            
            # Prediction error as intrinsic reward
            raw_error = ((pred_next_feat - next_feat) ** 2).sum(dim=1)
            
            # Normalize intrinsic rewards
            if len(self.prediction_errors) > 10:
                # Use running statistics for normalization
                mean_error = np.mean(self.prediction_errors[-100:])
                std_error = np.std(self.prediction_errors[-100:]) + 1e-8
                normalized_error = (raw_error.cpu().numpy() - mean_error) / std_error
                reward = np.clip(normalized_error, 0, 5)  # Clip to reasonable range
            else:
                reward = raw_error.cpu().numpy()
            
            # Store error for future normalization
            self.prediction_errors.extend(raw_error.cpu().numpy().tolist())
            if len(self.prediction_errors) > self.max_errors:
                self.prediction_errors = self.prediction_errors[-self.max_errors:]
                
            return torch.FloatTensor(reward).to(obs.device)
    
    def update(self, obs, act, next_obs):
        """Update ICM parameters"""
        feat, next_feat, pred_next_feat, pred_act = self.forward(obs, act, next_obs)
        
        # Forward model loss (prediction error)
        forward_loss = self.mse_loss(pred_next_feat, next_feat.detach())
        
        # Inverse model loss
        if act.dim() > 1 and act.shape[1] > 1:
            # One-hot encoded actions - convert back to class indices
            act_targets = torch.argmax(act, dim=1)
            inverse_loss = self.ce_loss(pred_act, act_targets)
        else:
            # Already class indices
            act_targets = act.long().squeeze()
            inverse_loss = self.ce_loss(pred_act, act_targets)
        
        # Combined loss with weighting
        total_loss = self.beta * forward_loss + (1 - self.beta) * inverse_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)  # Gradient clipping
        self.optimizer.step()
        
        return forward_loss.item(), inverse_loss.item()
    
    def get_state_novelty(self, obs):
        """Get state novelty score for exploration"""
        with torch.no_grad():
            feat = self.encoder(obs)
            # Use feature magnitude as novelty proxy
            novelty = torch.norm(feat, dim=1)
            return novelty
