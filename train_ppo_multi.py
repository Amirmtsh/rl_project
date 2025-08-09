"""
Multi-Environment PPO + I-GO-Explore Training
Supports both Simple Spread and Predator-Prey environments
"""
import numpy as np
import torch
import random
import time
import json
import os
from env.multi_env import make_env, get_state, set_state
from agents.ppo import PPOAgent
from agents.icm import ICM
from explorer.archive import StateArchive

def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def run_ppo_igo_explore(env_type="simple_spread", save_results=True, experiment_name=None, enable_archive=True):
    """Run I-GO-Explore with PPO agents on specified environment"""
    
    if experiment_name is None:
        if enable_archive:
            experiment_name = f"ppo_igo_explore_{env_type}"
        else:
            experiment_name = f"ppo_baseline_{env_type}"
    
    # === Config ===
    EPISODES = 500 if env_type == "simple_spread" else 800  # More episodes for harder env
    MAX_STEPS = 25 if env_type == "simple_spread" else 50   # Longer episodes for predator-prey
    GAMMA = 0.99
    LR = 3e-4
    ALPHA = 0.2 if env_type == "simple_spread" else 0.3    # Higher intrinsic reward for sparse env
    ARCHIVE_PROB = 0.5
    POP_PROBABILITY = 0.3
    CURIOSITY_THRESHOLD = 0.1 if env_type == "simple_spread" else 0.05  # Lower threshold for sparse env
    ARCHIVE_TEMPERATURE = 0.5
    MAX_ARCHIVE_SIZE = 5000
    UPDATE_FREQ = 10  # Update every 10 episodes for proper rollout accumulation
    ROLLOUT_LENGTH = 256

    # === Environment Setup ===
    env = make_env(env_type)
    env_info = env.get_environment_info()
    
    print(f"🎯 Environment: {env_info['name']}")
    print(f"📝 Description: {env_info['description']}")
    print(f"👁️ Observation: {env_info['observation_type']}")
    print(f"🏆 Rewards: {env_info['reward_structure']}")
    print(f"⚡ Challenges: {', '.join(env_info['challenges'])}")
    print()
    
    obs_sample = env.reset()
    if isinstance(obs_sample, tuple):
        obs_sample = obs_sample[0]

    agent_names = list(obs_sample.keys())
    n_agents = len(agent_names)
    obs_dim = len(obs_sample[agent_names[0]])
    
    action_space = env.action_space(agent_names[0])
    if hasattr(action_space, 'shape') and action_space.shape:
        act_dim = action_space.shape[0]
        action_type = "continuous"
    elif hasattr(action_space, 'n'):
        act_dim = action_space.n
        action_type = "discrete"
    else:
        act_dim = 5
        action_type = "discrete"
    
    print(f"📊 PPO I-GO-Explore Setup:")
    print(f"  🤖 Agents: {agent_names}")
    print(f"  👁️ Observation dim: {obs_dim}")
    print(f"  🎮 Action dim: {act_dim} ({action_type})")
    print(f"  📈 Episodes: {EPISODES}")
    print(f"  ⏱️ Max steps: {MAX_STEPS}")
    print()
    
    # === Initialize Agents and Components ===
    agents = [PPOAgent(obs_dim, act_dim, i, action_type=action_type, lr=LR, gamma=GAMMA) for i in range(n_agents)]
    icms = [ICM(obs_dim, act_dim) for _ in range(n_agents)]
    archive = StateArchive(max_size=MAX_ARCHIVE_SIZE, pop_probability=POP_PROBABILITY)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for icm in icms:
        icm.to(device)

    # === Training Statistics ===
    algorithm_name = 'PPO + I-GO-Explore' if enable_archive else 'PPO + ICM Baseline'
    results = {
        'algorithm': algorithm_name,
        'environment': env_info,
        'config': {
            'episodes': EPISODES,
            'max_steps': MAX_STEPS,
            'alpha': ALPHA,
            'archive_prob': ARCHIVE_PROB if enable_archive else 0.0,
            'curiosity_threshold': CURIOSITY_THRESHOLD,
            'enable_archive': enable_archive
        },
        'episodes': [],
        'episode_rewards': [],
        'intrinsic_rewards': [],
        'archive_usage': [],
        'archive_size': [],
        'unique_cells': [],
        'archive_pops': [],
        'policy_losses': [],
        'value_losses': [],
        'training_time': 0,
        # New exploration tracking metrics
        'state_visitation_counts': [],  # Track how often we visit similar states
        'action_entropy': [],  # Track action diversity per episode
        'episode_lengths': [],  # Track how long episodes last
        'reward_variance': [],  # Track reward variance within episodes
        'exploration_bonus_triggered': [],  # Track when curiosity threshold is hit
        'unique_state_positions': [],  # Track unique positions visited (environment specific)
        'policy_entropy': [],  # Track policy entropy
        'value_predictions': [],  # Track value function predictions
    }
    
    start_time = time.time()
    archive_usage_count = 0
    archive_pop_count = 0
    step_count = 0
    total_steps = 0
    
    print(f"🚀 Starting PPO {'+ I-GO-Explore' if enable_archive else 'Baseline'} training on {env_info['name']}")
    print(f"💻 Device: {device}")
    print(f"📚 Archive: {'Enabled' if enable_archive else 'Disabled'}")
    print()

    for episode in range(EPISODES):
        # I-GO-Explore: Archive-based exploration (only if archive is enabled)
        use_archive = (enable_archive and
                       episode > 10 and 
                       random.random() < ARCHIVE_PROB and 
                       len(archive.buffer) > 0)
        
        if use_archive:
            archive_usage_count += 1
            obs = env.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
            
            # Use improved archive sampling with pop capability
            archived_state = archive.sample(temperature=ARCHIVE_TEMPERATURE, use_pop=True)
            if archived_state:
                archive_pop_count += 1
                try:
                    set_state(env, archived_state)
                    obs = env.reset()
                    if isinstance(obs, tuple):
                        obs = obs[0]
                except:
                    pass
        else:
            obs = env.reset()
            if isinstance(obs, tuple):
                obs = obs[0]

        episode_rewards = {agent: 0.0 for agent in agent_names}
        episode_intrinsic_rewards = {agent: 0.0 for agent in agent_names}
        episode_steps = 0
        
        # Exploration tracking for this episode
        episode_actions = []  # Track all actions taken
        episode_states = []   # Track all states visited  
        episode_values = []   # Track value predictions
        episode_entropies = [] # Track policy entropies
        unique_positions = set()  # Track unique positions visited
        exploration_bonus_count = 0  # Count curiosity threshold triggers

        # Reset rollouts for all agents
        for agent in agents:
            agent.reset_rollout()

        for step in range(MAX_STEPS):
            step_count += 1
            total_steps += 1
            episode_steps += 1
            
            # Get actions from all agents
            actions = {}
            log_probs = {}
            values = {}
            step_entropies = []
            
            for i, agent_name in enumerate(agent_names):
                if agent_name in obs:
                    action, log_prob, value = agents[i].act(obs[agent_name])
                    
                    # Calculate policy entropy for exploration tracking
                    try:
                        # Get policy distribution to calculate entropy
                        with torch.no_grad():
                            obs_tensor = torch.FloatTensor(obs[agent_name]).unsqueeze(0)
                            if action_type == "discrete":
                                logits = agents[i].actor(obs_tensor)
                                probs = torch.softmax(logits, dim=-1)
                                entropy = -(probs * torch.log(probs + 1e-8)).sum().item()
                            else:
                                # For continuous actions, get the action distribution
                                mean, log_std = agents[i].actor(obs_tensor)
                                std = torch.exp(log_std)
                                # Entropy for normal distribution: 0.5 * ln(2π * e * σ²)
                                entropy = 0.5 * torch.log(2 * np.pi * np.e * std * std).sum().item()
                            step_entropies.append(entropy)
                    except Exception as e:
                        # Fallback: use a simple measure of action randomness
                        if action_type == "discrete":
                            # For discrete, assume uniform distribution entropy as fallback
                            step_entropies.append(np.log(act_dim))
                        else:
                            # For continuous, use a default entropy value
                            step_entropies.append(1.0)
                    
                    # Ensure action has correct shape for continuous actions
                    if action_type == "continuous":
                        if isinstance(action, (int, float)):
                            action = np.array([action, 0.0])
                        elif isinstance(action, np.ndarray):
                            if action.shape == ():
                                action = np.array([action.item(), 0.0])
                            elif len(action) == 1:
                                action = np.array([action[0], 0.0])
                            elif len(action) < act_dim:
                                padded_action = np.zeros(act_dim)
                                padded_action[:len(action)] = action
                                action = padded_action
                        
                        if len(action) != act_dim:
                            action = np.zeros(act_dim)
                    
                    actions[agent_name] = action
                    log_probs[agent_name] = log_prob
                    values[agent_name] = value
                else:
                    actions[agent_name] = 0 if action_type == "discrete" else np.zeros(act_dim)
                    log_probs[agent_name] = 0
                    values[agent_name] = 0
                    step_entropies.append(0.0)
            
            # Track actions and states for exploration analysis
            episode_actions.append(list(actions.values()))
            episode_states.append([obs[agent] for agent in agent_names if agent in obs])
            episode_values.append(list(values.values()))
            episode_entropies.extend(step_entropies)
            
            # Track unique positions (extract from observations)
            try:
                if env_type == "simple_spread":
                    # For simple spread, agent positions are typically in the first 2-4 dimensions of observation
                    for agent in agent_names:
                        if agent in obs and len(obs[agent]) >= 2:
                            # Extract position (usually first 2 dimensions are x, y coordinates)
                            pos = tuple(np.round(obs[agent][:2], 1))  # Round to 1 decimal for discrete tracking
                            unique_positions.add(pos)
                elif env_type == "predator_prey":
                    # For predator-prey, positions are also in the first dimensions
                    for agent in agent_names:
                        if agent in obs and len(obs[agent]) >= 2:
                            # Extract position from observation
                            pos = tuple(np.round(obs[agent][:2], 1))
                            unique_positions.add(pos)
                else:
                    # Generic position tracking: use first 2 dimensions as position proxy
                    for agent in agent_names:
                        if agent in obs and len(obs[agent]) >= 2:
                            pos = tuple(np.round(obs[agent][:2], 1))
                            unique_positions.add(pos)
            except Exception as e:
                # If position extraction fails, use a hash of the full observation as a position proxy
                for agent in agent_names:
                    if agent in obs:
                        obs_hash = hash(tuple(np.round(obs[agent], 2)))
                        unique_positions.add(obs_hash)

            # Step environment
            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            
            # Calculate intrinsic rewards
            intrinsic_rewards = {}
            for i, agent_name in enumerate(agent_names):
                if agent_name in obs and agent_name in next_obs:
                    obs_tensor = torch.FloatTensor(obs[agent_name]).unsqueeze(0).to(device)
                    
                    if action_type == "discrete":
                        action_one_hot = np.eye(act_dim)[actions[agent_name]]
                        act_tensor = torch.FloatTensor(action_one_hot).unsqueeze(0).to(device)
                    else:
                        # Ensure action tensor has correct shape for continuous actions
                        action_array = np.array(actions[agent_name]) if not isinstance(actions[agent_name], np.ndarray) else actions[agent_name]
                        
                        # Ensure proper dimensionality
                        if action_array.shape == ():
                            action_array = np.array([action_array])
                        elif len(action_array.shape) == 0:
                            action_array = action_array.reshape(1)
                        
                        # Ensure correct length
                        if len(action_array) != act_dim:
                            padded_array = np.zeros(act_dim)
                            padded_array[:min(len(action_array), act_dim)] = action_array[:act_dim]
                            action_array = padded_array
                        
                        act_tensor = torch.FloatTensor(action_array).unsqueeze(0).to(device)
                    
                    next_obs_tensor = torch.FloatTensor(next_obs[agent_name]).unsqueeze(0).to(device)
                    
                    int_r = icms[i].intrinsic_reward(obs_tensor, act_tensor, next_obs_tensor).item()
                    intrinsic_rewards[agent_name] = int_r
                    episode_intrinsic_rewards[agent_name] += int_r
                    
                    # Update ICM
                    icms[i].update(obs_tensor, act_tensor, next_obs_tensor)
                else:
                    intrinsic_rewards[agent_name] = 0.0

            # Combine rewards and store transitions
            for i, agent_name in enumerate(agent_names):
                ext_r = rewards.get(agent_name, 0.0)
                int_r = intrinsic_rewards.get(agent_name, 0.0)
                
                # Environment-specific reward scaling
                if env_type == "simple_spread":
                    # Scale rewards for better PPO performance
                    total_r = (ext_r + 50) / 50 + ALPHA * int_r  # Normalize ext reward to [0,1] range
                else:
                    # Keep sparse rewards as-is for predator-prey
                    total_r = ext_r + ALPHA * int_r
                
                episode_rewards[agent_name] += ext_r
                
                # Store transition in PPO rollout
                done = terminations.get(agent_name, False) or truncations.get(agent_name, False)
                agents[i].store_transition(
                    obs[agent_name], actions[agent_name], log_probs[agent_name],
                    total_r, values[agent_name], done
                )

            # Add interesting states to archive (only if archive is enabled)
            avg_intrinsic_reward = np.mean(list(intrinsic_rewards.values()))
            if avg_intrinsic_reward > CURIOSITY_THRESHOLD:
                exploration_bonus_count += 1
                if enable_archive:
                    archive_score = avg_intrinsic_reward + episode_steps * 0.01
                    archive.add(get_state(env), archive_score, episode_steps)

            # Check if episode is done
            obs = next_obs
            if all(terminations.values()) or all(truncations.values()):
                break
        
        # Update agents every UPDATE_FREQ episodes (proper PPO rollout)
        if (episode + 1) % UPDATE_FREQ == 0:
            policy_losses = []
            value_losses = []
            for i, agent in enumerate(agents):
                # Use next observation for bootstrap if episode didn't terminate
                next_agent_obs = next_obs.get(agent_names[i]) if not (all(terminations.values()) or all(truncations.values())) else None
                update_info = agent.update(next_agent_obs)
                if update_info:
                    policy_losses.append(update_info.get('policy_loss', 0))
                    value_losses.append(update_info.get('value_loss', 0))
            
            if policy_losses:
                results['policy_losses'].append(np.mean(policy_losses))
                results['value_losses'].append(np.mean(value_losses))
        
        # Also update if we have accumulated enough total steps across all agents
        elif total_steps >= ROLLOUT_LENGTH and total_steps % ROLLOUT_LENGTH == 0:
            for i, agent in enumerate(agents):
                if len(agent.observations) > 0:  # Only update if agent has data
                    agent.update()
        
        # Record episode statistics
        episode_reward_list = [episode_rewards[agent] for agent in agent_names]
        episode_intrinsic_list = [episode_intrinsic_rewards[agent] for agent in agent_names]
        
        results['episodes'].append(episode)
        results['episode_rewards'].append(episode_reward_list)
        results['intrinsic_rewards'].append(episode_intrinsic_list)
        results['archive_usage'].append(1 if use_archive else 0)
        results['archive_pops'].append(archive_pop_count)
        
        archive_stats = archive.get_statistics()
        results['archive_size'].append(archive_stats['total_states'])
        results['unique_cells'].append(archive_stats['unique_cells'])
        
        # Record new exploration metrics
        results['episode_lengths'].append(episode_steps)
        results['exploration_bonus_triggered'].append(exploration_bonus_count)
        results['unique_state_positions'].append(len(unique_positions))
        
        # Calculate and record action entropy (diversity of actions taken)
        if episode_actions:
            # Flatten all actions and calculate diversity
            all_actions = np.array(episode_actions).flatten()
            if len(all_actions) > 0:
                if action_type == "discrete":
                    # For discrete actions, calculate entropy of action distribution
                    unique_actions, counts = np.unique(all_actions, return_counts=True)
                    action_probs = counts / counts.sum()
                    action_entropy = -(action_probs * np.log(action_probs + 1e-8)).sum()
                else:
                    # For continuous actions, calculate variance as diversity measure
                    action_entropy = np.var(all_actions)
                results['action_entropy'].append(action_entropy)
            else:
                results['action_entropy'].append(0.0)
        else:
            results['action_entropy'].append(0.0)
        
        # Calculate and record reward variance within episode
        if len(episode_reward_list) > 0:
            reward_variance = np.var(episode_reward_list)
            results['reward_variance'].append(reward_variance)
        else:
            results['reward_variance'].append(0.0)
        
        # Record policy entropy (average over episode)
        if episode_entropies:
            avg_policy_entropy = np.mean(episode_entropies)
            results['policy_entropy'].append(avg_policy_entropy)
        else:
            results['policy_entropy'].append(0.0)
        
        # Record value predictions (average over episode)
        if episode_values:
            flat_values = [v for sublist in episode_values for v in sublist if isinstance(v, (int, float))]
            if flat_values:
                avg_value = np.mean(flat_values)
                results['value_predictions'].append(avg_value)
            else:
                results['value_predictions'].append(0.0)
        else:
            results['value_predictions'].append(0.0)
        
        # Periodic reporting
        if episode % 20 == 0:
            recent_rewards = results['episode_rewards'][-20:] if len(results['episode_rewards']) >= 20 else results['episode_rewards']
            avg_reward = np.mean([np.mean(ep_rew) for ep_rew in recent_rewards])
            
            print(f"[Episode {episode}] {env_info['name']}")
            print(f"  🏆 Extrinsic Rewards: {np.round(episode_reward_list, 2)}")
            print(f"  🧠 Intrinsic Rewards: {np.round(episode_intrinsic_list, 2)}")
            print(f"  📊 Average Reward (last 20): {avg_reward:.2f}")
            print(f"  📚 Archive: {archive_stats['total_states']} states, {archive_stats['unique_cells']} cells")
            print(f"  🔄 Archive usage: {archive_usage_count}/{episode+1} episodes")
            print(f"  🗑️ Archive pops: {archive_pop_count} states removed")
            print(f"  📈 Total steps collected: {total_steps}")
            
            # Show exploration metrics
            recent_indices = max(0, len(results['episode_lengths']) - 20)
            recent_episode_lengths = results['episode_lengths'][recent_indices:]
            recent_action_entropy = results['action_entropy'][recent_indices:]
            recent_policy_entropy = results['policy_entropy'][recent_indices:]
            recent_unique_positions = results['unique_state_positions'][recent_indices:]
            recent_exploration_bonus = results['exploration_bonus_triggered'][recent_indices:]
            
            if recent_episode_lengths:
                print(f"  🎯 Exploration Metrics (last 20 episodes):")
                print(f"    Episode Length: {np.mean(recent_episode_lengths):.1f} ± {np.std(recent_episode_lengths):.1f}")
                print(f"    Action Diversity: {np.mean(recent_action_entropy):.3f} ± {np.std(recent_action_entropy):.3f}")
                print(f"    Policy Entropy: {np.mean(recent_policy_entropy):.3f} ± {np.std(recent_policy_entropy):.3f}")
                print(f"    Unique Positions: {np.mean(recent_unique_positions):.1f} ± {np.std(recent_unique_positions):.1f}")
                print(f"    Curiosity Triggers: {np.mean(recent_exploration_bonus):.1f}/episode")
                
                # Debug info for policy entropy
                if episode == 20:  # Show debug info on first report
                    print(f"    🐛 Debug - Last episode entropies: {episode_entropies[-5:] if episode_entropies else 'None'}")
                    print(f"    🐛 Debug - Action type: {action_type}, Act dim: {act_dim}")
            
            # Show PPO training stats if available
            if results['policy_losses']:
                recent_policy_loss = np.mean(results['policy_losses'][-5:])
                recent_value_loss = np.mean(results['value_losses'][-5:])
                print(f"  🧠 Policy Loss: {recent_policy_loss:.4f}, Value Loss: {recent_value_loss:.4f}")
            
            # Show rollout buffer status
            rollout_sizes = []
            for agent in agents:
                if hasattr(agent, 'observations'):
                    rollout_sizes.append(len(agent.observations))
                elif hasattr(agent, 'buffer') and hasattr(agent.buffer, '__len__'):
                    rollout_sizes.append(len(agent.buffer))
                else:
                    rollout_sizes.append(0)
            print(f"  💾 Agent rollout sizes: {rollout_sizes}")
            print(f"  📊 Total collected steps: {total_steps}")
            print(f"  🔄 Updates performed: {len(results['policy_losses'])}")
            print()
    
    env.close()
    
    # Record final statistics
    results['training_time'] = time.time() - start_time
    results['final_archive_stats'] = archive.get_statistics()
    
    # Save results
    if save_results:
        os.makedirs('results', exist_ok=True)
        timestamp = int(time.time())
        # Convert numpy types to native Python types for JSON serialization
        serializable_results = convert_numpy_types(results)
        with open(f'results/{experiment_name}_{timestamp}.json', 'w') as f:
            json.dump(serializable_results, f, indent=2)
    
    print(f"✅ PPO {'+ I-GO-Explore' if enable_archive else 'Baseline'} training completed in {results['training_time']:.2f} seconds")
    print(f"📊 Final archive: {results['final_archive_stats']}")
    print(f"🎯 Environment: {env_info['name']}")
    print()
    
    return results


def run_ppo_baseline(env_type="simple_spread", save_results=True, experiment_name=None):
    """Run PPO baseline (without I-GO-Explore archive) on specified environment"""
    return run_ppo_igo_explore(env_type, save_results, experiment_name, enable_archive=False)


if __name__ == "__main__":
    import sys
    env_type = sys.argv[1] if len(sys.argv) > 1 else "simple_spread"
    enable_archive = "--baseline" not in sys.argv
    results = run_ppo_igo_explore(env_type, enable_archive=enable_archive)
