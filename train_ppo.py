import numpy as np
import torch
import random
from env.mpe_env import make_env, get_state, set_state
from agents.ppo import PPOAgent
from agents.icm import ICM
from explorer.archive import StateArchive
import time
import json
import os

# === Config ===
EPISODES = 500
MAX_STEPS = 25
GAMMA = 0.99
LR = 3e-4
ALPHA = 0.2  # Intrinsic reward scaling (increased for better exploration)
ARCHIVE_PROB = 0.5          # 50% chance to use archive
POP_PROBABILITY = 0.3       # 30% chance to pop when sampling
CURIOSITY_THRESHOLD = 0.1
ARCHIVE_TEMPERATURE = 0.5   # Medium temperature for sampling
MAX_ARCHIVE_SIZE = 5000     # Reasonable size for memory
UPDATE_FREQ = 10  # Update every 10 episodes for proper rollout accumulation
ROLLOUT_LENGTH = 256  # Larger rollout for better PPO performance

def run_ppo_igo_explore(save_results=True, experiment_name="ppo_igo_explore"):
    """Run I-GO-Explore with PPO agents"""
    
    # === Environment Setup ===
    env = make_env()
    obs_sample = env.reset()
    
    if isinstance(obs_sample, tuple):
        obs_sample = obs_sample[0]
    
    agent_names = list(obs_sample.keys())
    n_agents = len(agent_names)
    obs_dim = len(obs_sample[agent_names[0]])
    
    action_space = env.action_space(agent_names[0])
    act_dim = action_space.n
    
    print(f"PPO I-GO-Explore Setup:")
    print(f"  Agents: {n_agents}")
    print(f"  Observation dim: {obs_dim}")
    print(f"  Action dim: {act_dim}")
    
    # === Initialize Agents and Components ===
    agents = [PPOAgent(obs_dim, act_dim, i, lr=LR, gamma=GAMMA) for i in range(n_agents)]
    icms = [ICM(obs_dim, act_dim) for _ in range(n_agents)]
    archive = StateArchive(max_size=MAX_ARCHIVE_SIZE, pop_probability=POP_PROBABILITY)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for icm in icms:
        icm.to(device)
    
    # === Training Statistics ===
    results = {
        'algorithm': 'PPO + I-GO-Explore',
        'episodes': [],
        'episode_rewards': [],
        'intrinsic_rewards': [],
        'archive_usage': [],
        'archive_size': [],
        'unique_cells': [],
        'archive_pops': [],  # Track when states are popped from archive
        'policy_losses': [],
        'value_losses': [],
        'training_time': 0
    }
    
    start_time = time.time()
    archive_usage_count = 0
    archive_pop_count = 0  # Track archive pops
    step_count = 0
    total_steps = 0  # Track total steps across all episodes
    
    print("Starting PPO I-GO-Explore training...")
    
    for episode in range(EPISODES):
        # I-GO-Explore: Archive-based exploration
        use_archive = (episode > 10 and 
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
                archive_pop_count += 1  # Count successful archive usage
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
            
            for i, agent_name in enumerate(agent_names):
                if agent_name in obs:
                    action, log_prob, value = agents[i].act(obs[agent_name])
                    actions[agent_name] = action
                    log_probs[agent_name] = log_prob
                    values[agent_name] = value
                else:
                    actions[agent_name] = 0
                    log_probs[agent_name] = 0
                    values[agent_name] = 0
            
            # Step environment
            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            
            # Calculate intrinsic rewards
            intrinsic_rewards = {}
            for i, agent_name in enumerate(agent_names):
                if agent_name in obs and agent_name in next_obs:
                    obs_tensor = torch.FloatTensor(obs[agent_name]).unsqueeze(0).to(device)
                    action_one_hot = np.eye(act_dim)[actions[agent_name]]
                    act_tensor = torch.FloatTensor(action_one_hot).unsqueeze(0).to(device)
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
                # Scale rewards for better PPO performance
                total_r = (ext_r + 50) / 50 + ALPHA * int_r  # Normalize ext reward to [0,1] range
                
                episode_rewards[agent_name] += ext_r
                
                # Store transition in PPO rollout
                done = terminations.get(agent_name, False) or truncations.get(agent_name, False)
                agents[i].store_transition(
                    obs[agent_name], actions[agent_name], log_probs[agent_name],
                    total_r, values[agent_name], done
                )
            
            # Add interesting states to archive
            avg_intrinsic_reward = np.mean(list(intrinsic_rewards.values()))
            if avg_intrinsic_reward > CURIOSITY_THRESHOLD:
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
        
        # Also update at episode end if we have sufficient data
        elif total_steps >= ROLLOUT_LENGTH:
            for i, agent in enumerate(agents):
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
        
        # Periodic reporting
        if episode % 20 == 0:
            recent_rewards = results['episode_rewards'][-20:] if len(results['episode_rewards']) >= 20 else results['episode_rewards']
            avg_reward = np.mean([np.mean(ep_rew) for ep_rew in recent_rewards])
            
            print(f"[Episode {episode}]")
            print(f"  Extrinsic Rewards: {np.round(episode_reward_list, 2)}")
            print(f"  Intrinsic Rewards: {np.round(episode_intrinsic_list, 2)}")
            print(f"  Average Reward (last 20): {avg_reward:.2f}")
            print(f"  Archive: {archive_stats['total_states']} states, {archive_stats['unique_cells']} cells")
            print(f"  Archive usage: {archive_usage_count}/{episode+1} episodes")
            print(f"  Archive pops: {archive_pop_count} states removed")
            print(f"  Total steps collected: {total_steps}")
            
            # Show PPO training stats if available
            if results['policy_losses']:
                recent_policy_loss = np.mean(results['policy_losses'][-5:])
                recent_value_loss = np.mean(results['value_losses'][-5:])
                print(f"  Policy Loss: {recent_policy_loss:.4f}, Value Loss: {recent_value_loss:.4f}")
            
            # Show rollout buffer status
            rollout_sizes = [len(agent.observations) for agent in agents]
            print(f"  Agent rollout sizes: {rollout_sizes}")
    
    env.close()
    
    # Record final statistics
    results['training_time'] = time.time() - start_time
    results['final_archive_stats'] = archive.get_statistics()
    
    # Save results
    if save_results:
        os.makedirs('results', exist_ok=True)
        with open(f'results/{experiment_name}_{int(time.time())}.json', 'w') as f:
            json.dump(results, f, indent=2)
    
    print(f"PPO I-GO-Explore training completed in {results['training_time']:.2f} seconds")
    print(f"Final archive: {results['final_archive_stats']}")
    
    return results

if __name__ == "__main__":
    results = run_ppo_igo_explore()
