"""
Multi-Environment MADDPG + I-GO-Explore Training
Supports both Simple Spread and Predator-Prey environments
"""
import numpy as np
import torch
import random
import time
import json
import os
from env.multi_env import make_env, get_state, set_state
from agents.maddpg import MADDPGAgent
from agents.icm import ICM
from explorer.archive import StateArchive
from utils import ReplayBuffer

def run_maddpg_igo_explore(env_type="simple_spread", save_results=True, experiment_name=None):
    """Run I-GO-Explore with MADDPG agents on specified environment"""
    
    if experiment_name is None:
        experiment_name = f"maddpg_igo_explore_{env_type}"
    
    # === Config ===
    EPISODES = 500 if env_type == "simple_spread" else 800  # More episodes for harder env
    MAX_STEPS = 25 if env_type == "simple_spread" else 50   # Longer episodes for predator-prey
    BATCH_SIZE = 256
    GAMMA = 0.95
    TAU = 0.01
    LR = 1e-3
    ALPHA = 0.1 if env_type == "simple_spread" else 0.2    # Higher intrinsic reward for sparse env
    ARCHIVE_PROB = 0.5
    POP_PROBABILITY = 0.3
    CURIOSITY_THRESHOLD = 0.1 if env_type == "simple_spread" else 0.05  # Lower threshold for sparse env
    ARCHIVE_TEMPERATURE = 0.5
    MAX_ARCHIVE_SIZE = 5000
    UPDATE_FREQ = 4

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

    if isinstance(obs_sample, dict):
        agent_names = list(obs_sample.keys())
    else:
        agent_names = list(env.possible_agents)
        if not agent_names:
            agent_names = list(env.agents) if hasattr(env, 'agents') else ['agent_0', 'agent_1']

    n_agents = len(agent_names)
    print(f"🤖 Agents: {agent_names}")

    if n_agents == 0:
        raise ValueError("No agents found in environment!")

    if isinstance(obs_sample, dict) and agent_names[0] in obs_sample:
        obs_dim = len(obs_sample[agent_names[0]])
    else:
        obs_space = env.observation_space(agent_names[0])
        obs_dim = obs_space.shape[0] if hasattr(obs_space, 'shape') else obs_space.n

    try:
        action_space = env.action_space(agent_names[0])
        print(f"🎮 Action space: {action_space}")
        
        if hasattr(action_space, 'shape') and action_space.shape:
            act_dim = action_space.shape[0]
            action_type = "continuous"
        elif hasattr(action_space, 'n'):
            act_dim = action_space.n
            action_type = "discrete"
        else:
            act_dim = 5
            action_type = "discrete"
            print(f"⚠️ Unknown action space, using default act_dim={act_dim}")
    except Exception as e:
        print(f"❌ Error accessing action space: {e}")
        act_dim = 5
        action_type = "discrete"

    print(f"📊 Setup Summary:")
    print(f"  🔢 Agents: {n_agents}")
    print(f"  👁️ Observation dim: {obs_dim}")
    print(f"  🎮 Action dim: {act_dim} ({action_type})")
    print(f"  📈 Episodes: {EPISODES}")
    print(f"  ⏱️ Max steps: {MAX_STEPS}")
    print()

    # === Initialize Components ===
    agents = [MADDPGAgent(obs_dim, act_dim, n_agents, i, gamma=GAMMA, tau=TAU, lr=LR) for i in range(n_agents)]
    icms = [ICM(obs_dim, act_dim) for _ in range(n_agents)]
    buffer = ReplayBuffer()
    archive = StateArchive(max_size=MAX_ARCHIVE_SIZE, pop_probability=POP_PROBABILITY)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for icm in icms:
        icm.to(device)

    print(f"🚀 Starting MADDPG I-GO-Explore training on {env_info['name']}")
    print(f"💻 Device: {device}")
    print()

    # === Training Statistics ===
    results = {
        'algorithm': 'MADDPG + I-GO-Explore',
        'environment': env_info,
        'config': {
            'episodes': EPISODES,
            'max_steps': MAX_STEPS,
            'alpha': ALPHA,
            'archive_prob': ARCHIVE_PROB,
            'curiosity_threshold': CURIOSITY_THRESHOLD
        },
        'episodes': [],
        'episode_rewards': [],
        'intrinsic_rewards': [],
        'archive_usage': [],
        'archive_size': [],
        'unique_cells': [],
        'archive_pops': [],
        'buffer_size': [],
        'training_time': 0
    }
    
    start_time = time.time()
    archive_usage_count = 0
    archive_pop_count = 0
    step_count = 0

    for episode in range(EPISODES):
        # I-GO-Explore: Two phases alternation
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
                archive_pop_count += 1
                try:
                    set_state(env, archived_state)
                    obs = env.reset()
                    if isinstance(obs, tuple):
                        obs = obs[0]
                except Exception as e:
                    pass  # Fallback to normal reset
        else:
            obs = env.reset()
            if isinstance(obs, tuple):
                obs = obs[0]

        episode_rewards = {agent: 0.0 for agent in agent_names}
        episode_intrinsic_rewards = {agent: 0.0 for agent in agent_names}
        episode_steps = 0

        for step in range(MAX_STEPS):
            step_count += 1
            episode_steps += 1
            
            # Get actions with exploration noise
            actions = {}
            exploration_noise = max(0.1, 1.0 - episode / (EPISODES * 0.5))
            
            for i, agent in enumerate(agent_names):
                if agent in obs:
                    if action_type == "discrete":
                        actions[agent] = agents[i].act(obs[agent], noise=exploration_noise)
                    else:
                        # For continuous actions, ensure we get the right dimensionality
                        action = agents[i].act(obs[agent], noise=exploration_noise)
                        # Debug: check action from agent
                        if episode == 0 and step == 0 and i == 0:
                            print(f"🔍 Raw action from agent {i}: {action}, type: {type(action)}")
                        
                        # Ensure action has correct shape
                        if isinstance(action, (int, float)):
                            # If scalar, convert to appropriate vector
                            action = np.array([action, 0.0])  # Pad with zero for missing dimension
                        elif isinstance(action, np.ndarray):
                            if action.shape == ():
                                action = np.array([action.item(), 0.0])
                            elif len(action) == 1:
                                action = np.array([action[0], 0.0])  # Pad with zero
                            elif len(action) < act_dim:
                                # Pad with zeros to match expected dimension
                                padded_action = np.zeros(act_dim)
                                padded_action[:len(action)] = action
                                action = padded_action
                        
                        # Final validation
                        if len(action) != act_dim:
                            print(f"⚠️ Action dimension mismatch for {agent}: got {len(action)}, expected {act_dim}")
                            action = np.zeros(act_dim)  # Fallback
                            
                        actions[agent] = action
                else:
                    actions[agent] = 0 if action_type == "discrete" else np.zeros(act_dim)

            # Step environment
            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            
            # Calculate intrinsic rewards and update ICM
            intrinsic_rewards = {}
            
            for i, agent in enumerate(agent_names):
                if agent in obs and agent in next_obs:
                    obs_tensor = torch.FloatTensor(obs[agent]).unsqueeze(0).to(device)
                    
                    if action_type == "discrete":
                        action_one_hot = np.eye(act_dim)[actions[agent]]
                        act_tensor = torch.FloatTensor(action_one_hot).unsqueeze(0).to(device)
                    else:
                        # Ensure action tensor has correct shape for continuous actions
                        action_array = np.array(actions[agent]) if not isinstance(actions[agent], np.ndarray) else actions[agent]
                        
                        # Ensure proper dimensionality
                        if action_array.shape == ():  # scalar
                            action_array = np.array([action_array])
                        elif len(action_array.shape) == 0:  # 0-dim array
                            action_array = action_array.reshape(1)
                        
                        # Ensure correct length
                        if len(action_array) != act_dim:
                            padded_array = np.zeros(act_dim)
                            padded_array[:min(len(action_array), act_dim)] = action_array[:act_dim]
                            action_array = padded_array
                        
                        # Debug print to check dimensions
                        if episode == 0 and step == 0 and i == 0:
                            print(f"🔍 Debug - Agent {i}:")
                            print(f"  Action shape: {action_array.shape}")
                            print(f"  Action value: {action_array}")
                            print(f"  Expected act_dim: {act_dim}")
                            print(f"  Obs shape: {obs[agent].shape if hasattr(obs[agent], 'shape') else len(obs[agent])}")
                        
                        act_tensor = torch.FloatTensor(action_array).unsqueeze(0).to(device)
                    
                    next_obs_tensor = torch.FloatTensor(next_obs[agent]).unsqueeze(0).to(device)
                    
                    # Additional debug for tensor shapes
                    if episode == 0 and step == 0 and i == 0:
                        print(f"  Obs tensor shape: {obs_tensor.shape}")
                        print(f"  Act tensor shape: {act_tensor.shape}")
                        print(f"  Next obs tensor shape: {next_obs_tensor.shape}")
                    
                    int_r = icms[i].intrinsic_reward(obs_tensor, act_tensor, next_obs_tensor).item()
                    intrinsic_rewards[agent] = int_r
                    episode_intrinsic_rewards[agent] += int_r
                    
                    icms[i].update(obs_tensor, act_tensor, next_obs_tensor)
                else:
                    intrinsic_rewards[agent] = 0.0

            # Combine rewards
            total_r = {}
            for agent in agent_names:
                ext_r = rewards.get(agent, 0.0)
                int_r = intrinsic_rewards.get(agent, 0.0)
                total_r[agent] = ext_r + ALPHA * int_r
                episode_rewards[agent] += ext_r

            # Store experience
            obs_list = [obs[agent] for agent in agent_names]
            if action_type == "discrete":
                actions_list = [np.array([actions[agent]]) for agent in agent_names]
            else:
                actions_list = [actions[agent] for agent in agent_names]
            rewards_list = [total_r[agent] for agent in agent_names]
            next_obs_list = [next_obs[agent] for agent in agent_names]
            
            buffer.push(obs_list, actions_list, rewards_list, next_obs_list)

            # Add to archive
            avg_intrinsic_reward = np.mean(list(intrinsic_rewards.values()))
            if avg_intrinsic_reward > CURIOSITY_THRESHOLD:
                archive_score = avg_intrinsic_reward + episode_steps * 0.01
                archive.add(get_state(env), archive_score, episode_steps)

            # Update agents
            if len(buffer) > BATCH_SIZE and step_count % UPDATE_FREQ == 0:
                samples = buffer.sample(BATCH_SIZE)
                for i in range(n_agents):
                    agents[i].update(samples, i, agents)

            obs = next_obs
            if all(terminations.values()) or all(truncations.values()):
                break

        # Record episode statistics
        episode_rewards_list = [episode_rewards[agent] for agent in agent_names]
        episode_intrinsic_list = [episode_intrinsic_rewards[agent] for agent in agent_names]
        
        results['episodes'].append(episode)
        results['episode_rewards'].append(episode_rewards_list)
        results['intrinsic_rewards'].append(episode_intrinsic_list)
        results['archive_usage'].append(1 if use_archive else 0)
        results['archive_pops'].append(archive_pop_count)
        
        archive_stats = archive.get_statistics()
        results['archive_size'].append(archive_stats['total_states'])
        results['unique_cells'].append(archive_stats['unique_cells'])
        results['buffer_size'].append(len(buffer))
        
        # Periodic reporting
        if episode % 20 == 0:
            recent_rewards = results['episode_rewards'][-20:] if len(results['episode_rewards']) >= 20 else results['episode_rewards']
            avg_reward = np.mean([np.mean(ep_rew) for ep_rew in recent_rewards])
            
            print(f"[Episode {episode}] {env_info['name']}")
            print(f"  🏆 Extrinsic Rewards: {np.round(episode_rewards_list, 2)}")
            print(f"  🧠 Intrinsic Rewards: {np.round(episode_intrinsic_list, 2)}")
            print(f"  📊 Average Reward (last 20): {avg_reward:.2f}")
            print(f"  📚 Archive: {archive_stats['total_states']} states, {archive_stats['unique_cells']} cells")
            print(f"  🔄 Archive usage: {archive_usage_count}/{episode+1} episodes")
            print(f"  🗑️ Archive pops: {archive_pop_count} states removed")
            print(f"  🔍 Exploration noise: {exploration_noise:.3f}")
            print()

    env.close()
    
    # Record final statistics
    results['training_time'] = time.time() - start_time
    results['final_archive_stats'] = archive.get_statistics()
    
    # Save results
    if save_results:
        os.makedirs('results', exist_ok=True)
        timestamp = int(time.time())
        with open(f'results/{experiment_name}_{timestamp}.json', 'w') as f:
            json.dump(results, f, indent=2)
    
    print(f"✅ MADDPG I-GO-Explore training completed in {results['training_time']:.2f} seconds")
    print(f"📊 Final archive: {results['final_archive_stats']}")
    print(f"🎯 Environment: {env_info['name']}")
    print()
    
    return results

if __name__ == "__main__":
    import sys
    env_type = sys.argv[1] if len(sys.argv) > 1 else "simple_spread"
    results = run_maddpg_igo_explore(env_type)
