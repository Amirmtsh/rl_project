"""
Multi-Environment I-GO-Explore Algorithm Comparison Framework
Compares MADDPG and PPO implementations across different environments
"""
import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Import training functions
from train_maddpg_multi import run_maddpg_igo_explore
from train_ppo_multi import run_ppo_igo_explore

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

def run_experiments_multi_env(num_runs=2, environments=["simple_spread", "predator_prey"], enable_archive=True):
    """
    Run experiments: Compare I-GO-Explore with MADDPG vs PPO across multiple environments
    
    Args:
        num_runs (int): Number of independent runs for each algorithm
        environments (list): List of environments to test
        enable_archive (bool): Whether to use I-GO-Explore archive system
    
    Returns:
        str: Path to the saved JSON results file
    """
    archive_str = "I-GO-EXPLORE" if enable_archive else "BASELINE"
    print("="*80)
    print(f"MULTI-ENVIRONMENT ALGORITHM COMPARISON - {archive_str}")
    print("MADDPG vs PPO on Multiple Multi-Agent Environments")
    print("="*80)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_results = {
        'timestamp': timestamp,
        'config': {
            'num_runs': num_runs,
            'environments': environments,
            'enable_archive': enable_archive,
            'archive_type': 'I-GO-Explore' if enable_archive else 'Baseline'
        },
        'results_by_env': {}
    }
    
    for env_type in environments:
        print(f"\n🌍 TESTING ENVIRONMENT: {env_type.upper()}")
        print("="*60)
        
        env_results = {
            'environment': env_type,
            'maddpg_results': [],
            'ppo_results': []
        }
        
        # Run MADDPG experiments for this environment
        algorithm_label = f"MADDPG {'+ I-GO-Explore' if enable_archive else 'Baseline'}"
        print(f"\n🔵 Running {algorithm_label} on {env_type} ({num_runs} runs)...")
        for run in range(num_runs):
            print(f"\n--- MADDPG Run {run + 1}/{num_runs} on {env_type} ---")
            start_time = time.time()
            
            try:
                results = run_maddpg_igo_explore(
                    env_type=env_type,
                    save_results=False,
                    experiment_name=f"maddpg_{env_type}_run_{run+1}",
                    enable_archive=enable_archive
                )
                results['run_id'] = run + 1
                results['wall_time'] = time.time() - start_time
                env_results['maddpg_results'].append(results)
                
                # Quick summary
                final_rewards = results['episode_rewards'][-20:]  # Last 20 episodes
                avg_final_reward = np.mean([np.mean(ep_rew) for ep_rew in final_rewards])
                print(f"✅ MADDPG Run {run + 1} on {env_type} completed - Final Avg Reward: {avg_final_reward:.2f}")
                
            except Exception as e:
                print(f"❌ MADDPG Run {run + 1} on {env_type} failed: {e}")
                continue
        
        # Run PPO experiments for this environment
        algorithm_label = f"PPO {'+ I-GO-Explore' if enable_archive else 'Baseline'}"
        print(f"\n🟠 Running {algorithm_label} on {env_type} ({num_runs} runs)...")
        for run in range(num_runs):
            print(f"\n--- PPO Run {run + 1}/{num_runs} on {env_type} ---")
            start_time = time.time()
            
            try:
                results = run_ppo_igo_explore(
                    env_type=env_type,
                    save_results=False,
                    experiment_name=f"ppo_{env_type}_run_{run+1}",
                    enable_archive=enable_archive
                )
                results['run_id'] = run + 1
                results['wall_time'] = time.time() - start_time
                env_results['ppo_results'].append(results)
                
                # Quick summary
                final_rewards = results['episode_rewards'][-20:]  # Last 20 episodes
                avg_final_reward = np.mean([np.mean(ep_rew) for ep_rew in final_rewards])
                print(f"✅ PPO Run {run + 1} on {env_type} completed - Final Avg Reward: {avg_final_reward:.2f}")
                
            except Exception as e:
                print(f"❌ PPO Run {run + 1} on {env_type} failed: {e}")
                continue
        
        comparison_results['results_by_env'][env_type] = env_results
    
    # Save comparison results
    os.makedirs('results', exist_ok=True)
    comparison_file = f'results/multi_env_comparison_{timestamp}.json'
    # Convert numpy types to native Python types for JSON serialization
    serializable_results = convert_numpy_types(comparison_results)
    with open(comparison_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n💾 Results saved to: {comparison_file}")
    return comparison_file

def analyze_existing_results(json_file_path):
    """
    Analyze existing experiment results from a JSON file and generate visualizations and reports
    
    Args:
        json_file_path (str): Path to the JSON file containing experiment results
        
    Returns:
        tuple: (comparison_results, analysis)
    """
    print("="*80)
    print("ANALYZING EXISTING MULTI-ENVIRONMENT RESULTS")
    print("="*80)
    
    if not os.path.exists(json_file_path):
        raise FileNotFoundError(f"JSON file not found: {json_file_path}")
    
    # Load existing results
    with open(json_file_path, 'r') as f:
        comparison_results = json.load(f)
    
    print(f"📂 Loaded results from: {json_file_path}")
    print(f"📅 Original timestamp: {comparison_results['timestamp']}")
    print(f"🔬 Environments: {', '.join(comparison_results['config']['environments'])}")
    print(f"🔄 Runs per algorithm: {comparison_results['config']['num_runs']}")
    print(f"🏛️ Archive mode: {'Enabled' if comparison_results['config']['enable_archive'] else 'Disabled'}")
    
    # Generate new timestamp for analysis outputs
    analysis_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generate analysis and visualizations
    print("\n🔍 Analyzing results...")
    analysis = analyze_multi_env_results(comparison_results)
    
    print("📊 Generating plots...")
    generate_multi_env_plots(comparison_results, analysis_timestamp)
    
    print("📊 Generating additional analysis plots...")
    generate_analysis_plots(comparison_results, analysis, analysis_timestamp)
    
    print("🔍 Generating exploration metrics analysis...")
    
    # Convert results_by_env to the format expected by plot_exploration_metrics
    detailed_results = {}
    for env_type, env_results in comparison_results['results_by_env'].items():
        if env_results.get('maddpg_results'):
            detailed_results[f'maddpg_{env_type}'] = env_results['maddpg_results']
        if env_results.get('ppo_results'):
            detailed_results[f'ppo_{env_type}'] = env_results['ppo_results']
    
    plot_exploration_metrics(detailed_results, json_file_path, analysis_timestamp)
    
    print(f"\n✅ Analysis complete! Check results/ folder for new outputs with timestamp {analysis_timestamp}")
    
    return comparison_results, analysis

def compare_algorithms_multi_env(num_runs=2, environments=["simple_spread", "predator_prey"], enable_archive=True):
    """
    Complete workflow: Run experiments and analyze results
    
    Args:
        num_runs (int): Number of independent runs for each algorithm
        environments (list): List of environments to test
        enable_archive (bool): Whether to use I-GO-Explore archive system
    
    Returns:
        tuple: (comparison_results, analysis)
    """
    # Run experiments
    json_file_path = run_experiments_multi_env(num_runs, environments, enable_archive)
    
    # Analyze results
    comparison_results, analysis = analyze_existing_results(json_file_path)
    
    return comparison_results, analysis

def calculate_exploration_metrics(result):
    """
    Calculate exploration metrics for a single experiment result
    
    Returns:
        dict: Dictionary containing various exploration metrics
    """
    episode_rewards = result['episode_rewards']
    
    if not episode_rewards or len(episode_rewards) <= 10:
        return {
            'exploration_diversity': 0,
            'learning_progress': 0,
            'exploration_efficiency': 0,
            'reward_stability': 0,
            'archive_bonus': 0,
            'intrinsic_diversity': 0,
            'state_coverage': 0,
            'action_diversity': 0,
            'policy_entropy': 0,
            'curiosity_effectiveness': 0
        }
    
    # Calculate episode-wise mean rewards (extrinsic only)
    episode_means = [np.mean(ep_rew) for ep_rew in episode_rewards]
    
    # 1. Exploration Diversity: Based on reward variance AND intrinsic reward patterns
    reward_mean = np.mean(episode_means)
    reward_std = np.std(episode_means)
    
    # Base diversity from extrinsic rewards
    extrinsic_diversity = reward_std / max(abs(reward_mean), 0.1) if reward_mean != 0 else reward_std
    
    # Add intrinsic reward diversity if available
    intrinsic_diversity = 0
    intrinsic_rewards = result.get('intrinsic_rewards', [])
    if intrinsic_rewards and len(intrinsic_rewards) > 10:
        intrinsic_means = [np.mean(ep_int) for ep_int in intrinsic_rewards]
        intrinsic_std = np.std(intrinsic_means)
        intrinsic_mean = np.mean(intrinsic_means)
        intrinsic_diversity = intrinsic_std / max(abs(intrinsic_mean), 0.01) if intrinsic_mean != 0 else intrinsic_std
    
    # 2. Action Diversity: From action entropy tracking
    action_diversity = 0
    action_entropy_data = result.get('action_entropy', [])
    if action_entropy_data:
        action_diversity = np.mean(action_entropy_data)
    
    # 3. Policy Entropy: From policy entropy tracking
    policy_entropy = 0
    policy_entropy_data = result.get('policy_entropy', [])
    if policy_entropy_data:
        policy_entropy = np.mean(policy_entropy_data)
    
    # 4. State Coverage: Unique positions visited
    state_coverage = 0
    unique_positions_data = result.get('unique_state_positions', [])
    episode_lengths_data = result.get('episode_lengths', [])
    if unique_positions_data and episode_lengths_data:
        # Normalize by episode length to get coverage efficiency
        avg_unique_per_episode = np.mean(unique_positions_data)
        avg_episode_length = np.mean(episode_lengths_data)
        state_coverage = avg_unique_per_episode / max(avg_episode_length, 1)
    
    # 5. Curiosity Effectiveness: How often curiosity threshold is triggered
    curiosity_effectiveness = 0
    exploration_bonus_data = result.get('exploration_bonus_triggered', [])
    if exploration_bonus_data:
        curiosity_effectiveness = np.mean(exploration_bonus_data)
    
    # Combine exploration diversity: extrinsic + intrinsic + action + policy
    exploration_diversity = (
        extrinsic_diversity * 0.3 + 
        intrinsic_diversity * 0.3 + 
        action_diversity * 0.2 + 
        policy_entropy * 0.2
    )
    
    # 2. Learning Progress: Improvement from first quarter to last quarter
    quarter_size = len(episode_means) // 4
    if quarter_size > 0:
        early_performance = np.mean(episode_means[:quarter_size])
        late_performance = np.mean(episode_means[-quarter_size:])
        learning_progress = (late_performance - early_performance) / max(abs(early_performance), 0.1)
    else:
        learning_progress = 0
    
    # 3. Reward Stability: Inverse of coefficient of variation in final episodes
    final_episodes = episode_means[-20:] if len(episode_means) >= 20 else episode_means[-len(episode_means)//2:]
    if len(final_episodes) > 1:
        final_mean = np.mean(final_episodes)
        final_std = np.std(final_episodes)
        stability = 1.0 / (1.0 + final_std / max(abs(final_mean), 0.1))
    else:
        stability = 0.5
    
    # 4. Archive-specific metrics
    archive_bonus = 0
    unique_cells = result.get('unique_cells', [])
    archive_size = result.get('archive_size', [])
    archive_usage = result.get('archive_usage', [])
    
    if unique_cells and archive_size:
        # Archive effectiveness: how well it grows unique states
        if len(unique_cells) > 10:
            unique_growth = (unique_cells[-1] - unique_cells[10]) / max(unique_cells[10], 1)
            archive_growth = (archive_size[-1] - archive_size[10]) / max(archive_size[10], 1)
            
            # State coverage from archive perspective
            if archive_size[-1] > 0:
                archive_state_coverage = unique_cells[-1] / archive_size[-1]
            else:
                archive_state_coverage = 0
            
            # Archive bonus based on effective exploration
            archive_bonus = min(unique_growth * 0.3 + archive_state_coverage * 0.2, 0.3)
        
        # Additional bonus for archive usage patterns
        if archive_usage and len(archive_usage) > 10:
            usage_rate = np.mean(archive_usage[-50:]) if len(archive_usage) >= 50 else np.mean(archive_usage)
            usage_bonus = usage_rate * 0.1  # Small bonus for consistent archive use
            archive_bonus += usage_bonus
    
    # 5. Combined exploration efficiency with mode-specific weighting
    has_archive = any(archive_size) if archive_size else False
    
    if has_archive:
        # I-GO-Explore mode: weight archive metrics and diverse exploration
        exploration_efficiency = (
            exploration_diversity * 0.25 + 
            max(learning_progress, 0) * 0.25 + 
            stability * 0.15 + 
            archive_bonus * 0.15 +
            state_coverage * 0.1 +
            curiosity_effectiveness * 0.1
        )
    else:
        # Baseline mode: focus more on intrinsic motivation and behavioral diversity
        exploration_efficiency = (
            exploration_diversity * 0.35 + 
            max(learning_progress, 0) * 0.25 + 
            stability * 0.15 +
            state_coverage * 0.15 +
            curiosity_effectiveness * 0.1
        )
    
    exploration_efficiency = min(exploration_efficiency, 1.0)
    
    return {
        'exploration_diversity': exploration_diversity,
        'learning_progress': learning_progress,
        'exploration_efficiency': exploration_efficiency,
        'reward_stability': stability,
        'archive_bonus': archive_bonus,
        'intrinsic_diversity': intrinsic_diversity,
        'state_coverage': state_coverage,
        'action_diversity': action_diversity,
        'policy_entropy': policy_entropy,
        'curiosity_effectiveness': curiosity_effectiveness
    }

def analyze_multi_env_results(comparison_results):
    """Analyze multi-environment comparison results"""
    analysis = {
        'by_environment': {},
        'cross_environment': {},
        'algorithm_robustness': {}
    }
    
    # Find global maximum exploration across all environments and runs for fair comparison
    global_max_cells_by_env = {}
    
    for env_type, env_results in comparison_results['results_by_env'].items():
        all_max_cells = []
        all_results = env_results.get('maddpg_results', []) + env_results.get('ppo_results', [])
        
        for result in all_results:
            unique_cells = result.get('unique_cells', [])
            if unique_cells:
                all_max_cells.append(max(unique_cells))
        
        global_max_cells_by_env[env_type] = max(all_max_cells) if all_max_cells else 1
    
    for env_type, env_results in comparison_results['results_by_env'].items():
        env_analysis = {
            'maddpg_stats': {},
            'ppo_stats': {},
            'comparison': {}
        }
        
        # MADDPG Analysis for this environment
        if env_results['maddpg_results']:
            maddpg_finals = []
            maddpg_times = []
            maddpg_archives = []
            maddpg_coverage = []
            maddpg_exploration_rate = []
            
            global_max_cells = global_max_cells_by_env[env_type]
            
            for result in env_results['maddpg_results']:
                final_episodes = result['episode_rewards'][-20:]
                avg_final = np.mean([np.mean(ep_rew) for ep_rew in final_episodes])
                maddpg_finals.append(avg_final)
                maddpg_times.append(result['training_time'])
                maddpg_archives.append(result['final_archive_stats']['total_states'])
                
                # Calculate exploration metrics using helper function
                metrics = calculate_exploration_metrics(result)
                maddpg_coverage.append(metrics['exploration_efficiency'])
                maddpg_exploration_rate.append(metrics['learning_progress'])
            
            env_analysis['maddpg_stats'] = {
                'final_reward_mean': np.mean(maddpg_finals),
                'final_reward_std': np.std(maddpg_finals),
                'training_time_mean': np.mean(maddpg_times),
                'archive_size_mean': np.mean(maddpg_archives),
                'exploration_efficiency_mean': np.mean(maddpg_coverage),
                'exploration_efficiency_std': np.std(maddpg_coverage),
                'exploration_rate_mean': np.mean(maddpg_exploration_rate),
                'exploration_rate_std': np.std(maddpg_exploration_rate),
                'num_runs': len(maddpg_finals)
            }
        
        # PPO Analysis for this environment
        if env_results['ppo_results']:
            ppo_finals = []
            ppo_times = []
            ppo_archives = []
            ppo_coverage = []
            ppo_exploration_rate = []
            
            global_max_cells = global_max_cells_by_env[env_type]
            
            for result in env_results['ppo_results']:
                final_episodes = result['episode_rewards'][-20:]
                avg_final = np.mean([np.mean(ep_rew) for ep_rew in final_episodes])
                ppo_finals.append(avg_final)
                ppo_times.append(result['training_time'])
                ppo_archives.append(result['final_archive_stats']['total_states'])
                
                # Calculate exploration metrics using helper function
                metrics = calculate_exploration_metrics(result)
                ppo_coverage.append(metrics['exploration_efficiency'])
                ppo_exploration_rate.append(metrics['learning_progress'])
            
            env_analysis['ppo_stats'] = {
                'final_reward_mean': np.mean(ppo_finals),
                'final_reward_std': np.std(ppo_finals),
                'training_time_mean': np.mean(ppo_times),
                'archive_size_mean': np.mean(ppo_archives),
                'exploration_efficiency_mean': np.mean(ppo_coverage),
                'exploration_efficiency_std': np.std(ppo_coverage),
                'exploration_rate_mean': np.mean(ppo_exploration_rate),
                'exploration_rate_std': np.std(ppo_exploration_rate),
                'num_runs': len(ppo_finals)
            }
        
        # Environment-specific comparison
        if env_analysis['maddpg_stats'] and env_analysis['ppo_stats']:
            env_analysis['comparison'] = {
                'reward_difference': env_analysis['ppo_stats']['final_reward_mean'] - env_analysis['maddpg_stats']['final_reward_mean'],
                'better_algorithm': 'PPO' if env_analysis['ppo_stats']['final_reward_mean'] > env_analysis['maddpg_stats']['final_reward_mean'] else 'MADDPG',
                'performance_ratio': env_analysis['ppo_stats']['final_reward_mean'] / env_analysis['maddpg_stats']['final_reward_mean'] if env_analysis['maddpg_stats']['final_reward_mean'] != 0 else float('inf'),
                'efficiency_difference': env_analysis['ppo_stats']['exploration_efficiency_mean'] - env_analysis['maddpg_stats']['exploration_efficiency_mean'],
                'better_explorer': 'PPO' if env_analysis['ppo_stats']['exploration_efficiency_mean'] > env_analysis['maddpg_stats']['exploration_efficiency_mean'] else 'MADDPG',
                'rate_difference': env_analysis['ppo_stats']['exploration_rate_mean'] - env_analysis['maddpg_stats']['exploration_rate_mean'],
                'faster_explorer': 'PPO' if env_analysis['ppo_stats']['exploration_rate_mean'] > env_analysis['maddpg_stats']['exploration_rate_mean'] else 'MADDPG'
            }
        
        analysis['by_environment'][env_type] = env_analysis
    
    # Cross-environment analysis
    maddpg_performance = {}
    ppo_performance = {}
    
    for env_type in comparison_results['results_by_env'].keys():
        env_analysis = analysis['by_environment'][env_type]
        if env_analysis['maddpg_stats']:
            maddpg_performance[env_type] = env_analysis['maddpg_stats']['final_reward_mean']
        if env_analysis['ppo_stats']:
            ppo_performance[env_type] = env_analysis['ppo_stats']['final_reward_mean']
    
    analysis['cross_environment'] = {
        'maddpg_consistency': np.std(list(maddpg_performance.values())) if maddpg_performance else 0,
        'ppo_consistency': np.std(list(ppo_performance.values())) if ppo_performance else 0,
        'maddpg_avg_performance': np.mean(list(maddpg_performance.values())) if maddpg_performance else 0,
        'ppo_avg_performance': np.mean(list(ppo_performance.values())) if ppo_performance else 0
    }
    
    # Algorithm robustness (lower std = more robust)
    analysis['algorithm_robustness'] = {
        'most_consistent': 'MADDPG' if analysis['cross_environment']['maddpg_consistency'] < analysis['cross_environment']['ppo_consistency'] else 'PPO',
        'best_overall': 'MADDPG' if analysis['cross_environment']['maddpg_avg_performance'] > analysis['cross_environment']['ppo_avg_performance'] else 'PPO'
    }
    
    return analysis

def generate_multi_env_plots(comparison_results, timestamp):
    """Generate visualization plots for multi-environment comparison"""
    environments = list(comparison_results['results_by_env'].keys())
    n_envs = len(environments)
    
    plt.style.use('default')
    fig, axes = plt.subplots(2, n_envs, figsize=(6*n_envs, 12))
    if n_envs == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle('Multi-Environment I-GO-Explore: MADDPG vs PPO Comparison', fontsize=16, fontweight='bold')
    
    for i, env_type in enumerate(environments):
        env_results = comparison_results['results_by_env'][env_type]
        
        # Plot 1: Learning Curves for this environment
        ax1 = axes[0, i]
        
        # MADDPG learning curves
        if env_results['maddpg_results']:
            for result in env_results['maddpg_results']:
                episodes = result['episodes']
                rewards = [np.mean(ep_rew) for ep_rew in result['episode_rewards']]
                # Smooth the curve
                window = min(20, len(rewards)//5)
                if len(rewards) >= window and window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    ax1.plot(episodes[window-1:], smoothed, 'b-', alpha=0.7, linewidth=1)
        
        # PPO learning curves
        if env_results['ppo_results']:
            for result in env_results['ppo_results']:
                episodes = result['episodes']
                rewards = [np.mean(ep_rew) for ep_rew in result['episode_rewards']]
                # Smooth the curve
                window = min(20, len(rewards)//5)
                if len(rewards) >= window and window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    ax1.plot(episodes[window-1:], smoothed, 'r-', alpha=0.7, linewidth=1)
        
        ax1.set_xlabel('Episodes')
        ax1.set_ylabel('Average Reward')
        ax1.set_title(f'Learning Curves: {env_type.replace("_", " ").title()}')
        ax1.legend(['MADDPG', 'PPO'])
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Multi-Metric Exploration Comparison
        ax2 = axes[1, i]
        
        if env_results['maddpg_results'] and env_results['ppo_results']:
            # Calculate detailed metrics for each run
            maddpg_metrics = [calculate_exploration_metrics(result) for result in env_results['maddpg_results']]
            ppo_metrics = [calculate_exploration_metrics(result) for result in env_results['ppo_results']]
            
            # Extract different metric types
            metric_names = ['Extrinsic\nDiversity', 'Intrinsic\nDiversity', 'Learning\nProgress', 'Archive\nBonus', 'Overall\nEfficiency']
            maddpg_values = [
                [m['exploration_diversity'] - m['intrinsic_diversity'] * 0.4 for m in maddpg_metrics],  # Extrinsic component
                [m['intrinsic_diversity'] for m in maddpg_metrics],
                [m['learning_progress'] for m in maddpg_metrics], 
                [m['archive_bonus'] for m in maddpg_metrics],
                [m['exploration_efficiency'] for m in maddpg_metrics]
            ]
            ppo_values = [
                [m['exploration_diversity'] - m['intrinsic_diversity'] * 0.4 for m in ppo_metrics],  # Extrinsic component
                [m['intrinsic_diversity'] for m in ppo_metrics],
                [m['learning_progress'] for m in ppo_metrics],
                [m['archive_bonus'] for m in ppo_metrics], 
                [m['exploration_efficiency'] for m in ppo_metrics]
            ]
            
            # Calculate means and stds for bar plot
            maddpg_means = [np.mean(vals) for vals in maddpg_values]
            maddpg_stds = [np.std(vals) for vals in maddpg_values]
            ppo_means = [np.mean(vals) for vals in ppo_values]
            ppo_stds = [np.std(vals) for vals in ppo_values]
            
            x_pos = np.arange(len(metric_names))
            width = 0.35
            
            ax2.bar(x_pos - width/2, maddpg_means, width, yerr=maddpg_stds, 
                   label='MADDPG', alpha=0.8, capsize=3)
            ax2.bar(x_pos + width/2, ppo_means, width, yerr=ppo_stds, 
                   label='PPO', alpha=0.8, capsize=3)
            
            ax2.set_xlabel('Metrics')
            ax2.set_ylabel('Score')
            ax2.set_title(f'Exploration Metrics: {env_type.replace("_", " ").title()}')
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(metric_names, fontsize=9)
            ax2.set_ylim(0, max(max(maddpg_means), max(ppo_means)) * 1.2)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'results/multi_env_comparison_plots_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"📊 Multi-environment plots saved to: {plot_file}")
    plt.close()

def generate_analysis_plots(comparison_results, analysis, timestamp):
    """Generate additional analysis plots using the analyzed results"""
    environments = list(comparison_results['results_by_env'].keys())
    n_envs = len(environments)
    
    # Plot 1: Performance and Consistency Comparison
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Multi-Environment Algorithm Analysis', fontsize=16, fontweight='bold')
    
    # 1.1: Final Reward Comparison by Environment
    ax1 = axes[0, 0]
    env_names = []
    maddpg_means = []
    maddpg_stds = []
    ppo_means = []
    ppo_stds = []
    
    for env_type in environments:
        env_analysis = analysis['by_environment'].get(env_type, {})
        env_names.append(env_type.replace('_', ' ').title())
        
        if env_analysis.get('maddpg_stats'):
            maddpg_means.append(env_analysis['maddpg_stats']['final_reward_mean'])
            maddpg_stds.append(env_analysis['maddpg_stats']['final_reward_std'])
        else:
            maddpg_means.append(0)
            maddpg_stds.append(0)
            
        if env_analysis.get('ppo_stats'):
            ppo_means.append(env_analysis['ppo_stats']['final_reward_mean'])
            ppo_stds.append(env_analysis['ppo_stats']['final_reward_std'])
        else:
            ppo_means.append(0)
            ppo_stds.append(0)
    
    x = np.arange(len(env_names))
    width = 0.35
    
    ax1.bar(x - width/2, maddpg_means, width, yerr=maddpg_stds, label='MADDPG', alpha=0.8, capsize=5)
    ax1.bar(x + width/2, ppo_means, width, yerr=ppo_stds, label='PPO', alpha=0.8, capsize=5)
    ax1.set_xlabel('Environment')
    ax1.set_ylabel('Final Reward')
    ax1.set_title('Final Performance by Environment')
    ax1.set_xticks(x)
    ax1.set_xticklabels(env_names)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 1.2: Training Time Comparison
    ax2 = axes[0, 1]
    maddpg_times = []
    ppo_times = []
    
    for env_type in environments:
        env_analysis = analysis['by_environment'].get(env_type, {})
        if env_analysis.get('maddpg_stats'):
            maddpg_times.append(env_analysis['maddpg_stats']['training_time_mean'])
        else:
            maddpg_times.append(0)
            
        if env_analysis.get('ppo_stats'):
            ppo_times.append(env_analysis['ppo_stats']['training_time_mean'])
        else:
            ppo_times.append(0)
    
    ax2.bar(x - width/2, maddpg_times, width, label='MADDPG', alpha=0.8)
    ax2.bar(x + width/2, ppo_times, width, label='PPO', alpha=0.8)
    ax2.set_xlabel('Environment')
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Efficiency by Environment')
    ax2.set_xticks(x)
    ax2.set_xticklabels(env_names)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 1.3: Exploration Efficiency Comparison
    ax3 = axes[1, 0]
    maddpg_exploration = []
    ppo_exploration = []
    
    for env_type in environments:
        env_analysis = analysis['by_environment'].get(env_type, {})
        if env_analysis.get('maddpg_stats'):
            maddpg_exploration.append(env_analysis['maddpg_stats']['exploration_efficiency_mean'])
        else:
            maddpg_exploration.append(0)
            
        if env_analysis.get('ppo_stats'):
            ppo_exploration.append(env_analysis['ppo_stats']['exploration_efficiency_mean'])
        else:
            ppo_exploration.append(0)
    
    ax3.bar(x - width/2, maddpg_exploration, width, label='MADDPG', alpha=0.8)
    ax3.bar(x + width/2, ppo_exploration, width, label='PPO', alpha=0.8)
    ax3.set_xlabel('Environment')
    ax3.set_ylabel('Exploration Efficiency')
    ax3.set_title('Exploration Quality by Environment')
    ax3.set_xticks(x)
    ax3.set_xticklabels(env_names)
    ax3.set_ylim(0, 1.1)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 1.4: Cross-Environment Robustness
    ax4 = axes[1, 1]
    cross_analysis = analysis['cross_environment']
    
    categories = ['Avg Performance', 'Consistency\n(Lower=Better)']
    maddpg_scores = [cross_analysis['maddpg_avg_performance'], cross_analysis['maddpg_consistency']]
    ppo_scores = [cross_analysis['ppo_avg_performance'], cross_analysis['ppo_consistency']]
    
    x_cat = np.arange(len(categories))
    ax4.bar(x_cat - width/2, maddpg_scores, width, label='MADDPG', alpha=0.8)
    ax4.bar(x_cat + width/2, ppo_scores, width, label='PPO', alpha=0.8)
    ax4.set_xlabel('Metric')
    ax4.set_ylabel('Score')
    ax4.set_title('Cross-Environment Robustness')
    ax4.set_xticks(x_cat)
    ax4.set_xticklabels(categories)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    analysis_plot_file = f'results/multi_env_analysis_plots_{timestamp}.png'
    plt.savefig(analysis_plot_file, dpi=300, bbox_inches='tight')
    print(f"📊 Analysis plots saved to: {analysis_plot_file}")
    plt.close()
    
    # Plot 2: Algorithm Performance Radar Chart
    if len(environments) >= 2:
        fig, ax = plt.subplots(1, 1, figsize=(10, 8), subplot_kw=dict(projection='polar'))
        
        # Metrics for radar chart
        metrics = ['Final Reward', 'Training Speed', 'Exploration Efficiency', 'Consistency']
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        # Normalize metrics to 0-1 scale for radar chart
        def normalize_metric(values, higher_better=True):
            if not values or all(v == 0 for v in values):
                return [0.5, 0.5]
            min_val, max_val = min(values), max(values)
            if min_val == max_val:
                return [0.5, 0.5]
            if higher_better:
                return [(v - min_val) / (max_val - min_val) for v in values]
            else:
                return [1 - (v - min_val) / (max_val - min_val) for v in values]  # Invert for "lower is better"
        
        # Calculate average metrics across environments
        maddpg_final_rewards = [analysis['by_environment'][env]['maddpg_stats']['final_reward_mean'] 
                               for env in environments if analysis['by_environment'][env].get('maddpg_stats')]
        ppo_final_rewards = [analysis['by_environment'][env]['ppo_stats']['final_reward_mean'] 
                            for env in environments if analysis['by_environment'][env].get('ppo_stats')]
        
        maddpg_times = [analysis['by_environment'][env]['maddpg_stats']['training_time_mean'] 
                       for env in environments if analysis['by_environment'][env].get('maddpg_stats')]
        ppo_times = [analysis['by_environment'][env]['ppo_stats']['training_time_mean'] 
                    for env in environments if analysis['by_environment'][env].get('ppo_stats')]
        
        maddpg_exploration = [analysis['by_environment'][env]['maddpg_stats']['exploration_efficiency_mean'] 
                             for env in environments if analysis['by_environment'][env].get('maddpg_stats')]
        ppo_exploration = [analysis['by_environment'][env]['ppo_stats']['exploration_efficiency_mean'] 
                          for env in environments if analysis['by_environment'][env].get('ppo_stats')]
        
        # Calculate consistency (standard deviation of final rewards across environments)
        maddpg_consistency = [cross_analysis['maddpg_consistency']]
        ppo_consistency = [cross_analysis['ppo_consistency']]
        
        # Normalize all metrics
        all_rewards = maddpg_final_rewards + ppo_final_rewards
        norm_rewards = normalize_metric(all_rewards, True)
        maddpg_reward_norm = np.mean(norm_rewards[:len(maddpg_final_rewards)]) if maddpg_final_rewards else 0
        ppo_reward_norm = np.mean(norm_rewards[len(maddpg_final_rewards):]) if ppo_final_rewards else 0
        
        all_times = maddpg_times + ppo_times
        norm_times = normalize_metric(all_times, False)  # Lower time is better
        maddpg_time_norm = np.mean(norm_times[:len(maddpg_times)]) if maddpg_times else 0
        ppo_time_norm = np.mean(norm_times[len(maddpg_times):]) if ppo_times else 0
        
        all_exploration = maddpg_exploration + ppo_exploration
        norm_exploration = normalize_metric(all_exploration, True)
        maddpg_expl_norm = np.mean(norm_exploration[:len(maddpg_exploration)]) if maddpg_exploration else 0
        ppo_expl_norm = np.mean(norm_exploration[len(maddpg_exploration):]) if ppo_exploration else 0
        
        all_consistency = maddpg_consistency + ppo_consistency
        norm_consistency = normalize_metric(all_consistency, False)  # Lower consistency (std) is better
        maddpg_cons_norm = norm_consistency[0] if len(norm_consistency) > 0 else 0
        ppo_cons_norm = norm_consistency[1] if len(norm_consistency) > 1 else 0
        
        # Algorithm scores
        maddpg_scores = [maddpg_reward_norm, maddpg_time_norm, maddpg_expl_norm, maddpg_cons_norm]
        ppo_scores = [ppo_reward_norm, ppo_time_norm, ppo_expl_norm, ppo_cons_norm]
        
        # Close the radar chart
        maddpg_scores += maddpg_scores[:1]
        ppo_scores += ppo_scores[:1]
        
        # Plot radar chart
        ax.plot(angles, maddpg_scores, 'o-', linewidth=2, label='MADDPG', alpha=0.8)
        ax.fill(angles, maddpg_scores, alpha=0.25)
        ax.plot(angles, ppo_scores, 'o-', linewidth=2, label='PPO', alpha=0.8)
        ax.fill(angles, ppo_scores, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title('Algorithm Performance Radar Chart\n(Normalized Metrics)', size=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        radar_plot_file = f'results/multi_env_radar_chart_{timestamp}.png'
        plt.savefig(radar_plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Radar chart saved to: {radar_plot_file}")
        plt.close()
    
    # Plot 3: Archive Size Evolution (if archive data available)
    if comparison_results['config']['enable_archive']:
        fig, axes = plt.subplots(1, n_envs, figsize=(6*n_envs, 6))
        if n_envs == 1:
            axes = [axes]
        
        fig.suptitle('Archive Size Evolution', fontsize=16, fontweight='bold')
        
        for i, env_type in enumerate(environments):
            env_results = comparison_results['results_by_env'][env_type]
            ax = axes[i]
            
            # Plot MADDPG archive evolution
            if env_results['maddpg_results']:
                for result in env_results['maddpg_results']:
                    archive_sizes = result.get('archive_size', [])
                    if archive_sizes:
                        episodes = result['episodes'][:len(archive_sizes)]
                        ax.plot(episodes, archive_sizes, 'b-', alpha=0.7, linewidth=1)
            
            # Plot PPO archive evolution
            if env_results['ppo_results']:
                for result in env_results['ppo_results']:
                    archive_sizes = result.get('archive_size', [])
                    if archive_sizes:
                        episodes = result['episodes'][:len(archive_sizes)]
                        ax.plot(episodes, archive_sizes, 'r-', alpha=0.7, linewidth=1)
            
            ax.set_xlabel('Episodes')
            ax.set_ylabel('Archive Size')
            ax.set_title(f'Archive Growth: {env_type.replace("_", " ").title()}')
            ax.legend(['MADDPG', 'PPO'])
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        archive_plot_file = f'results/multi_env_archive_evolution_{timestamp}.png'
        plt.savefig(archive_plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Archive evolution plots saved to: {archive_plot_file}")
        plt.close()

def plot_exploration_metrics(results_dict, save_path, timestamp):
    """
    Create comprehensive visualization of exploration metrics comparing algorithms
    """
    # Calculate metrics for all experiments
    algorithm_metrics = {}
    metric_names = [
        'exploration_diversity', 'learning_progress', 'exploration_efficiency', 
        'reward_stability', 'archive_bonus', 'intrinsic_diversity', 
        'state_coverage', 'action_diversity', 'policy_entropy', 'curiosity_effectiveness'
    ]
    
    # Display names for metrics
    metric_display_names = {
        'exploration_diversity': 'Exploration Diversity',
        'learning_progress': 'Learning Progress',
        'exploration_efficiency': 'Exploration Efficiency',
        'reward_stability': 'Reward Stability',
        'archive_bonus': 'Archive Effectiveness',
        'intrinsic_diversity': 'Intrinsic Motivation',
        'state_coverage': 'State Coverage',
        'action_diversity': 'Action Diversity',
        'policy_entropy': 'Policy Entropy',
        'curiosity_effectiveness': 'Curiosity Effectiveness'
    }
    
    for alg_env, experiments in results_dict.items():
        algorithm = alg_env.split('_')[0].upper()
        if algorithm not in algorithm_metrics:
            algorithm_metrics[algorithm] = {metric: [] for metric in metric_names}
        
        for exp in experiments:
            metrics = calculate_exploration_metrics(exp)
            for metric in metric_names:
                algorithm_metrics[algorithm][metric].append(metrics[metric])
    
    # Create visualization with subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Main exploration metrics comparison (bar chart)
    ax1 = plt.subplot(2, 3, 1)
    main_metrics = ['exploration_diversity', 'learning_progress', 'exploration_efficiency', 'reward_stability']
    
    x = np.arange(len(main_metrics))
    width = 0.35
    algorithms = list(algorithm_metrics.keys())
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    for i, alg in enumerate(algorithms):
        means = [np.mean(algorithm_metrics[alg][metric]) for metric in main_metrics]
        stds = [np.std(algorithm_metrics[alg][metric]) for metric in main_metrics]
        bars = ax1.bar(x + i*width, means, width, label=alg, color=colors[i % len(colors)], alpha=0.7)
        ax1.errorbar(x + i*width, means, yerr=stds, fmt='none', capsize=5, color='black', alpha=0.5)
        
        # Add value labels on bars
        for j, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax1.set_xlabel('Exploration Metrics')
    ax1.set_ylabel('Score')
    ax1.set_title('Main Exploration Metrics Comparison')
    ax1.set_xticks(x + width/2)
    ax1.set_xticklabels([metric_display_names[m] for m in main_metrics], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Behavioral diversity metrics (radar chart)
    ax2 = plt.subplot(2, 3, 2, projection='polar')
    behavioral_metrics = ['action_diversity', 'policy_entropy', 'state_coverage', 'curiosity_effectiveness']
    
    angles = np.linspace(0, 2 * np.pi, len(behavioral_metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    for i, alg in enumerate(algorithms):
        values = [np.mean(algorithm_metrics[alg][metric]) for metric in behavioral_metrics]
        values += values[:1]  # Complete the circle
        
        ax2.plot(angles, values, 'o-', linewidth=2, label=alg, color=colors[i % len(colors)])
        ax2.fill(angles, values, alpha=0.25, color=colors[i % len(colors)])
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels([metric_display_names[m] for m in behavioral_metrics])
    ax2.set_title('Behavioral Diversity Metrics', y=1.08)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax2.grid(True)
    
    # 3. Archive vs Baseline specific metrics
    ax3 = plt.subplot(2, 3, 3)
    archive_metrics = ['archive_bonus', 'intrinsic_diversity', 'state_coverage']
    
    x = np.arange(len(archive_metrics))
    for i, alg in enumerate(algorithms):
        means = [np.mean(algorithm_metrics[alg][metric]) for metric in archive_metrics]
        stds = [np.std(algorithm_metrics[alg][metric]) for metric in archive_metrics]
        bars = ax3.bar(x + i*width, means, width, label=alg, color=colors[i % len(colors)], alpha=0.7)
        ax3.errorbar(x + i*width, means, yerr=stds, fmt='none', capsize=5, color='black', alpha=0.5)
        
        # Add value labels
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax3.set_xlabel('Algorithm-Specific Metrics')
    ax3.set_ylabel('Score')
    ax3.set_title('Archive vs Intrinsic Motivation')
    ax3.set_xticks(x + width/2)
    ax3.set_xticklabels([metric_display_names[m] for m in archive_metrics], rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Distribution comparison (box plots for key metrics)
    ax4 = plt.subplot(2, 3, 4)
    key_metrics = ['exploration_diversity', 'state_coverage']
    
    box_data = []
    box_labels = []
    box_colors = []
    
    for metric in key_metrics:
        for i, alg in enumerate(algorithms):
            box_data.append(algorithm_metrics[alg][metric])
            box_labels.append(f'{alg}\n{metric_display_names[metric]}')
            box_colors.append(colors[i % len(colors)])
    
    bp = ax4.boxplot(box_data, labels=box_labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax4.set_title('Distribution of Key Exploration Metrics')
    ax4.set_ylabel('Score')
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)
    
    # 5. Correlation matrix of metrics for each algorithm
    ax5 = plt.subplot(2, 3, 5)
    
    # Combine all data for correlation analysis
    all_data = {}
    for metric in metric_names:
        all_data[metric] = []
        for alg in algorithms:
            all_data[metric].extend(algorithm_metrics[alg][metric])
    
    correlation_matrix = np.corrcoef([all_data[metric] for metric in metric_names])
    
    im = ax5.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    ax5.set_xticks(range(len(metric_names)))
    ax5.set_yticks(range(len(metric_names)))
    ax5.set_xticklabels([metric_display_names[m][:10] for m in metric_names], rotation=45, ha='right')
    ax5.set_yticklabels([metric_display_names[m][:10] for m in metric_names])
    ax5.set_title('Exploration Metrics Correlation')
    
    # Add correlation values to the plot
    for i in range(len(metric_names)):
        for j in range(len(metric_names)):
            text = ax5.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                           ha="center", va="center", color="black", fontsize=8)
    
    plt.colorbar(im, ax=ax5, shrink=0.8)
    
    # 6. Summary statistics table
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('tight')
    ax6.axis('off')
    
    # Create summary table
    summary_data = []
    for alg in algorithms:
        row = [alg]
        for metric in ['exploration_diversity', 'exploration_efficiency', 'state_coverage', 'curiosity_effectiveness']:
            mean_val = np.mean(algorithm_metrics[alg][metric])
            std_val = np.std(algorithm_metrics[alg][metric])
            row.append(f'{mean_val:.3f}±{std_val:.3f}')
        summary_data.append(row)
    
    headers = ['Algorithm', 'Exploration\nDiversity', 'Exploration\nEfficiency', 'State\nCoverage', 'Curiosity\nEffectiveness']
    
    table = ax6.table(cellText=summary_data, colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Color code the table
    for i in range(len(algorithms)):
        for j in range(len(headers)):
            if j == 0:  # Algorithm name column
                table[(i+1, j)].set_facecolor(colors[i % len(colors)])
                table[(i+1, j)].set_alpha(0.3)
    
    ax6.set_title('Summary Statistics', y=0.9)
    
    plt.tight_layout()
    
    # Save the plot
    plot_path = save_path.replace('.json', f'_exploration_analysis_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Exploration analysis plot saved: {plot_path}")
    plt.close()
    
    return plot_path

def main():
    """Main function to run multi-environment comparison or analyze existing results"""
    import sys
    
    # Parse command line arguments
    enable_archive = "--baseline" not in sys.argv
    
    archive_mode = "I-GO-Explore" if enable_archive else "Baseline"
    print(f"Multi-Environment Algorithm Comparison - {archive_mode}")
    print("Choose an option:")
    print("1. Quick test (1 run, both environments)")
    print("2. Standard test (2 runs, both environments)")
    print("3. Thorough test (3 runs, both environments)")
    print("4. Simple Spread only")
    print("5. Predator-Prey only")
    print("6. Custom configuration")
    print("7. Analyze existing JSON results")
    print("8. Run experiments only (no analysis)")
    
    choice = input("Enter choice (1-8): ").strip()
    
    if choice == '1':
        compare_algorithms_multi_env(num_runs=1, enable_archive=enable_archive)
    elif choice == '2':
        compare_algorithms_multi_env(num_runs=2, enable_archive=enable_archive)
    elif choice == '3':
        compare_algorithms_multi_env(num_runs=3, enable_archive=enable_archive)
    elif choice == '4':
        compare_algorithms_multi_env(num_runs=2, environments=["simple_spread"], enable_archive=enable_archive)
    elif choice == '5':
        compare_algorithms_multi_env(num_runs=2, environments=["predator_prey"], enable_archive=enable_archive)
    elif choice == '6':
        num_runs = int(input("Number of runs per algorithm: "))
        env_choice = input("Environments (1=Simple Spread, 2=Predator-Prey, 3=Both): ")
        if env_choice == '1':
            envs = ["simple_spread"]
        elif env_choice == '2':
            envs = ["predator_prey"]
        else:
            envs = ["simple_spread", "predator_prey"]
        compare_algorithms_multi_env(num_runs=num_runs, environments=envs, enable_archive=enable_archive)
    elif choice == '7':
        json_path = input("Enter path to JSON results file: ").strip()
        if not json_path:
            # Show available JSON files in results directory
            results_dir = "results"
            if os.path.exists(results_dir):
                json_files = [f for f in os.listdir(results_dir) if f.endswith('.json') and 'multi_env_comparison' in f]
                if json_files:
                    print("\nAvailable JSON files:")
                    for i, file in enumerate(sorted(json_files), 1):
                        print(f"  {i}. {file}")
                    file_choice = input(f"Choose file (1-{len(json_files)}) or enter custom path: ").strip()
                    try:
                        file_idx = int(file_choice) - 1
                        if 0 <= file_idx < len(json_files):
                            json_path = os.path.join(results_dir, sorted(json_files)[file_idx])
                        else:
                            json_path = file_choice
                    except ValueError:
                        json_path = file_choice
                else:
                    print("No JSON files found in results directory.")
                    json_path = input("Enter full path to JSON file: ").strip()
            else:
                json_path = input("Enter full path to JSON file: ").strip()
        
        if json_path:
            try:
                analyze_existing_results(json_path)
            except Exception as e:
                print(f"Error analyzing results: {e}")
        else:
            print("No file specified.")
    elif choice == '8':
        print("Run experiments only mode:")
        num_runs = int(input("Number of runs per algorithm: "))
        env_choice = input("Environments (1=Simple Spread, 2=Predator-Prey, 3=Both): ")
        if env_choice == '1':
            envs = ["simple_spread"]
        elif env_choice == '2':
            envs = ["predator_prey"]
        else:
            envs = ["simple_spread", "predator_prey"]
        
        json_file = run_experiments_multi_env(num_runs=num_runs, environments=envs, enable_archive=enable_archive)
        print(f"\n✅ Experiments completed! Results saved to: {json_file}")
        print("You can later analyze these results using option 7.")
    else:
        print("Invalid choice. Running standard test...")
        compare_algorithms_multi_env(num_runs=2, enable_archive=enable_archive)

if __name__ == "__main__":
    main()
