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

def compare_algorithms_multi_env(num_runs=2, environments=["simple_spread", "predator_prey"]):
    """
    Compare I-GO-Explore with MADDPG vs PPO across multiple environments
    
    Args:
        num_runs (int): Number of independent runs for each algorithm
        environments (list): List of environments to test
    """
    print("="*80)
    print("MULTI-ENVIRONMENT I-GO-EXPLORE ALGORITHM COMPARISON")
    print("MADDPG vs PPO on Multiple Multi-Agent Environments")
    print("="*80)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_results = {
        'timestamp': timestamp,
        'config': {
            'num_runs': num_runs,
            'environments': environments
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
        print(f"\n🔵 Running MADDPG + I-GO-Explore on {env_type} ({num_runs} runs)...")
        for run in range(num_runs):
            print(f"\n--- MADDPG Run {run + 1}/{num_runs} on {env_type} ---")
            start_time = time.time()
            
            try:
                results = run_maddpg_igo_explore(
                    env_type=env_type,
                    save_results=False,
                    experiment_name=f"maddpg_{env_type}_run_{run+1}"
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
        print(f"\n🟠 Running PPO + I-GO-Explore on {env_type} ({num_runs} runs)...")
        for run in range(num_runs):
            print(f"\n--- PPO Run {run + 1}/{num_runs} on {env_type} ---")
            start_time = time.time()
            
            try:
                results = run_ppo_igo_explore(
                    env_type=env_type,
                    save_results=False,
                    experiment_name=f"ppo_{env_type}_run_{run+1}"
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
    with open(comparison_file, 'w') as f:
        json.dump(comparison_results, f, indent=2)
    
    print(f"\n💾 Results saved to: {comparison_file}")
    
    # Generate analysis and visualizations
    analysis = analyze_multi_env_results(comparison_results)
    generate_multi_env_plots(comparison_results, timestamp)
    generate_multi_env_report(comparison_results, analysis, timestamp)
    
    return comparison_results, analysis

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
                
                # Improved exploration metrics
                unique_cells = result.get('unique_cells', [])
                archive_size = result.get('archive_size', [])
                
                if unique_cells and archive_size:
                    final_unique = unique_cells[-1] if unique_cells else 0
                    final_archive = archive_size[-1] if archive_size else 1
                    
                    # Coverage efficiency: balance between unique cells and archive efficiency
                    coverage_efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                    maddpg_coverage.append(min(coverage_efficiency, 1.0))
                    
                    # Exploration rate: unique cells per episode
                    episodes = len(unique_cells)
                    exploration_rate = final_unique / max(episodes, 1)
                    maddpg_exploration_rate.append(exploration_rate)
                else:
                    maddpg_coverage.append(0)
                    maddpg_exploration_rate.append(0)
            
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
                
                # Improved exploration metrics
                unique_cells = result.get('unique_cells', [])
                archive_size = result.get('archive_size', [])
                
                if unique_cells and archive_size:
                    final_unique = unique_cells[-1] if unique_cells else 0
                    final_archive = archive_size[-1] if archive_size else 1
                    
                    # Coverage efficiency: balance between unique cells and archive efficiency
                    coverage_efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                    ppo_coverage.append(min(coverage_efficiency, 1.0))
                    
                    # Exploration rate: unique cells per episode
                    episodes = len(unique_cells)
                    exploration_rate = final_unique / max(episodes, 1)
                    ppo_exploration_rate.append(exploration_rate)
                else:
                    ppo_coverage.append(0)
                    ppo_exploration_rate.append(0)
            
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
        
        # Plot 2: Exploration Efficiency Comparison for this environment
        ax2 = axes[1, i]
        
        if env_results['maddpg_results'] and env_results['ppo_results']:
            maddpg_coverage = []
            ppo_coverage = []
            
            # Find global maximum for this environment
            all_max_cells = []
            all_results = env_results['maddpg_results'] + env_results['ppo_results']
            
            for result in all_results:
                unique_cells = result.get('unique_cells', [])
                if unique_cells:
                    all_max_cells.append(max(unique_cells))
            
            global_max_cells = max(all_max_cells) if all_max_cells else 1
            
            for result in env_results['maddpg_results']:
                unique_cells = result.get('unique_cells', [])
                archive_size = result.get('archive_size', [])
                
                if unique_cells and archive_size:
                    final_unique = unique_cells[-1] if unique_cells else 0
                    final_archive = archive_size[-1] if archive_size else 1
                    
                    # Coverage efficiency: balance between unique cells and archive efficiency
                    coverage_efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                    maddpg_coverage.append(min(coverage_efficiency, 1.0))
                else:
                    maddpg_coverage.append(0)
            
            for result in env_results['ppo_results']:
                unique_cells = result.get('unique_cells', [])
                archive_size = result.get('archive_size', [])
                
                if unique_cells and archive_size:
                    final_unique = unique_cells[-1] if unique_cells else 0
                    final_archive = archive_size[-1] if archive_size else 1
                    
                    # Coverage efficiency: balance between unique cells and archive efficiency
                    coverage_efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                    ppo_coverage.append(min(coverage_efficiency, 1.0))
                else:
                    ppo_coverage.append(0)
            
            ax2.boxplot([maddpg_coverage, ppo_coverage], labels=['MADDPG', 'PPO'])
            ax2.set_ylabel('Exploration Efficiency')
            ax2.set_title(f'Efficiency: {env_type.replace("_", " ").title()}')
            ax2.set_ylim(0, 1.1)
            ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'results/multi_env_comparison_plots_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"📊 Multi-environment plots saved to: {plot_file}")
    plt.close()

def generate_multi_env_report(comparison_results, analysis, timestamp):
    """Generate comprehensive multi-environment text report"""
    report_file = f'results/multi_env_comparison_report_{timestamp}.txt'
    
    with open(report_file, 'w') as f:
        f.write("="*100 + "\n")
        f.write("MULTI-ENVIRONMENT I-GO-EXPLORE ALGORITHM COMPARISON REPORT\n")
        f.write("MADDPG vs PPO across Multiple Multi-Agent Environments\n")
        f.write("="*100 + "\n\n")
        
        f.write(f"Generated: {comparison_results['timestamp']}\n")
        f.write(f"Environments tested: {', '.join(comparison_results['config']['environments'])}\n")
        f.write(f"Runs per algorithm per environment: {comparison_results['config']['num_runs']}\n\n")
        
        # Environment-specific results
        for env_type in comparison_results['config']['environments']:
            env_analysis = analysis['by_environment'].get(env_type, {})
            env_info = comparison_results['results_by_env'][env_type]
            
            f.write(f"ENVIRONMENT: {env_type.upper().replace('_', ' ')}\n")
            f.write("="*60 + "\n")
            
            # Get environment description from first result
            if env_info['maddpg_results']:
                env_desc = env_info['maddpg_results'][0]['environment']
                f.write(f"Description: {env_desc['description']}\n")
                f.write(f"Observation Type: {env_desc['observation_type']}\n")
                f.write(f"Reward Structure: {env_desc['reward_structure']}\n")
                f.write(f"Key Challenges: {', '.join(env_desc['challenges'])}\n\n")
            
            # MADDPG Results
            f.write("MADDPG + I-GO-EXPLORE:\n")
            f.write("-" * 30 + "\n")
            if env_analysis.get('maddpg_stats'):
                stats = env_analysis['maddpg_stats']
                f.write(f"Final Reward: {stats['final_reward_mean']:.3f} ± {stats['final_reward_std']:.3f}\n")
                f.write(f"Training Time: {stats['training_time_mean']:.1f} seconds\n")
                f.write(f"Archive Size: {stats['archive_size_mean']:.1f} states\n")
                f.write(f"Exploration Efficiency: {stats['exploration_efficiency_mean']:.3f} ± {stats['exploration_efficiency_std']:.3f}\n")
                f.write(f"Exploration Rate: {stats['exploration_rate_mean']:.2f} ± {stats['exploration_rate_std']:.2f} cells/episode\n")
                f.write(f"Successful Runs: {stats['num_runs']}\n\n")
            else:
                f.write("No successful runs\n\n")
            
            # PPO Results
            f.write("PPO + I-GO-EXPLORE:\n")
            f.write("-" * 30 + "\n")
            if env_analysis.get('ppo_stats'):
                stats = env_analysis['ppo_stats']
                f.write(f"Final Reward: {stats['final_reward_mean']:.3f} ± {stats['final_reward_std']:.3f}\n")
                f.write(f"Training Time: {stats['training_time_mean']:.1f} seconds\n")
                f.write(f"Archive Size: {stats['archive_size_mean']:.1f} states\n")
                f.write(f"Exploration Efficiency: {stats['exploration_efficiency_mean']:.3f} ± {stats['exploration_efficiency_std']:.3f}\n")
                f.write(f"Exploration Rate: {stats['exploration_rate_mean']:.2f} ± {stats['exploration_rate_std']:.2f} cells/episode\n")
                f.write(f"Successful Runs: {stats['num_runs']}\n\n")
            else:
                f.write("No successful runs\n\n")
            
            # Environment Comparison
            if env_analysis.get('comparison'):
                comp = env_analysis['comparison']
                f.write("ENVIRONMENT-SPECIFIC COMPARISON:\n")
                f.write("-" * 30 + "\n")
                f.write(f"Performance Winner: {comp['better_algorithm']}\n")
                f.write(f"Performance Difference: {comp['reward_difference']:.3f}\n")
                f.write(f"Performance Ratio (PPO/MADDPG): {comp['performance_ratio']:.3f}\n")
                f.write(f"Exploration Winner: {comp['better_explorer']}\n")
                f.write(f"Efficiency Difference: {comp['efficiency_difference']:.3f}\n")
                f.write(f"Rate Winner: {comp['faster_explorer']}\n")
                f.write(f"Rate Difference: {comp['rate_difference']:.2f} cells/episode\n\n")
            
        # Cross-Environment Analysis
        f.write("CROSS-ENVIRONMENT ANALYSIS:\n")
        f.write("="*60 + "\n")
        cross_analysis = analysis['cross_environment']
        f.write(f"MADDPG Average Performance: {cross_analysis['maddpg_avg_performance']:.3f}\n")
        f.write(f"PPO Average Performance: {cross_analysis['ppo_avg_performance']:.3f}\n")
        f.write(f"MADDPG Consistency (std): {cross_analysis['maddpg_consistency']:.3f}\n")
        f.write(f"PPO Consistency (std): {cross_analysis['ppo_consistency']:.3f}\n\n")
        
        robustness = analysis['algorithm_robustness']
        f.write(f"Most Consistent Algorithm: {robustness['most_consistent']}\n")
        f.write(f"Best Overall Performance: {robustness['best_overall']}\n\n")
        
        # Key Insights
        f.write("KEY INSIGHTS:\n")
        f.write("="*60 + "\n")
        f.write("1. Environment Adaptability:\n")
        for env_type in comparison_results['config']['environments']:
            env_analysis = analysis['by_environment'].get(env_type, {})
            if env_analysis.get('comparison'):
                winner = env_analysis['comparison']['better_algorithm']
                f.write(f"   - {env_type.replace('_', ' ').title()}: {winner} performs better\n")
        
        f.write("\n2. Algorithm Characteristics:\n")
        if robustness['most_consistent'] == robustness['best_overall']:
            f.write(f"   - {robustness['best_overall']} shows both best performance and consistency\n")
        else:
            f.write(f"   - {robustness['best_overall']} has best overall performance\n")
            f.write(f"   - {robustness['most_consistent']} shows more consistent performance\n")
        
        f.write("\n3. Environment-Specific Observations:\n")
        f.write("   - Simple Spread: Tests coordination in dense reward environment\n")
        f.write("   - Predator-Prey: Tests adaptation to sparse rewards and partial observability\n")
        f.write("   - I-GO-Explore archive mechanism adapts to both reward structures\n")
        
        f.write("\n4. Implementation Insights:\n")
        f.write("   - Both algorithms benefit from intrinsic curiosity in sparse environments\n")
        f.write("   - Archive-based exploration provides consistent exploration across environments\n")
        f.write("   - Multi-environment testing reveals algorithm robustness\n")
    
    print(f"📄 Multi-environment report saved to: {report_file}")

def main():
    """Main function to run multi-environment comparison"""
    print("Multi-Environment I-GO-Explore Algorithm Comparison")
    print("Choose an option:")
    print("1. Quick test (1 run, both environments)")
    print("2. Standard test (2 runs, both environments)")
    print("3. Thorough test (3 runs, both environments)")
    print("4. Simple Spread only")
    print("5. Predator-Prey only")
    print("6. Custom configuration")
    
    choice = input("Enter choice (1-6): ").strip()
    
    if choice == '1':
        compare_algorithms_multi_env(num_runs=1)
    elif choice == '2':
        compare_algorithms_multi_env(num_runs=2)
    elif choice == '3':
        compare_algorithms_multi_env(num_runs=3)
    elif choice == '4':
        compare_algorithms_multi_env(num_runs=2, environments=["simple_spread"])
    elif choice == '5':
        compare_algorithms_multi_env(num_runs=2, environments=["predator_prey"])
    elif choice == '6':
        num_runs = int(input("Number of runs per algorithm: "))
        env_choice = input("Environments (1=Simple Spread, 2=Predator-Prey, 3=Both): ")
        if env_choice == '1':
            envs = ["simple_spread"]
        elif env_choice == '2':
            envs = ["predator_prey"]
        else:
            envs = ["simple_spread", "predator_prey"]
        compare_algorithms_multi_env(num_runs=num_runs, environments=envs)
    else:
        print("Invalid choice. Running standard test...")
        compare_algorithms_multi_env(num_runs=2)

if __name__ == "__main__":
    main()
