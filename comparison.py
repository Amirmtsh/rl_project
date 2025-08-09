"""
I-GO-Explore Algorithm Comparison Framework
Compares MADDPG and PPO implementations of I-GO-Explore on Multi-Agent Environments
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

def compare_algorithms(num_runs=3, episodes=500, enable_archive=True, env_type="simple_spread"):
    """
    Compare I-GO-Explore with MADDPG vs PPO across multiple runs
    
    Args:
        num_runs (int): Number of independent runs for each algorithm
        episodes (int): Number of episodes per run
        enable_archive (bool): Whether to use I-GO-Explore archive system
        env_type (str): Environment type to test on
    """
    archive_str = "with I-GO-Explore" if enable_archive else "Baseline"
    print("="*70)
    print(f"ALGORITHM COMPARISON - {archive_str.upper()}")
    print(f"MADDPG vs PPO on {env_type} environment")
    print("="*70)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_results = {
        'timestamp': timestamp,
        'config': {
            'num_runs': num_runs,
            'episodes': episodes,
            'environment': env_type,
            'enable_archive': enable_archive,
            'archive_type': 'I-GO-Explore' if enable_archive else 'Baseline'
        },
        'maddpg_results': [],
        'ppo_results': []
    }
    
    # Run MADDPG experiments
    algorithm_label = f"MADDPG {'+ I-GO-Explore' if enable_archive else 'Baseline'}"
    print(f"\n🔵 Running {algorithm_label} ({num_runs} runs)...")
    for run in range(num_runs):
        print(f"\n--- MADDPG Run {run + 1}/{num_runs} ---")
        start_time = time.time()
        
        try:
            results = run_maddpg_igo_explore(
                env_type=env_type,
                save_results=False,
                experiment_name=f"maddpg_run_{run+1}",
                enable_archive=enable_archive
            )
            results['run_id'] = run + 1
            results['wall_time'] = time.time() - start_time
            comparison_results['maddpg_results'].append(results)
            
            # Quick summary
            final_rewards = results['episode_rewards'][-20:]  # Last 20 episodes
            avg_final_reward = np.mean([np.mean(ep_rew) for ep_rew in final_rewards])
            print(f"✅ MADDPG Run {run + 1} completed - Final Avg Reward: {avg_final_reward:.2f}")
            
        except Exception as e:
            print(f"❌ MADDPG Run {run + 1} failed: {e}")
            continue
    
    # Run PPO experiments
    algorithm_label = f"PPO {'+ I-GO-Explore' if enable_archive else 'Baseline'}"
    print(f"\n🟠 Running {algorithm_label} ({num_runs} runs)...")
    for run in range(num_runs):
        print(f"\n--- PPO Run {run + 1}/{num_runs} ---")
        start_time = time.time()
        
        try:
            results = run_ppo_igo_explore(
                env_type=env_type,
                save_results=False,
                experiment_name=f"ppo_run_{run+1}",
                enable_archive=enable_archive
            )
            results['run_id'] = run + 1
            results['wall_time'] = time.time() - start_time
            comparison_results['ppo_results'].append(results)
            
            # Quick summary
            final_rewards = results['episode_rewards'][-20:]  # Last 20 episodes
            avg_final_reward = np.mean([np.mean(ep_rew) for ep_rew in final_rewards])
            print(f"✅ PPO Run {run + 1} completed - Final Avg Reward: {avg_final_reward:.2f}")
            
        except Exception as e:
            print(f"❌ PPO Run {run + 1} failed: {e}")
            continue
    
    # Save comparison results
    os.makedirs('results', exist_ok=True)
    comparison_file = f'results/comparison_{timestamp}.json'
    with open(comparison_file, 'w') as f:
        json.dump(comparison_results, f, indent=2)
    
    print(f"\n💾 Results saved to: {comparison_file}")
    
    # Generate analysis and visualizations
    analysis = analyze_results(comparison_results)
    generate_comparison_plots(comparison_results, timestamp)
    generate_report(comparison_results, analysis, timestamp)
    
    return comparison_results, analysis

def analyze_results(comparison_results):
    """Analyze comparison results and compute statistics"""
    analysis = {
        'maddpg_stats': {},
        'ppo_stats': {},
        'comparison': {}
    }
    
    # Find global maximum exploration for fair comparison
    all_max_cells = []
    all_results = comparison_results.get('maddpg_results', []) + comparison_results.get('ppo_results', [])
    
    for result in all_results:
        unique_cells = result.get('unique_cells', [])
        if unique_cells:
            all_max_cells.append(max(unique_cells))
    
    global_max_cells = max(all_max_cells) if all_max_cells else 1
    
    # MADDPG Analysis
    if comparison_results['maddpg_results']:
        maddpg_final_rewards = []
        maddpg_training_times = []
        maddpg_archive_sizes = []
        maddpg_coverage = []
        maddpg_exploration_rate = []
        
        for result in comparison_results['maddpg_results']:
            # Final performance (average of last 20 episodes)
            final_episodes = result['episode_rewards'][-20:]
            avg_final = np.mean([np.mean(ep_rew) for ep_rew in final_episodes])
            maddpg_final_rewards.append(avg_final)
            
            maddpg_training_times.append(result['training_time'])
            
            # Archive and exploration metrics
            archive_size = result.get('archive_size', [])
            unique_cells = result.get('unique_cells', [])
            
            final_archive = archive_size[-1] if archive_size else 0
            maddpg_archive_sizes.append(final_archive)
            
            if unique_cells and archive_size:
                # Improved coverage calculation
                final_unique = unique_cells[-1] if unique_cells else 0
                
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
        
        analysis['maddpg_stats'] = {
            'final_reward_mean': np.mean(maddpg_final_rewards),
            'final_reward_std': np.std(maddpg_final_rewards),
            'training_time_mean': np.mean(maddpg_training_times),
            'training_time_std': np.std(maddpg_training_times),
            'archive_size_mean': np.mean(maddpg_archive_sizes),
            'archive_size_std': np.std(maddpg_archive_sizes),
            'exploration_efficiency_mean': np.mean(maddpg_coverage),
            'exploration_efficiency_std': np.std(maddpg_coverage),
            'exploration_rate_mean': np.mean(maddpg_exploration_rate),
            'exploration_rate_std': np.std(maddpg_exploration_rate),
            'num_runs': len(maddpg_final_rewards)
        }
    
    # PPO Analysis
    if comparison_results['ppo_results']:
        ppo_final_rewards = []
        ppo_training_times = []
        ppo_archive_sizes = []
        ppo_coverage = []
        ppo_exploration_rate = []
        
        for result in comparison_results['ppo_results']:
            # Final performance (average of last 20 episodes)
            final_episodes = result['episode_rewards'][-20:]
            avg_final = np.mean([np.mean(ep_rew) for ep_rew in final_episodes])
            ppo_final_rewards.append(avg_final)
            
            ppo_training_times.append(result['training_time'])
            
            # Archive and exploration metrics
            archive_size = result.get('archive_size', [])
            unique_cells = result.get('unique_cells', [])
            
            final_archive = archive_size[-1] if archive_size else 0
            ppo_archive_sizes.append(final_archive)
            
            if unique_cells and archive_size:
                # Improved coverage calculation
                final_unique = unique_cells[-1] if unique_cells else 0
                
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
        
        analysis['ppo_stats'] = {
            'final_reward_mean': np.mean(ppo_final_rewards),
            'final_reward_std': np.std(ppo_final_rewards),
            'training_time_mean': np.mean(ppo_training_times),
            'training_time_std': np.std(ppo_training_times),
            'archive_size_mean': np.mean(ppo_archive_sizes),
            'archive_size_std': np.std(ppo_archive_sizes),
            'exploration_efficiency_mean': np.mean(ppo_coverage),
            'exploration_efficiency_std': np.std(ppo_coverage),
            'exploration_rate_mean': np.mean(ppo_exploration_rate),
            'exploration_rate_std': np.std(ppo_exploration_rate),
            'num_runs': len(ppo_final_rewards)
        }
    
    # Comparison
    if analysis['maddpg_stats'] and analysis['ppo_stats']:
        analysis['comparison'] = {
            'reward_difference': analysis['ppo_stats']['final_reward_mean'] - analysis['maddpg_stats']['final_reward_mean'],
            'better_algorithm': 'PPO' if analysis['ppo_stats']['final_reward_mean'] > analysis['maddpg_stats']['final_reward_mean'] else 'MADDPG',
            'time_difference': analysis['ppo_stats']['training_time_mean'] - analysis['maddpg_stats']['training_time_mean'],
            'faster_algorithm': 'PPO' if analysis['ppo_stats']['training_time_mean'] < analysis['maddpg_stats']['training_time_mean'] else 'MADDPG',
            'efficiency_difference': analysis['ppo_stats']['exploration_efficiency_mean'] - analysis['maddpg_stats']['exploration_efficiency_mean'],
            'better_explorer': 'PPO' if analysis['ppo_stats']['exploration_efficiency_mean'] > analysis['maddpg_stats']['exploration_efficiency_mean'] else 'MADDPG',
            'rate_difference': analysis['ppo_stats']['exploration_rate_mean'] - analysis['maddpg_stats']['exploration_rate_mean'],
            'faster_explorer': 'PPO' if analysis['ppo_stats']['exploration_rate_mean'] > analysis['maddpg_stats']['exploration_rate_mean'] else 'MADDPG'
        }
    
    return analysis

def generate_comparison_plots(comparison_results, timestamp):
    """Generate visualization plots for the comparison"""
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('I-GO-Explore: MADDPG vs PPO Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Learning Curves
    ax1 = axes[0, 0]
    
    # MADDPG learning curves
    if comparison_results['maddpg_results']:
        for i, result in enumerate(comparison_results['maddpg_results']):
            episodes = result['episodes']
            rewards = [np.mean(ep_rew) for ep_rew in result['episode_rewards']]
            # Smooth the curve
            window = 20
            if len(rewards) >= window:
                smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ax1.plot(episodes[window-1:], smoothed, 'b-', alpha=0.7, linewidth=1)
    
    # PPO learning curves
    if comparison_results['ppo_results']:
        for i, result in enumerate(comparison_results['ppo_results']):
            episodes = result['episodes']
            rewards = [np.mean(ep_rew) for ep_rew in result['episode_rewards']]
            # Smooth the curve
            window = 20
            if len(rewards) >= window:
                smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ax1.plot(episodes[window-1:], smoothed, 'r-', alpha=0.7, linewidth=1)
    
    ax1.set_xlabel('Episodes')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Learning Curves')
    ax1.legend(['MADDPG', 'PPO'])
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Exploration Coverage Analysis
    ax2 = axes[0, 1]
    
    if comparison_results['maddpg_results'] and comparison_results['ppo_results']:
        # Calculate exploration efficiency metrics
        maddpg_metrics = []
        ppo_metrics = []
        
        # First, find the global maximum exploration across all runs for fair comparison
        all_max_cells = []
        all_results = comparison_results['maddpg_results'] + comparison_results['ppo_results']
        
        for result in all_results:
            unique_cells = result.get('unique_cells', [])
            if unique_cells:
                all_max_cells.append(max(unique_cells))
        
        global_max_cells = max(all_max_cells) if all_max_cells else 1
        
        # Calculate coverage metrics for MADDPG
        for result in comparison_results['maddpg_results']:
            unique_cells = result.get('unique_cells', [])
            archive_size = result.get('archive_size', [])
            
            if unique_cells and archive_size:
                # Coverage efficiency: unique cells per archive state
                final_unique = unique_cells[-1] if unique_cells else 0
                final_archive = archive_size[-1] if archive_size else 1
                
                # Normalize by global maximum and penalize large archives
                coverage_efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                maddpg_metrics.append(min(coverage_efficiency, 1.0))
            else:
                maddpg_metrics.append(0)
        
        # Calculate coverage metrics for PPO
        for result in comparison_results['ppo_results']:
            unique_cells = result.get('unique_cells', [])
            archive_size = result.get('archive_size', [])
            
            if unique_cells and archive_size:
                final_unique = unique_cells[-1] if unique_cells else 0
                final_archive = archive_size[-1] if archive_size else 1
                
                coverage_efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                ppo_metrics.append(min(coverage_efficiency, 1.0))
            else:
                ppo_metrics.append(0)
        
        # Create box plot for exploration efficiency
        if maddpg_metrics and ppo_metrics:
            ax2.boxplot([maddpg_metrics, ppo_metrics], labels=['MADDPG', 'PPO'])
            ax2.set_ylabel('Exploration Efficiency')
            ax2.set_title('Exploration Coverage Efficiency')
            ax2.grid(True, alpha=0.3)
            
            # Add mean values as text
            maddpg_mean = np.mean(maddpg_metrics)
            ppo_mean = np.mean(ppo_metrics)
            ax2.text(1, maddpg_mean + 0.05, f'μ={maddpg_mean:.3f}', 
                    ha='center', va='bottom', fontsize=9, weight='bold')
            ax2.text(2, ppo_mean + 0.05, f'μ={ppo_mean:.3f}', 
                    ha='center', va='bottom', fontsize=9, weight='bold')
    
    # Plot 3: Archive Growth
    ax3 = axes[1, 0]
    
    if comparison_results['maddpg_results']:
        for result in comparison_results['maddpg_results']:
            episodes = result['episodes']
            archive_sizes = result['archive_size']
            ax3.plot(episodes, archive_sizes, 'b-', alpha=0.7, linewidth=1)
    
    if comparison_results['ppo_results']:
        for result in comparison_results['ppo_results']:
            episodes = result['episodes']
            archive_sizes = result['archive_size']
            ax3.plot(episodes, archive_sizes, 'r-', alpha=0.7, linewidth=1)
    
    ax3.set_xlabel('Episodes')
    ax3.set_ylabel('Archive Size')
    ax3.set_title('Archive Growth Over Time')
    ax3.legend(['MADDPG', 'PPO'])
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Training Time Comparison
    ax4 = axes[1, 1]
    
    if comparison_results['maddpg_results'] and comparison_results['ppo_results']:
        maddpg_times = [result['training_time'] for result in comparison_results['maddpg_results']]
        ppo_times = [result['training_time'] for result in comparison_results['ppo_results']]
        
        ax4.bar(['MADDPG', 'PPO'], [np.mean(maddpg_times), np.mean(ppo_times)], 
                yerr=[np.std(maddpg_times), np.std(ppo_times)], 
                color=['blue', 'red'], alpha=0.7, capsize=5)
        ax4.set_ylabel('Training Time (seconds)')
        ax4.set_title('Training Time Comparison')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'results/comparison_plots_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"📊 Plots saved to: {plot_file}")
    plt.close()

def generate_report(comparison_results, analysis, timestamp):
    """Generate a comprehensive text report"""
    report_file = f'results/comparison_report_{timestamp}.txt'
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("I-GO-EXPLORE ALGORITHM COMPARISON REPORT\n")
        f.write("MADDPG vs PPO on Multi-Agent Particle Environment\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Generated: {comparison_results['timestamp']}\n")
        f.write(f"Environment: {comparison_results['config']['environment']}\n")
        f.write(f"Number of runs per algorithm: {comparison_results['config']['num_runs']}\n")
        f.write(f"Episodes per run: {comparison_results['config']['episodes']}\n\n")
        
        # MADDPG Results
        f.write("MADDPG + I-GO-EXPLORE RESULTS:\n")
        f.write("-" * 40 + "\n")
        if analysis['maddpg_stats']:
            stats = analysis['maddpg_stats']
            f.write(f"Final Reward: {stats['final_reward_mean']:.3f} ± {stats['final_reward_std']:.3f}\n")
            f.write(f"Training Time: {stats['training_time_mean']:.1f} ± {stats['training_time_std']:.1f} seconds\n")
            f.write(f"Archive Size: {stats['archive_size_mean']:.1f} ± {stats['archive_size_std']:.1f} states\n")
            f.write(f"Exploration Efficiency: {stats['exploration_efficiency_mean']:.3f} ± {stats['exploration_efficiency_std']:.3f}\n")
            f.write(f"Exploration Rate: {stats['exploration_rate_mean']:.2f} ± {stats['exploration_rate_std']:.2f} cells/episode\n")
            f.write(f"Successful Runs: {stats['num_runs']}\n\n")
        else:
            f.write("No successful runs\n\n")
        
        # PPO Results
        f.write("PPO + I-GO-EXPLORE RESULTS:\n")
        f.write("-" * 40 + "\n")
        if analysis['ppo_stats']:
            stats = analysis['ppo_stats']
            f.write(f"Final Reward: {stats['final_reward_mean']:.3f} ± {stats['final_reward_std']:.3f}\n")
            f.write(f"Training Time: {stats['training_time_mean']:.1f} ± {stats['training_time_std']:.1f} seconds\n")
            f.write(f"Archive Size: {stats['archive_size_mean']:.1f} ± {stats['archive_size_std']:.1f} states\n")
            f.write(f"Exploration Efficiency: {stats['exploration_efficiency_mean']:.3f} ± {stats['exploration_efficiency_std']:.3f}\n")
            f.write(f"Exploration Rate: {stats['exploration_rate_mean']:.2f} ± {stats['exploration_rate_std']:.2f} cells/episode\n")
            f.write(f"Successful Runs: {stats['num_runs']}\n\n")
        else:
            f.write("No successful runs\n\n")
        
        # Comparison
        if analysis['comparison']:
            f.write("COMPARATIVE ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            comp = analysis['comparison']
            f.write(f"Performance Winner: {comp['better_algorithm']}\n")
            f.write(f"Reward Difference: {comp['reward_difference']:.3f}\n")
            f.write(f"Speed Winner: {comp['faster_algorithm']}\n")
            f.write(f"Time Difference: {comp['time_difference']:.1f} seconds\n")
            f.write(f"Exploration Winner: {comp['better_explorer']}\n")
            f.write(f"Efficiency Difference: {comp['efficiency_difference']:.3f}\n")
            f.write(f"Exploration Rate Winner: {comp['faster_explorer']}\n")
            f.write(f"Rate Difference: {comp['rate_difference']:.2f} cells/episode\n\n")
        
        # Key Insights
        f.write("KEY INSIGHTS:\n")
        f.write("-" * 40 + "\n")
        f.write("1. I-GO-Explore Algorithm Performance:\n")
        f.write("   - Both algorithms successfully implement archive-based exploration\n")
        f.write("   - Intrinsic curiosity drives state space exploration\n")
        f.write("   - Archive sampling provides diverse starting states\n\n")
        
        f.write("2. Multi-Agent Environment Challenges:\n")
        f.write("   - Coordination between agents affects exploration efficiency\n")
        f.write("   - State archive captures joint agent configurations\n")
        f.write("   - Intrinsic motivation helps overcome sparse rewards\n\n")
        
        f.write("3. Algorithm Comparison:\n")
        if analysis['comparison']:
            if analysis['comparison']['better_algorithm'] == 'PPO':
                f.write("   - PPO shows better final performance\n")
                f.write("   - Actor-critic with advantages may suit this environment\n")
            else:
                f.write("   - MADDPG shows better final performance\n")
                f.write("   - Centralized training helps coordination\n")
            
            if analysis['comparison']['faster_algorithm'] == 'PPO':
                f.write("   - PPO trains faster per episode\n")
            else:
                f.write("   - MADDPG trains faster per episode\n")
        
        f.write("\n4. Implementation Notes:\n")
        f.write("   - Both algorithms use discrete action spaces\n")
        f.write("   - Intrinsic Curiosity Module (ICM) enhances exploration\n")
        f.write("   - Archive temperature controls exploration/exploitation\n")
        f.write("   - State discretization manages archive growth\n")
    
    print(f"📄 Report saved to: {report_file}")

def main():
    """Main function to run the comparison"""
    import sys
    
    # Parse command line arguments
    env_type = "simple_spread"
    enable_archive = True
    
    if len(sys.argv) > 1:
        env_type = sys.argv[1]
    if "--baseline" in sys.argv:
        enable_archive = False
    
    archive_mode = "I-GO-Explore" if enable_archive else "Baseline"
    print(f"Algorithm Comparison - {archive_mode}")
    print(f"Environment: {env_type}")
    print("Choose an option:")
    print("1. Quick comparison (1 run each)")
    print("2. Standard comparison (3 runs each)")
    print("3. Thorough comparison (5 runs each)")
    print("4. Custom comparison")
    print("5. Run only MADDPG")
    print("6. Run only PPO")
    
    choice = input("Enter choice (1-6): ").strip()
    
    if choice == '1':
        compare_algorithms(num_runs=1, episodes=200, enable_archive=enable_archive, env_type=env_type)
    elif choice == '2':
        compare_algorithms(num_runs=3, episodes=500, enable_archive=enable_archive, env_type=env_type)
    elif choice == '3':
        compare_algorithms(num_runs=5, episodes=500, enable_archive=enable_archive, env_type=env_type)
    elif choice == '4':
        num_runs = int(input("Number of runs per algorithm: "))
        episodes = int(input("Episodes per run: "))
        compare_algorithms(num_runs=num_runs, episodes=episodes, enable_archive=enable_archive, env_type=env_type)
    elif choice == '5':
        run_maddpg_igo_explore(env_type=env_type, enable_archive=enable_archive)
    elif choice == '6':
        run_ppo_igo_explore(env_type=env_type, enable_archive=enable_archive)
    else:
        print("Invalid choice. Running standard comparison...")
        compare_algorithms(num_runs=3, episodes=500, enable_archive=enable_archive, env_type=env_type)

if __name__ == "__main__":
    main()
