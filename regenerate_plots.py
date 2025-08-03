"""
Regenerate Comparison Plots from Existing Run Files
Takes a specific experimental run file and generates updated plots with improved exploration metrics
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import sys

def load_run_file(file_path):
    """Load a specific experimental run file"""
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return None
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        print(f"✅ Successfully loaded: {file_path}")
        return data
    except Exception as e:
        print(f"❌ Failed to load {file_path}: {e}")
        return None

def calculate_improved_metrics(results):
    """Calculate improved exploration metrics for the run data"""
    print("\n📊 Calculating improved exploration metrics...")
    
    # Find global maximum across all runs and algorithms
    all_max_cells = []
    
    # Check if it's single or multi-environment
    if 'results_by_env' in results:
        # Multi-environment format
        for env_name, env_data in results['results_by_env'].items():
            for algo_results in [env_data.get('maddpg_results', []), env_data.get('ppo_results', [])]:
                for run in algo_results:
                    unique_cells = run.get('unique_cells', [])
                    if unique_cells:
                        all_max_cells.append(max(unique_cells))
    else:
        # Single-environment format
        for algo_results in [results.get('maddpg_results', []), results.get('ppo_results', [])]:
            for run in algo_results:
                unique_cells = run.get('unique_cells', [])
                if unique_cells:
                    all_max_cells.append(max(unique_cells))
    
    global_max_cells = max(all_max_cells) if all_max_cells else 1
    print(f"   Global maximum cells discovered: {global_max_cells}")
    
    return global_max_cells

def generate_single_env_plots(results, global_max_cells, timestamp):
    """Generate plots for single-environment comparison"""
    print("\n📈 Generating single-environment comparison plots...")
    
    maddpg_results = results.get('maddpg_results', [])
    ppo_results = results.get('ppo_results', [])
    
    if not maddpg_results and not ppo_results:
        print("❌ No algorithm results found")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('I-GO-Explore: MADDPG vs PPO Comparison (Regenerated)', fontsize=16, fontweight='bold')
    
    # Plot 1: Learning Curves
    ax1 = axes[0, 0]
    
    if maddpg_results:
        for i, result in enumerate(maddpg_results):
            episodes = result.get('episodes', range(len(result.get('episode_rewards', []))))
            rewards = [np.mean(ep_rew) for ep_rew in result.get('episode_rewards', [])]
            if len(rewards) > 20:
                window = 20
                smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ax1.plot(episodes[window-1:], smoothed, 'b-', alpha=0.7, linewidth=1, label='MADDPG' if i == 0 else "")
    
    if ppo_results:
        for i, result in enumerate(ppo_results):
            episodes = result.get('episodes', range(len(result.get('episode_rewards', []))))
            rewards = [np.mean(ep_rew) for ep_rew in result.get('episode_rewards', [])]
            if len(rewards) > 20:
                window = 20
                smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ax1.plot(episodes[window-1:], smoothed, 'r-', alpha=0.7, linewidth=1, label='PPO' if i == 0 else "")
    
    ax1.set_xlabel('Episodes')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Learning Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Improved Exploration Efficiency
    ax2 = axes[0, 1]
    
    maddpg_metrics = []
    ppo_metrics = []
    
    for result in maddpg_results:
        unique_cells = result.get('unique_cells', [])
        archive_size = result.get('archive_size', [])
        
        if unique_cells and archive_size:
            final_unique = unique_cells[-1]
            final_archive = archive_size[-1]
            
            # Improved exploration efficiency
            efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
            maddpg_metrics.append(min(efficiency, 1.0))
        else:
            maddpg_metrics.append(0)
    
    for result in ppo_results:
        unique_cells = result.get('unique_cells', [])
        archive_size = result.get('archive_size', [])
        
        if unique_cells and archive_size:
            final_unique = unique_cells[-1]
            final_archive = archive_size[-1]
            
            # Improved exploration efficiency
            efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
            ppo_metrics.append(min(efficiency, 1.0))
        else:
            ppo_metrics.append(0)
    
    if maddpg_metrics and ppo_metrics:
        ax2.boxplot([maddpg_metrics, ppo_metrics], labels=['MADDPG', 'PPO'])
        ax2.set_ylabel('Exploration Efficiency')
        ax2.set_title('Exploration Efficiency (Improved Metric)')
        ax2.grid(True, alpha=0.3)
        
        # Add mean values
        maddpg_mean = np.mean(maddpg_metrics)
        ppo_mean = np.mean(ppo_metrics)
        ax2.text(1, maddpg_mean + 0.05, f'μ={maddpg_mean:.3f}', 
                ha='center', va='bottom', fontsize=9, weight='bold')
        ax2.text(2, ppo_mean + 0.05, f'μ={ppo_mean:.3f}', 
                ha='center', va='bottom', fontsize=9, weight='bold')
        
        print(f"   MADDPG Exploration Efficiency: {maddpg_mean:.3f} ± {np.std(maddpg_metrics):.3f}")
        print(f"   PPO Exploration Efficiency: {ppo_mean:.3f} ± {np.std(ppo_metrics):.3f}")
    
    # Plot 3: Archive Growth
    ax3 = axes[1, 0]
    
    for result in maddpg_results:
        episodes = result.get('episodes', range(len(result.get('archive_size', []))))
        archive_sizes = result.get('archive_size', [])
        if archive_sizes:
            ax3.plot(episodes, archive_sizes, 'b-', alpha=0.7, linewidth=1)
    
    for result in ppo_results:
        episodes = result.get('episodes', range(len(result.get('archive_size', []))))
        archive_sizes = result.get('archive_size', [])
        if archive_sizes:
            ax3.plot(episodes, archive_sizes, 'r-', alpha=0.7, linewidth=1)
    
    ax3.set_xlabel('Episodes')
    ax3.set_ylabel('Archive Size')
    ax3.set_title('Archive Growth Over Time')
    ax3.legend(['MADDPG', 'PPO'])
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Training Time Comparison
    ax4 = axes[1, 1]
    
    if maddpg_results and ppo_results:
        maddpg_times = [result.get('training_time', 0) for result in maddpg_results]
        ppo_times = [result.get('training_time', 0) for result in ppo_results]
        
        ax4.bar(['MADDPG', 'PPO'], [np.mean(maddpg_times), np.mean(ppo_times)], 
                yerr=[np.std(maddpg_times), np.std(ppo_times)], 
                color=['blue', 'red'], alpha=0.7, capsize=5)
        ax4.set_ylabel('Training Time (seconds)')
        ax4.set_title('Training Time Comparison')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plot_file = f'results/regenerated_comparison_plots_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✅ Single-environment plots saved to: {plot_file}")
    plt.close()

def generate_multi_env_plots(results, timestamp):
    """Generate plots for multi-environment comparison"""
    print("\n📈 Generating multi-environment comparison plots...")
    
    environments = list(results['results_by_env'].keys())
    n_envs = len(environments)
    
    fig, axes = plt.subplots(2, n_envs, figsize=(6*n_envs, 12))
    if n_envs == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle('Multi-Environment I-GO-Explore: MADDPG vs PPO (Regenerated)', fontsize=16, fontweight='bold')
    
    for i, env_type in enumerate(environments):
        env_results = results['results_by_env'][env_type]
        
        print(f"   Processing environment: {env_type}")
        
        # Calculate global maximum for this environment
        all_max_cells = []
        all_results = env_results.get('maddpg_results', []) + env_results.get('ppo_results', [])
        
        for result in all_results:
            unique_cells = result.get('unique_cells', [])
            if unique_cells:
                all_max_cells.append(max(unique_cells))
        
        global_max_cells = max(all_max_cells) if all_max_cells else 1
        
        # Plot 1: Learning Curves
        ax1 = axes[0, i]
        
        maddpg_results = env_results.get('maddpg_results', [])
        ppo_results = env_results.get('ppo_results', [])
        
        for result in maddpg_results:
            episodes = result.get('episodes', range(len(result.get('episode_rewards', []))))
            rewards = [np.mean(ep_rew) for ep_rew in result.get('episode_rewards', [])]
            if len(rewards) > 20:
                window = min(20, len(rewards)//5)
                if window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    ax1.plot(episodes[window-1:], smoothed, 'b-', alpha=0.7, linewidth=1)
        
        for result in ppo_results:
            episodes = result.get('episodes', range(len(result.get('episode_rewards', []))))
            rewards = [np.mean(ep_rew) for ep_rew in result.get('episode_rewards', [])]
            if len(rewards) > 20:
                window = min(20, len(rewards)//5)
                if window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    ax1.plot(episodes[window-1:], smoothed, 'r-', alpha=0.7, linewidth=1)
        
        ax1.set_xlabel('Episodes')
        ax1.set_ylabel('Average Reward')
        ax1.set_title(f'Learning: {env_type.replace("_", " ").title()}')
        ax1.legend(['MADDPG', 'PPO'])
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Improved Exploration Efficiency
        ax2 = axes[1, i]
        
        maddpg_metrics = []
        ppo_metrics = []
        
        for result in maddpg_results:
            unique_cells = result.get('unique_cells', [])
            archive_size = result.get('archive_size', [])
            
            if unique_cells and archive_size:
                final_unique = unique_cells[-1]
                final_archive = archive_size[-1]
                
                # Improved exploration efficiency
                efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                maddpg_metrics.append(min(efficiency, 1.0))
            else:
                maddpg_metrics.append(0)
        
        for result in ppo_results:
            unique_cells = result.get('unique_cells', [])
            archive_size = result.get('archive_size', [])
            
            if unique_cells and archive_size:
                final_unique = unique_cells[-1]
                final_archive = archive_size[-1]
                
                # Improved exploration efficiency
                efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                ppo_metrics.append(min(efficiency, 1.0))
            else:
                ppo_metrics.append(0)
        
        if maddpg_metrics and ppo_metrics:
            ax2.boxplot([maddpg_metrics, ppo_metrics], labels=['MADDPG', 'PPO'])
            ax2.set_ylabel('Exploration Efficiency')
            ax2.set_title(f'Efficiency: {env_type.replace("_", " ").title()}')
            ax2.set_ylim(0, 1.1)
            ax2.grid(True, alpha=0.3)
            
            # Print metrics for this environment
            maddpg_mean = np.mean(maddpg_metrics)
            ppo_mean = np.mean(ppo_metrics)
            print(f"     {env_type} - MADDPG: {maddpg_mean:.3f}, PPO: {ppo_mean:.3f}")
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plot_file = f'results/regenerated_multi_env_plots_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✅ Multi-environment plots saved to: {plot_file}")
    plt.close()

def generate_analysis_report(results, global_max_cells, timestamp):
    """Generate a detailed analysis report"""
    print("\n📄 Generating analysis report...")
    
    report_file = f'results/regenerated_analysis_{timestamp}.txt'
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("REGENERATED COMPARISON ANALYSIS WITH IMPROVED METRICS\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Original timestamp: {results.get('timestamp', 'unknown')}\n")
        f.write(f"Global maximum cells: {global_max_cells}\n\n")
        
        # Determine if single or multi-environment
        if 'results_by_env' in results:
            f.write("MULTI-ENVIRONMENT ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            
            for env_name, env_data in results['results_by_env'].items():
                f.write(f"\nEnvironment: {env_name.upper()}\n")
                f.write("-" * 20 + "\n")
                
                maddpg_results = env_data.get('maddpg_results', [])
                ppo_results = env_data.get('ppo_results', [])
                
                # Calculate environment-specific global max
                env_max_cells = []
                for result in maddpg_results + ppo_results:
                    unique_cells = result.get('unique_cells', [])
                    if unique_cells:
                        env_max_cells.append(max(unique_cells))
                env_global_max = max(env_max_cells) if env_max_cells else 1
                
                for algo_name, algo_results in [('MADDPG', maddpg_results), ('PPO', ppo_results)]:
                    if algo_results:
                        efficiencies = []
                        for result in algo_results:
                            unique_cells = result.get('unique_cells', [])
                            archive_size = result.get('archive_size', [])
                            
                            if unique_cells and archive_size:
                                final_unique = unique_cells[-1]
                                final_archive = archive_size[-1]
                                efficiency = (final_unique / env_global_max) * (final_unique / max(final_archive, 1))
                                efficiencies.append(min(efficiency, 1.0))
                        
                        if efficiencies:
                            f.write(f"{algo_name}: {np.mean(efficiencies):.3f} ± {np.std(efficiencies):.3f} efficiency\n")
                        else:
                            f.write(f"{algo_name}: No exploration data\n")
        else:
            f.write("SINGLE-ENVIRONMENT ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            
            maddpg_results = results.get('maddpg_results', [])
            ppo_results = results.get('ppo_results', [])
            
            for algo_name, algo_results in [('MADDPG', maddpg_results), ('PPO', ppo_results)]:
                if algo_results:
                    efficiencies = []
                    final_rewards = []
                    training_times = []
                    
                    for result in algo_results:
                        # Exploration efficiency
                        unique_cells = result.get('unique_cells', [])
                        archive_size = result.get('archive_size', [])
                        
                        if unique_cells and archive_size:
                            final_unique = unique_cells[-1]
                            final_archive = archive_size[-1]
                            efficiency = (final_unique / global_max_cells) * (final_unique / max(final_archive, 1))
                            efficiencies.append(min(efficiency, 1.0))
                        
                        # Performance metrics
                        if 'episode_rewards' in result:
                            final_episodes = result['episode_rewards'][-20:]
                            avg_reward = np.mean([np.mean(ep_rew) for ep_rew in final_episodes])
                            final_rewards.append(avg_reward)
                        
                        training_times.append(result.get('training_time', 0))
                    
                    f.write(f"\n{algo_name} RESULTS:\n")
                    if final_rewards:
                        f.write(f"  Final Reward: {np.mean(final_rewards):.3f} ± {np.std(final_rewards):.3f}\n")
                    if training_times:
                        f.write(f"  Training Time: {np.mean(training_times):.1f} ± {np.std(training_times):.1f}s\n")
                    if efficiencies:
                        f.write(f"  Exploration Efficiency: {np.mean(efficiencies):.3f} ± {np.std(efficiencies):.3f}\n")
                    f.write(f"  Runs: {len(algo_results)}\n")
        
        f.write(f"\nKEY IMPROVEMENTS:\n")
        f.write("-" * 20 + "\n")
        f.write("1. Exploration efficiency uses global maximum normalization\n")
        f.write("2. Accounts for archive efficiency (unique_cells / archive_size)\n")
        f.write("3. Provides meaningful differentiation between algorithms\n")
        f.write("4. Values between 0.0 and 1.0 with actual variance\n")
    
    print(f"✅ Analysis report saved to: {report_file}")

def main():
    """Main function"""
    print("="*80)
    print("REGENERATE COMPARISON PLOTS WITH IMPROVED METRICS")
    print("="*80)
    
    # Get file path from command line or user input
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        print("Usage: python regenerate_plots.py <path_to_run_file>")
        print("\nOr enter the file path manually:")
        file_path = input("Path to experimental run file: ").strip()
    
    # Load the experimental run file
    results = load_run_file(file_path)
    if results is None:
        return
    
    # Calculate improved metrics
    global_max_cells = calculate_improved_metrics(results)
    
    # Generate timestamp for output files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generate appropriate plots based on data structure
    if 'results_by_env' in results:
        generate_multi_env_plots(results, timestamp)
    else:
        generate_single_env_plots(results, global_max_cells, timestamp)
    
    # Generate analysis report
    generate_analysis_report(results, global_max_cells, timestamp)
    
    print(f"\n✅ Regeneration complete! Check the 'results' directory for:")
    print(f"   - Updated plots with improved exploration metrics")
    print(f"   - Detailed analysis report")
    print(f"   - Timestamp: {timestamp}")

if __name__ == "__main__":
    main()
