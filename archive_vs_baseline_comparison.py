"""
Archive vs Baseline Comparison Analysis
Compares I-GO-Explore (with archive) vs Baseline (without archive) across algorithms and environments
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from multi_env_comparison import calculate_exploration_metrics, convert_numpy_types

def load_comparison_data(archive_path, baseline_path):
    """Load and parse both archive and baseline comparison data"""
    with open(archive_path, 'r') as f:
        archive_data = json.load(f)
    
    with open(baseline_path, 'r') as f:
        baseline_data = json.load(f)
    
    return archive_data, baseline_data

def extract_run_data(data, mode_name):
    """Extract individual run data with mode labels"""
    runs = []
    
    for env_type, env_results in data['results_by_env'].items():
        for alg_type in ['maddpg_results', 'ppo_results']:
            alg_name = alg_type.replace('_results', '').upper()
            
            if env_results.get(alg_type):
                for run_data in env_results[alg_type]:
                    run_info = {
                        'mode': mode_name,
                        'algorithm': alg_name,
                        'environment': env_type,
                        'data': run_data,
                        'id': f"{mode_name}_{alg_name}_{env_type}"
                    }
                    runs.append(run_info)
    
    return runs

def calculate_performance_metrics(run_data):
    """Calculate performance metrics for a single run"""
    episode_rewards = run_data['episode_rewards']
    
    if not episode_rewards:
        return {}
    
    # Extract basic performance metrics
    episode_means = [np.mean(ep_rew) for ep_rew in episode_rewards]
    
    # Final performance (last 20 episodes)
    final_episodes = episode_means[-20:] if len(episode_means) >= 20 else episode_means
    final_performance = np.mean(final_episodes)
    final_stability = np.std(final_episodes)
    
    # Learning progress (first quarter vs last quarter)
    quarter_size = len(episode_means) // 4
    if quarter_size > 0:
        early_performance = np.mean(episode_means[:quarter_size])
        late_performance = np.mean(episode_means[-quarter_size:])
        learning_improvement = late_performance - early_performance
    else:
        early_performance = episode_means[0] if episode_means else 0
        late_performance = final_performance
        learning_improvement = late_performance - early_performance
    
    # Training efficiency
    training_time = run_data.get('training_time', 0)
    episodes_completed = len(episode_rewards)
    time_per_episode = training_time / episodes_completed if episodes_completed > 0 else 0
    
    # Archive-specific metrics
    archive_size = run_data.get('archive_size', [])
    unique_cells = run_data.get('unique_cells', [])
    archive_usage = run_data.get('archive_usage', [])
    
    final_archive_size = archive_size[-1] if archive_size else 0
    final_unique_cells = unique_cells[-1] if unique_cells else 0
    avg_archive_usage = np.mean(archive_usage) if archive_usage else 0
    
    # Get exploration metrics using existing function
    exploration_metrics = calculate_exploration_metrics(run_data)
    
    return {
        'final_performance': final_performance,
        'final_stability': final_stability,
        'learning_improvement': learning_improvement,
        'early_performance': early_performance,
        'late_performance': late_performance,
        'training_time': training_time,
        'time_per_episode': time_per_episode,
        'episodes_completed': episodes_completed,
        'final_archive_size': final_archive_size,
        'final_unique_cells': final_unique_cells,
        'avg_archive_usage': avg_archive_usage,
        **exploration_metrics
    }

def create_comprehensive_comparison_plots(archive_data, baseline_data, output_dir="results"):
    """Create comprehensive comparison plots as separate files"""
    
    # Extract all runs
    archive_runs = extract_run_data(archive_data, "I-GO-Explore")
    baseline_runs = extract_run_data(baseline_data, "Baseline")
    all_runs = archive_runs + baseline_runs
    
    # Calculate metrics for all runs
    for run in all_runs:
        run['metrics'] = calculate_performance_metrics(run['data'])
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    saved_plots = []
    
    # 1. Performance Comparison by Algorithm and Environment
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    plot_performance_comparison(all_runs, ax)
    plt.suptitle('Performance Comparison by Algorithm and Environment', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'01_performance_comparison_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Performance comparison saved to: {plot_path}")
    plt.close()
    
    # 2. Learning Curves Comparison
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    plot_learning_curves_comparison(all_runs, ax)
    plt.suptitle('Learning Curves Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'02_learning_curves_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Learning curves saved to: {plot_path}")
    plt.close()
    
    # 3. Exploration Efficiency Radar Chart
    fig, ax = plt.subplots(1, 1, figsize=(10, 10), subplot_kw=dict(projection='polar'))
    plot_exploration_radar(all_runs, ax)
    plt.suptitle('Exploration Efficiency Radar Chart', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'03_exploration_radar_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Exploration radar saved to: {plot_path}")
    plt.close()
    
    # 4. Training Efficiency
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    plot_training_efficiency(all_runs, ax)
    plt.suptitle('Training Efficiency Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'04_training_efficiency_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Training efficiency saved to: {plot_path}")
    plt.close()
    
    # 5. Archive Impact Analysis
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    plot_archive_impact(all_runs, ax)
    plt.suptitle('Archive Impact on Performance', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'05_archive_impact_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Archive impact saved to: {plot_path}")
    plt.close()
    
    # 6. Stability Analysis
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    plot_stability_analysis(all_runs, ax)
    plt.suptitle('Performance Stability Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'06_stability_analysis_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Stability analysis saved to: {plot_path}")
    plt.close()
    
    # 7. Environment-specific Performance
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    plot_environment_performance(all_runs, ax)
    plt.suptitle('Environment-Specific Performance', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'07_environment_performance_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Environment performance saved to: {plot_path}")
    plt.close()
    
    # 8. Algorithm Robustness
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    plot_algorithm_robustness(all_runs, ax)
    plt.suptitle('Algorithm Robustness Across Environments', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'08_algorithm_robustness_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Algorithm robustness saved to: {plot_path}")
    plt.close()
    
    # 9. Detailed Learning Progress
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    plot_learning_progress_detailed(all_runs, ax)
    plt.suptitle('Detailed Learning Progress Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'09_learning_progress_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Learning progress saved to: {plot_path}")
    plt.close()
    
    # 10. Exploration Metrics Heatmap
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    plot_exploration_heatmap(all_runs, ax)
    plt.suptitle('Exploration Metrics Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'10_exploration_heatmap_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Exploration heatmap saved to: {plot_path}")
    plt.close()
    
    # 11. Archive Usage Over Time
    if archive_runs:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        plot_archive_usage_time(archive_runs, ax)
        plt.suptitle('Archive Usage Over Time', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f'11_archive_usage_{timestamp}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        saved_plots.append(plot_path)
        print(f"📊 Archive usage saved to: {plot_path}")
        plt.close()
    
    # 12. Summary Statistics Table
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    plot_summary_table(all_runs, ax)
    plt.suptitle('Summary Statistics Table', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'12_summary_table_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    saved_plots.append(plot_path)
    print(f"📊 Summary table saved to: {plot_path}")
    plt.close()
    
    # Create additional focused plots
    additional_plots = create_focused_comparison_plots(all_runs, archive_runs, baseline_runs, output_dir, timestamp)
    saved_plots.extend(additional_plots)
    
    return saved_plots

def plot_performance_comparison(all_runs, ax):
    """Plot final performance comparison"""
    # Organize data for plotting
    data_matrix = {}
    algorithms = ['MADDPG', 'PPO']
    environments = ['simple_spread', 'predator_prey']
    modes = ['Baseline', 'I-GO-Explore']
    
    for mode in modes:
        data_matrix[mode] = {}
        for alg in algorithms:
            data_matrix[mode][alg] = {}
            for env in environments:
                matching_runs = [r for r in all_runs if r['mode'] == mode and r['algorithm'] == alg and r['environment'] == env]
                if matching_runs:
                    data_matrix[mode][alg][env] = matching_runs[0]['metrics']['final_performance']
                else:
                    data_matrix[mode][alg][env] = 0
    
    # Create grouped bar chart
    x = np.arange(len(environments))
    width = 0.2
    
    colors = {'Baseline': ['#FF6B6B', '#4ECDC4'], 'I-GO-Explore': ['#45B7D1', '#96CEB4']}
    
    for i, alg in enumerate(algorithms):
        for j, mode in enumerate(modes):
            values = [data_matrix[mode][alg][env] for env in environments]
            offset = (i * 2 + j - 1.5) * width
            bars = ax.bar(x + offset, values, width, label=f'{alg} ({mode})', 
                         color=colors[mode][i], alpha=0.8)
            
            # Add value labels
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Environment')
    ax.set_ylabel('Final Performance')
    ax.set_title('Final Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([env.replace('_', ' ').title() for env in environments])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

def plot_learning_curves_comparison(all_runs, ax):
    """Plot learning curves for all runs"""
    colors = {
        'Baseline_MADDPG': '#FF6B6B',
        'Baseline_PPO': '#4ECDC4', 
        'I-GO-Explore_MADDPG': '#45B7D1',
        'I-GO-Explore_PPO': '#96CEB4'
    }
    
    # Plot learning curves for Simple Spread environment
    for run in all_runs:
        if run['environment'] == 'simple_spread':
            episode_rewards = run['data']['episode_rewards']
            episodes = run['data']['episodes']
            
            if episode_rewards and episodes:
                rewards = [np.mean(ep_rew) for ep_rew in episode_rewards]
                # Smooth the curve
                window = min(20, len(rewards)//5) if len(rewards) > 10 else 1
                if window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    plot_episodes = episodes[window-1:len(smoothed)+window-1]
                else:
                    smoothed = rewards
                    plot_episodes = episodes[:len(smoothed)]
                
                line_style = '-' if run['mode'] == 'I-GO-Explore' else '--'
                color_key = f"{run['mode']}_{run['algorithm']}"
                
                ax.plot(plot_episodes, smoothed, line_style, 
                       color=colors.get(color_key, '#333333'), 
                       linewidth=2, alpha=0.8,
                       label=f"{run['algorithm']} ({run['mode']})")
    
    ax.set_xlabel('Episodes')
    ax.set_ylabel('Average Reward')
    ax.set_title('Learning Curves - Simple Spread Environment')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

def plot_exploration_radar(all_runs, ax):
    """Create radar chart for exploration metrics"""
    metrics = ['exploration_diversity', 'learning_progress', 'state_coverage', 'curiosity_effectiveness']
    metric_labels = ['Exploration\nDiversity', 'Learning\nProgress', 'State\nCoverage', 'Curiosity\nEffectiveness']
    
    # Calculate average metrics by mode and algorithm
    mode_alg_metrics = {}
    for run in all_runs:
        key = f"{run['mode']}_{run['algorithm']}"
        if key not in mode_alg_metrics:
            mode_alg_metrics[key] = {metric: [] for metric in metrics}
        
        for metric in metrics:
            mode_alg_metrics[key][metric].append(run['metrics'].get(metric, 0))
    
    # Calculate means
    radar_data = {}
    for key, metric_lists in mode_alg_metrics.items():
        radar_data[key] = [np.mean(metric_lists[metric]) for metric in metrics]
    
    # Plot radar chart
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, (key, values) in enumerate(radar_data.items()):
        values += values[:1]  # Complete the circle
        ax.plot(angles, values, 'o-', linewidth=2, label=key.replace('_', ' '), color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.25, color=colors[i % len(colors)])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels)
    ax.set_title('Exploration Metrics Comparison', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)
    ax.grid(True)

def plot_training_efficiency(all_runs, ax):
    """Plot training time efficiency"""
    data_for_plot = {
        'Algorithm': [],
        'Mode': [],
        'Environment': [],
        'Time per Episode': []
    }
    
    for run in all_runs:
        data_for_plot['Algorithm'].append(run['algorithm'])
        data_for_plot['Mode'].append(run['mode'])
        data_for_plot['Environment'].append(run['environment'].replace('_', ' ').title())
        data_for_plot['Time per Episode'].append(run['metrics']['time_per_episode'])
    
    # Create grouped bar plot
    unique_combinations = list(set(zip(data_for_plot['Algorithm'], data_for_plot['Mode'])))
    
    x = np.arange(len(set(data_for_plot['Environment'])))
    width = 0.2
    
    for i, (alg, mode) in enumerate(unique_combinations):
        values = []
        for env in ['Simple Spread', 'Predator Prey']:
            matching_indices = [j for j, (a, m, e) in enumerate(zip(data_for_plot['Algorithm'], 
                                                                  data_for_plot['Mode'], 
                                                                  data_for_plot['Environment'])) 
                              if a == alg and m == mode and e == env]
            if matching_indices:
                values.append(data_for_plot['Time per Episode'][matching_indices[0]])
            else:
                values.append(0)
        
        bars = ax.bar(x + i * width, values, width, label=f'{alg} ({mode})', alpha=0.8)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=7, rotation=90)
    
    ax.set_xlabel('Environment')
    ax.set_ylabel('Time per Episode (seconds)')
    ax.set_title('Training Efficiency')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(['Simple Spread', 'Predator Prey'])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

def plot_archive_impact(all_runs, ax):
    """Plot the impact of archive on performance"""
    algorithms = ['MADDPG', 'PPO']
    environments = ['simple_spread', 'predator_prey']
    
    impact_data = {}
    for alg in algorithms:
        impact_data[alg] = {}
        for env in environments:
            baseline_runs = [r for r in all_runs if r['algorithm'] == alg and r['environment'] == env and r['mode'] == 'Baseline']
            archive_runs = [r for r in all_runs if r['algorithm'] == alg and r['environment'] == env and r['mode'] == 'I-GO-Explore']
            
            if baseline_runs and archive_runs:
                baseline_perf = baseline_runs[0]['metrics']['final_performance']
                archive_perf = archive_runs[0]['metrics']['final_performance']
                improvement = ((archive_perf - baseline_perf) / abs(baseline_perf)) * 100 if baseline_perf != 0 else 0
                impact_data[alg][env] = improvement
            else:
                impact_data[alg][env] = 0
    
    # Create heatmap
    improvement_matrix = np.array([[impact_data[alg][env] for env in environments] for alg in algorithms])
    
    im = ax.imshow(improvement_matrix, cmap='RdYlGn', aspect='auto', vmin=-50, vmax=50)
    
    # Add text annotations
    for i in range(len(algorithms)):
        for j in range(len(environments)):
            text = ax.text(j, i, f'{improvement_matrix[i, j]:.1f}%',
                          ha="center", va="center", color="black", fontweight='bold')
    
    ax.set_xticks(range(len(environments)))
    ax.set_yticks(range(len(algorithms)))
    ax.set_xticklabels([env.replace('_', ' ').title() for env in environments])
    ax.set_yticklabels(algorithms)
    ax.set_title('Archive Impact on Performance\n(% Improvement)')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Performance Improvement (%)')

def plot_stability_analysis(all_runs, ax):
    """Plot stability analysis"""
    stability_data = []
    labels = []
    
    for run in all_runs:
        stability_data.append(run['metrics']['final_stability'])
        labels.append(f"{run['algorithm']}\n({run['mode']})\n{run['environment'].replace('_', ' ').title()}")
    
    # Create box plot-style visualization
    colors = ['#FF6B6B' if 'Baseline' in label else '#45B7D1' for label in labels]
    
    bars = ax.bar(range(len(stability_data)), stability_data, color=colors, alpha=0.7)
    
    # Add value labels
    for bar, val in zip(bars, stability_data):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
               f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Algorithm-Environment Combinations')
    ax.set_ylabel('Performance Stability (Lower = More Stable)')
    ax.set_title('Performance Stability Analysis')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.grid(True, alpha=0.3)

def plot_environment_performance(all_runs, ax):
    """Plot environment-specific performance patterns"""
    env_data = {}
    for env in ['simple_spread', 'predator_prey']:
        env_runs = [r for r in all_runs if r['environment'] == env]
        env_data[env] = {
            'baseline_performance': np.mean([r['metrics']['final_performance'] for r in env_runs if r['mode'] == 'Baseline']),
            'archive_performance': np.mean([r['metrics']['final_performance'] for r in env_runs if r['mode'] == 'I-GO-Explore'])
        }
    
    environments = list(env_data.keys())
    baseline_values = [env_data[env]['baseline_performance'] for env in environments]
    archive_values = [env_data[env]['archive_performance'] for env in environments]
    
    x = np.arange(len(environments))
    width = 0.35
    
    ax.bar(x - width/2, baseline_values, width, label='Baseline', color='#FF6B6B', alpha=0.8)
    ax.bar(x + width/2, archive_values, width, label='I-GO-Explore', color='#45B7D1', alpha=0.8)
    
    # Add improvement arrows
    for i, env in enumerate(environments):
        baseline_val = baseline_values[i]
        archive_val = archive_values[i]
        if archive_val > baseline_val:
            ax.annotate('', xy=(i + width/2, archive_val), xytext=(i - width/2, baseline_val),
                       arrowprops=dict(arrowstyle='->', color='green', lw=2))
        elif archive_val < baseline_val:
            ax.annotate('', xy=(i + width/2, archive_val), xytext=(i - width/2, baseline_val),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2))
    
    ax.set_xlabel('Environment')
    ax.set_ylabel('Average Performance')
    ax.set_title('Environment-Specific Performance')
    ax.set_xticks(x)
    ax.set_xticklabels([env.replace('_', ' ').title() for env in environments])
    ax.legend()
    ax.grid(True, alpha=0.3)

def plot_algorithm_robustness(all_runs, ax):
    """Plot algorithm robustness across environments"""
    alg_robustness = {}
    
    for alg in ['MADDPG', 'PPO']:
        for mode in ['Baseline', 'I-GO-Explore']:
            key = f"{alg}_{mode}"
            performances = [r['metrics']['final_performance'] for r in all_runs 
                          if r['algorithm'] == alg and r['mode'] == mode]
            if performances:
                alg_robustness[key] = {
                    'mean': np.mean(performances),
                    'std': np.std(performances),
                    'robustness': 1 / (1 + np.std(performances))  # Higher value = more robust
                }
    
    keys = list(alg_robustness.keys())
    robustness_values = [alg_robustness[key]['robustness'] for key in keys]
    colors = ['#FF6B6B' if 'Baseline' in key else '#45B7D1' for key in keys]
    
    bars = ax.bar(range(len(keys)), robustness_values, color=colors, alpha=0.7)
    
    # Add value labels
    for bar, val in zip(bars, robustness_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Algorithm-Mode Combination')
    ax.set_ylabel('Robustness Score (Higher = More Robust)')
    ax.set_title('Algorithm Robustness Across Environments')
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([key.replace('_', ' ') for key in keys], rotation=45, ha='right')
    ax.grid(True, alpha=0.3)

def plot_learning_progress_detailed(all_runs, ax):
    """Plot detailed learning progress analysis"""
    progress_data = []
    labels = []
    colors = []
    
    for run in all_runs:
        progress_data.append(run['metrics']['learning_improvement'])
        labels.append(f"{run['algorithm'][:3]}-{run['mode'][:3]}-{run['environment'][:6]}")
        colors.append('#FF6B6B' if run['mode'] == 'Baseline' else '#45B7D1')
    
    bars = ax.barh(range(len(progress_data)), progress_data, color=colors, alpha=0.7)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, progress_data)):
        width = bar.get_width()
        ax.text(width + 0.01 if width >= 0 else width - 0.01, bar.get_y() + bar.get_height()/2.,
               f'{val:.2f}', ha='left' if width >= 0 else 'right', va='center', fontsize=8)
    
    ax.set_ylabel('Algorithm-Mode-Environment')
    ax.set_xlabel('Learning Improvement (Late - Early Performance)')
    ax.set_title('Learning Progress Analysis')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

def plot_exploration_heatmap(all_runs, ax):
    """Plot exploration metrics heatmap"""
    metrics = ['exploration_diversity', 'state_coverage', 'curiosity_effectiveness', 'archive_bonus']
    run_labels = []
    metric_matrix = []
    
    for run in all_runs:
        run_labels.append(f"{run['algorithm'][:3]}-{run['mode'][:3]}-{run['environment'][:6]}")
        metric_values = [run['metrics'].get(metric, 0) for metric in metrics]
        metric_matrix.append(metric_values)
    
    metric_matrix = np.array(metric_matrix)
    
    im = ax.imshow(metric_matrix.T, cmap='viridis', aspect='auto')
    
    # Add text annotations
    for i in range(len(metrics)):
        for j in range(len(run_labels)):
            text = ax.text(j, i, f'{metric_matrix[j, i]:.2f}',
                          ha="center", va="center", color="white" if metric_matrix[j, i] < 0.5 else "black",
                          fontsize=7)
    
    ax.set_xticks(range(len(run_labels)))
    ax.set_yticks(range(len(metrics)))
    ax.set_xticklabels(run_labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.set_title('Exploration Metrics Heatmap')
    
    plt.colorbar(im, ax=ax, shrink=0.8)

def plot_archive_usage_time(archive_runs, ax):
    """Plot archive usage over time for archive-enabled runs"""
    for run in archive_runs:
        archive_usage = run['data'].get('archive_usage', [])
        if archive_usage:
            episodes = run['data']['episodes'][:len(archive_usage)]
            # Smooth the usage data
            window = min(20, len(archive_usage)//5) if len(archive_usage) > 10 else 1
            if window > 1:
                smoothed = np.convolve(archive_usage, np.ones(window)/window, mode='valid')
                plot_episodes = episodes[window-1:len(smoothed)+window-1]
            else:
                smoothed = archive_usage
                plot_episodes = episodes[:len(smoothed)]
            
            line_style = '-' if run['algorithm'] == 'MADDPG' else '--'
            color = '#45B7D1' if run['environment'] == 'simple_spread' else '#96CEB4'
            
            ax.plot(plot_episodes, smoothed, line_style, color=color, linewidth=2,
                   label=f"{run['algorithm']} - {run['environment'].replace('_', ' ').title()}")
    
    ax.set_xlabel('Episodes')
    ax.set_ylabel('Archive Usage Rate')
    ax.set_title('Archive Usage Over Time')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

def plot_summary_table(all_runs, ax):
    """Create summary statistics table"""
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare data for table
    summary_data = []
    headers = ['Algorithm-Mode-Env', 'Final Perf', 'Learning Imp', 'Stability', 'Explor Eff']
    
    for run in all_runs:
        row = [
            f"{run['algorithm'][:3]}-{run['mode'][:3]}-{run['environment'][:6]}",
            f"{run['metrics']['final_performance']:.3f}",
            f"{run['metrics']['learning_improvement']:.3f}",
            f"{run['metrics']['final_stability']:.3f}",
            f"{run['metrics']['exploration_efficiency']:.3f}"
        ]
        summary_data.append(row)
    
    table = ax.table(cellText=summary_data, colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)
    
    # Color code rows
    for i in range(len(summary_data)):
        for j in range(len(headers)):
            if 'Bas' in summary_data[i][0]:  # Baseline
                table[(i+1, j)].set_facecolor('#FFE5E5')
            else:  # I-GO-Explore
                table[(i+1, j)].set_facecolor('#E5F0FF')
    
    ax.set_title('Summary Statistics', fontweight='bold')

def create_focused_comparison_plots(all_runs, archive_runs, baseline_runs, output_dir, timestamp):
    """Create additional focused comparison plots as separate files"""
    
    saved_plots = []
    
    # 1. Detailed Learning Curves by Environment
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    environments = ['simple_spread', 'predator_prey']
    for i, env in enumerate(environments):
        ax = axes[i]
        env_runs = [r for r in all_runs if r['environment'] == env]
        
        colors = {
            'Baseline_MADDPG': '#FF6B6B',
            'Baseline_PPO': '#FF9999',
            'I-GO-Explore_MADDPG': '#45B7D1',
            'I-GO-Explore_PPO': '#7CC7E8'
        }
        
        for run in env_runs:
            episode_rewards = run['data']['episode_rewards']
            episodes = run['data']['episodes']
            
            if episode_rewards and episodes:
                rewards = [np.mean(ep_rew) for ep_rew in episode_rewards]
                # Smooth the curve
                window = min(20, len(rewards)//10) if len(rewards) > 20 else 1
                if window > 1:
                    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                    plot_episodes = episodes[window-1:len(smoothed)+window-1]
                else:
                    smoothed = rewards
                    plot_episodes = episodes[:len(smoothed)]
                
                color_key = f"{run['mode']}_{run['algorithm']}"
                ax.plot(plot_episodes, smoothed, linewidth=2.5, alpha=0.8,
                       color=colors.get(color_key, '#333333'),
                       label=f"{run['algorithm']} ({run['mode']})")
        
        ax.set_xlabel('Episodes')
        ax.set_ylabel('Average Reward')
        ax.set_title(f'Learning Curves - {env.replace("_", " ").title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Detailed Learning Curves Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    curves_path = os.path.join(output_dir, f'13_learning_curves_detailed_{timestamp}.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    saved_plots.append(curves_path)
    print(f"📊 Detailed learning curves saved to: {curves_path}")
    plt.close()
    
    # 2. Archive vs Baseline Direct Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics_to_compare = [
        ('final_performance', 'Final Performance'),
        ('learning_improvement', 'Learning Improvement'),
        ('exploration_efficiency', 'Exploration Efficiency'),
        ('final_stability', 'Stability (Lower=Better)')
    ]
    
    for idx, (metric, title) in enumerate(metrics_to_compare):
        ax = axes[idx // 2, idx % 2]
        
        # Collect data for comparison
        comparison_data = {}
        for alg in ['MADDPG', 'PPO']:
            for env in ['simple_spread', 'predator_prey']:
                baseline_runs_filtered = [r for r in baseline_runs if r['algorithm'] == alg and r['environment'] == env]
                archive_runs_filtered = [r for r in archive_runs if r['algorithm'] == alg and r['environment'] == env]
                
                if baseline_runs_filtered and archive_runs_filtered:
                    baseline_val = baseline_runs_filtered[0]['metrics'][metric]
                    archive_val = archive_runs_filtered[0]['metrics'][metric]
                    
                    key = f"{alg}_{env}"
                    comparison_data[key] = {
                        'baseline': baseline_val,
                        'archive': archive_val,
                        'improvement': archive_val - baseline_val
                    }
        
        # Plot comparison
        keys = list(comparison_data.keys())
        baseline_vals = [comparison_data[key]['baseline'] for key in keys]
        archive_vals = [comparison_data[key]['archive'] for key in keys]
        
        x = np.arange(len(keys))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='#FF6B6B', alpha=0.7)
        bars2 = ax.bar(x + width/2, archive_vals, width, label='I-GO-Explore', color='#45B7D1', alpha=0.7)
        
        # Add improvement indicators
        for i, key in enumerate(keys):
            improvement = comparison_data[key]['improvement']
            y_pos = max(baseline_vals[i], archive_vals[i]) + 0.05 * max(max(baseline_vals), max(archive_vals))
            if improvement > 0:
                ax.text(i, y_pos, f'+{improvement:.3f}',
                       ha='center', va='bottom', color='green', fontweight='bold')
            elif improvement < 0:
                ax.text(i, y_pos, f'{improvement:.3f}',
                       ha='center', va='bottom', color='red', fontweight='bold')
        
        ax.set_xlabel('Algorithm-Environment')
        ax.set_ylabel(title)
        ax.set_title(f'{title} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([key.replace('_', '-') for key in keys], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Archive vs Baseline Direct Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    comparison_path = os.path.join(output_dir, f'14_archive_vs_baseline_direct_{timestamp}.png')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    saved_plots.append(comparison_path)
    print(f"📊 Direct comparison saved to: {comparison_path}")
    plt.close()
    
    # 3. Statistical Significance Analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Create violin plots for key metrics
    key_metrics = ['final_performance', 'exploration_efficiency', 'learning_improvement', 'final_stability']
    metric_titles = ['Final Performance', 'Exploration Efficiency', 'Learning Improvement', 'Performance Stability']
    
    for idx, (metric, title) in enumerate(zip(key_metrics, metric_titles)):
        ax = axes[idx // 2, idx % 2]
        
        # Prepare data for violin plot
        data_by_group = {}
        for run in all_runs:
            group_key = f"{run['algorithm']}\n({run['mode']})"
            if group_key not in data_by_group:
                data_by_group[group_key] = []
            data_by_group[group_key].append(run['metrics'][metric])
        
        # Create violin plot data
        plot_data = []
        plot_labels = []
        for group_key, values in data_by_group.items():
            plot_data.extend(values)
            plot_labels.extend([group_key] * len(values))
        
        # Since we only have one value per group, create a bar plot instead
        groups = list(data_by_group.keys())
        values = [data_by_group[group][0] for group in groups]  # Single value per group
        
        colors = ['#FF6B6B' if 'Baseline' in group else '#45B7D1' for group in groups]
        bars = ax.bar(range(len(groups)), values, color=colors, alpha=0.7)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01 * max(values),
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Algorithm-Mode')
        ax.set_ylabel(title)
        ax.set_title(f'{title} Distribution')
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=45, ha='right', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Statistical Distribution Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    stats_path = os.path.join(output_dir, f'15_statistical_analysis_{timestamp}.png')
    plt.savefig(stats_path, dpi=300, bbox_inches='tight')
    saved_plots.append(stats_path)
    print(f"📊 Statistical analysis saved to: {stats_path}")
    plt.close()
    
    return saved_plots

def main():
    """Main function to run the archive vs baseline comparison"""
    # File paths
    archive_path = "results/multi_env_comparison_20250803_212759.json"
    baseline_path = "results/multi_env_comparison_20250803_220205.json"
    
    print("🔄 Loading comparison data...")
    if not os.path.exists(archive_path):
        print(f"❌ Archive file not found: {archive_path}")
        return
    
    if not os.path.exists(baseline_path):
        print(f"❌ Baseline file not found: {baseline_path}")
        return
    
    archive_data, baseline_data = load_comparison_data(archive_path, baseline_path)
    
    print("📊 Creating comprehensive comparison plots...")
    saved_plots = create_comprehensive_comparison_plots(archive_data, baseline_data)
    
    print(f"\n✅ Archive vs Baseline comparison analysis complete!")
    print(f"📁 Generated {len(saved_plots)} separate plot files:")
    for i, plot_path in enumerate(saved_plots, 1):
        plot_name = os.path.basename(plot_path)
        print(f"  {i:2d}. {plot_name}")
    
    print("\n📈 Key Findings Summary:")
    
    # Quick analysis summary
    archive_runs = extract_run_data(archive_data, "I-GO-Explore")
    baseline_runs = extract_run_data(baseline_data, "Baseline")
    
    for run in archive_runs + baseline_runs:
        run['metrics'] = calculate_performance_metrics(run['data'])
    
    # Calculate overall improvements
    total_improvements = []
    for alg in ['MADDPG', 'PPO']:
        for env in ['simple_spread', 'predator_prey']:
            baseline_run = next((r for r in baseline_runs if r['algorithm'] == alg and r['environment'] == env), None)
            archive_run = next((r for r in archive_runs if r['algorithm'] == alg and r['environment'] == env), None)
            
            if baseline_run and archive_run:
                baseline_perf = baseline_run['metrics']['final_performance']
                archive_perf = archive_run['metrics']['final_performance']
                improvement = ((archive_perf - baseline_perf) / abs(baseline_perf)) * 100 if baseline_perf != 0 else 0
                total_improvements.append(improvement)
                print(f"  {alg} on {env}: {improvement:+.1f}% improvement")
    
    if total_improvements:
        avg_improvement = np.mean(total_improvements)
        print(f"\n🎯 Overall Average Improvement: {avg_improvement:+.1f}%")
        
        if avg_improvement > 0:
            print("✅ I-GO-Explore shows positive impact overall!")
        else:
            print("⚠️  I-GO-Explore shows mixed results")

if __name__ == "__main__":
    main()
