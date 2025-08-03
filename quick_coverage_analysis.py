"""
Quick Analysis of Exploration Coverage in Existing Runs
Diagnose why coverage shows 1.0 and compare different calculation methods
"""
import os
import json
import glob

def analyze_coverage_issue():
    """Analyze existing runs to understand the coverage calculation issue"""
    results_dir = 'results'
    
    if not os.path.exists(results_dir):
        print("❌ Results directory not found")
        return
    
    print("="*70)
    print("EXPLORATION COVERAGE DIAGNOSTIC ANALYSIS")
    print("="*70)
    
    # Load all comparison files
    comparison_files = glob.glob(os.path.join(results_dir, '*comparison_*.json'))
    
    if not comparison_files:
        print("❌ No comparison files found")
        return
    
    print(f"Found {len(comparison_files)} comparison files:")
    for f in comparison_files:
        print(f"  - {os.path.basename(f)}")
    
    all_runs = []
    
    # Process each comparison file
    for file_path in comparison_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            timestamp = data.get('timestamp', 'unknown')
            file_name = os.path.basename(file_path)
            
            print(f"\n📊 Analyzing {file_name} (timestamp: {timestamp})")
            
            # Check if it's single or multi-environment
            if 'results_by_env' in data:
                # Multi-environment comparison
                for env_name, env_data in data['results_by_env'].items():
                    print(f"  🌍 Environment: {env_name}")
                    
                    for algo_name in ['maddpg_results', 'ppo_results']:
                        algo_display = algo_name.replace('_results', '').upper()
                        runs = env_data.get(algo_name, [])
                        
                        if runs:
                            print(f"    🔹 {algo_display}: {len(runs)} runs")
                            
                            for i, run in enumerate(runs):
                                unique_cells = run.get('unique_cells', [])
                                archive_size = run.get('archive_size', [])
                                
                                if unique_cells and archive_size:
                                    final_unique = unique_cells[-1]
                                    max_unique = max(unique_cells)
                                    final_archive = archive_size[-1]
                                    
                                    # Old calculation (problematic)
                                    old_coverage = final_unique / max_unique
                                    
                                    # Archive efficiency
                                    archive_efficiency = final_unique / max(final_archive, 1)
                                    
                                    all_runs.append({
                                        'file': file_name,
                                        'timestamp': timestamp,
                                        'environment': env_name,
                                        'algorithm': algo_display,
                                        'run': i+1,
                                        'final_unique': final_unique,
                                        'max_unique': max_unique,
                                        'final_archive': final_archive,
                                        'old_coverage': old_coverage,
                                        'archive_efficiency': archive_efficiency
                                    })
                                    
                                    print(f"      Run {i+1}: unique={final_unique}, max={max_unique}, archive={final_archive}")
                                    print(f"               old_coverage={old_coverage:.3f}, efficiency={archive_efficiency:.3f}")
            else:
                # Single-environment comparison
                print(f"  🌍 Single environment comparison")
                
                for algo_name in ['maddpg_results', 'ppo_results']:
                    algo_display = algo_name.replace('_results', '').upper()
                    runs = data.get(algo_name, [])
                    
                    if runs:
                        print(f"    🔹 {algo_display}: {len(runs)} runs")
                        
                        for i, run in enumerate(runs):
                            unique_cells = run.get('unique_cells', [])
                            archive_size = run.get('archive_size', [])
                            
                            if unique_cells and archive_size:
                                final_unique = unique_cells[-1]
                                max_unique = max(unique_cells)
                                final_archive = archive_size[-1]
                                
                                # Old calculation (problematic)
                                old_coverage = final_unique / max_unique
                                
                                # Archive efficiency
                                archive_efficiency = final_unique / max(final_archive, 1)
                                
                                all_runs.append({
                                    'file': file_name,
                                    'timestamp': timestamp,
                                    'environment': 'simple_spread',
                                    'algorithm': algo_display,
                                    'run': i+1,
                                    'final_unique': final_unique,
                                    'max_unique': max_unique,
                                    'final_archive': final_archive,
                                    'old_coverage': old_coverage,
                                    'archive_efficiency': archive_efficiency
                                })
                                
                                print(f"      Run {i+1}: unique={final_unique}, max={max_unique}, archive={final_archive}")
                                print(f"               old_coverage={old_coverage:.3f}, efficiency={archive_efficiency:.3f}")
        
        except Exception as e:
            print(f"⚠️  Failed to analyze {file_path}: {e}")
    
    # Summary analysis
    print("\n" + "="*70)
    print("SUMMARY ANALYSIS")
    print("="*70)
    
    if not all_runs:
        print("❌ No runs with exploration data found")
        return
    
    print(f"Total runs analyzed: {len(all_runs)}")
    
    # Check old coverage values
    old_coverages = [run['old_coverage'] for run in all_runs]
    unique_old_coverages = set(old_coverages)
    
    print(f"\nOld coverage calculation results:")
    print(f"  Unique values: {sorted(unique_old_coverages)}")
    print(f"  All 1.0? {all(abs(cov - 1.0) < 0.001 for cov in old_coverages)}")
    
    if all(abs(cov - 1.0) < 0.001 for cov in old_coverages):
        print("  ✅ CONFIRMED: Old calculation always gives 1.0 (this is the bug!)")
    
    # Global maximum calculation
    print(f"\nGlobal maximum analysis:")
    environments = set(run['environment'] for run in all_runs)
    
    for env in environments:
        env_runs = [run for run in all_runs if run['environment'] == env]
        global_max = max(run['max_unique'] for run in env_runs)
        
        print(f"\n🌍 {env}:")
        print(f"  Global maximum unique cells: {global_max}")
        
        # Calculate improved metrics
        for alg in ['MADDPG', 'PPO']:
            alg_runs = [run for run in env_runs if run['algorithm'] == alg]
            if not alg_runs:
                continue
                
            # Improved coverage calculation
            improved_coverages = []
            exploration_efficiencies = []
            
            for run in alg_runs:
                # Global normalized coverage
                global_coverage = run['final_unique'] / global_max
                improved_coverages.append(global_coverage)
                
                # Exploration efficiency
                efficiency = global_coverage * (run['final_unique'] / max(run['final_archive'], 1))
                exploration_efficiencies.append(min(efficiency, 1.0))
            
            avg_improved = sum(improved_coverages) / len(improved_coverages)
            avg_efficiency = sum(exploration_efficiencies) / len(exploration_efficiencies)
            
            print(f"  {alg:>8}: {len(alg_runs)} runs")
            print(f"           Global Coverage: {avg_improved:.3f} ± {(max(improved_coverages) - min(improved_coverages))/2:.3f}")
            print(f"           Exploration Efficiency: {avg_efficiency:.3f} ± {(max(exploration_efficiencies) - min(exploration_efficiencies))/2:.3f}")
    
    # Generate corrected comparison
    print(f"\n" + "="*50)
    print("CORRECTED EXPLORATION COMPARISON")
    print("="*50)
    
    for env in environments:
        env_runs = [run for run in all_runs if run['environment'] == env]
        global_max = max(run['max_unique'] for run in env_runs)
        
        print(f"\n🌍 {env.upper()}")
        
        maddpg_runs = [run for run in env_runs if run['algorithm'] == 'MADDPG']
        ppo_runs = [run for run in env_runs if run['algorithm'] == 'PPO']
        
        if maddpg_runs and ppo_runs:
            # Calculate corrected metrics
            maddpg_efficiency = []
            ppo_efficiency = []
            
            for run in maddpg_runs:
                global_coverage = run['final_unique'] / global_max
                efficiency = global_coverage * (run['final_unique'] / max(run['final_archive'], 1))
                maddpg_efficiency.append(min(efficiency, 1.0))
            
            for run in ppo_runs:
                global_coverage = run['final_unique'] / global_max
                efficiency = global_coverage * (run['final_unique'] / max(run['final_archive'], 1))
                ppo_efficiency.append(min(efficiency, 1.0))
            
            maddpg_avg = sum(maddpg_efficiency) / len(maddpg_efficiency)
            ppo_avg = sum(ppo_efficiency) / len(ppo_efficiency)
            
            print(f"  MADDPG Exploration Efficiency: {maddpg_avg:.3f}")
            print(f"  PPO Exploration Efficiency:    {ppo_avg:.3f}")
            
            if abs(maddpg_avg - ppo_avg) > 0.01:
                winner = "MADDPG" if maddpg_avg > ppo_avg else "PPO"
                diff = abs(maddpg_avg - ppo_avg)
                print(f"  Winner: {winner} (difference: {diff:.3f})")
            else:
                print(f"  Result: Similar performance (difference: {abs(maddpg_avg - ppo_avg):.3f})")

if __name__ == "__main__":
    analyze_coverage_issue()
