#!/usr/bin/env python3
"""
I-GO-Explore Launcher Script
Quick access to run algorithm comparisons or individual algorithms
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = ['torch', 'numpy', 'pettingzoo', 'gymnasium', 'matplotlib']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install requirements: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies satisfied")
    return True

def show_menu():
    """Display the main menu"""
    print("\n" + "="*70)
    print("🚀 I-GO-EXPLORE ALGORITHM LAUNCHER")
    print("Multi-Agent Reinforcement Learning Comparison")
    print("="*70)
    print()
    print("Choose an option:")
    print("1.  🔵 Run MADDPG + I-GO-Explore (Simple Spread)")
    print("2.  🟠 Run PPO + I-GO-Explore (Simple Spread)")
    print("3.  🔵 Run MADDPG + I-GO-Explore (Predator-Prey)")
    print("4.  🟠 Run PPO + I-GO-Explore (Predator-Prey)")
    print("5.  🔷 Run MADDPG Baseline (Simple Spread)")
    print("6.  🟡 Run PPO Baseline (Simple Spread)")
    print("7.  🔷 Run MADDPG Baseline (Predator-Prey)")
    print("8.  🟡 Run PPO Baseline (Predator-Prey)")
    print("9.  ⚔️  Compare I-GO-Explore MADDPG vs PPO (Simple Spread)")
    print("10. ⚔️  Compare I-GO-Explore MADDPG vs PPO (Predator-Prey)")
    print("11. ⚔️  Compare Baseline MADDPG vs PPO (Simple Spread)")
    print("12. ⚔️  Compare Baseline MADDPG vs PPO (Predator-Prey)")
    print("13. 🌍 Multi-Environment I-GO-Explore Comparison")
    print("14. 🌍 Multi-Environment Baseline Comparison")
    print("0.  ❌ Exit")
    print()
    print("💡 Options 1-4: With I-GO-Explore archive system")
    print("💡 Options 5-8: Baseline algorithms without archive")
    print("💡 Options 9-14: Comparison studies")
    print()

def run_script(script_name, args=None):
    """Run a Python script with optional arguments"""
    cmd = [sys.executable, script_name]
    if args:
        cmd.extend(args)
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running {script_name}: {e}")
    except KeyboardInterrupt:
        print(f"\n⏹️  Interrupted {script_name}")

def main():
    """Main launcher function"""
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (0-14): ").strip()

            if choice == '0':
                print("👋 Goodbye!")
                break
            
            elif choice == '1':
                print("\n🔵 Running MADDPG + I-GO-Explore (Simple Spread)...")
                run_script("train_maddpg_multi.py", ["simple_spread"])
            
            elif choice == '2':
                print("\n🟠 Running PPO + I-GO-Explore (Simple Spread)...")
                run_script("train_ppo_multi.py", ["simple_spread"])
            
            elif choice == '3':
                print("\n🔵 Running MADDPG + I-GO-Explore (Predator-Prey)...")
                run_script("train_maddpg_multi.py", ["predator_prey"])
            
            elif choice == '4':
                print("\n🟠 Running PPO + I-GO-Explore (Predator-Prey)...")
                run_script("train_ppo_multi.py", ["predator_prey"])
            
            elif choice == '5':
                print("\n🔷 Running MADDPG Baseline (Simple Spread)...")
                run_script("train_maddpg_multi.py", ["simple_spread", "--baseline"])
            
            elif choice == '6':
                print("\n🟡 Running PPO Baseline (Simple Spread)...")
                run_script("train_ppo_multi.py", ["simple_spread", "--baseline"])
            
            elif choice == '7':
                print("\n🔷 Running MADDPG Baseline (Predator-Prey)...")
                run_script("train_maddpg_multi.py", ["predator_prey", "--baseline"])
            
            elif choice == '8':
                print("\n🟡 Running PPO Baseline (Predator-Prey)...")
                run_script("train_ppo_multi.py", ["predator_prey", "--baseline"])
            
            elif choice == '9':
                print("\n⚔️  Running I-GO-Explore Comparison: MADDPG vs PPO (Simple Spread)...")
                run_script("comparison.py", ["simple_spread"])
            
            elif choice == '10':
                print("\n⚔️  Running I-GO-Explore Comparison: MADDPG vs PPO (Predator-Prey)...")
                run_script("comparison.py", ["predator_prey"])
            
            elif choice == '11':
                print("\n⚔️  Running Baseline Comparison: MADDPG vs PPO (Simple Spread)...")
                run_script("comparison.py", ["simple_spread", "--baseline"])
            
            elif choice == '12':
                print("\n⚔️  Running Baseline Comparison: MADDPG vs PPO (Predator-Prey)...")
                run_script("comparison.py", ["predator_prey", "--baseline"])
            
            elif choice == '13':
                print("\n🌍 Running Multi-Environment I-GO-Explore Comparison...")
                run_script("multi_env_comparison.py")
            
            elif choice == '14':
                print("\n🌍 Running Multi-Environment Baseline Comparison...")
                run_script("multi_env_comparison.py", ["--baseline"])

            else:
                print("❌ Invalid choice. Please select 0-14.")

            if choice in ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14']:
                input("\nPress Enter to continue...")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Quick dependency check on startup
    if not check_dependencies():
        print("\n💡 Install missing packages with: pip install -r requirements.txt")
        sys.exit(1)
    
    main()
