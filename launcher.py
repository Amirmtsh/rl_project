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
    print("\n" + "="*60)
    print("🚀 I-GO-EXPLORE ALGORITHM LAUNCHER")
    print("Multi-Agent Reinforcement Learning Comparison")
    print("="*60)
    print()
    print("Choose an option:")
    print("1. 🔵 Run MADDPG + I-GO-Explore (Simple Spread)")
    print("2. 🟠 Run PPO + I-GO-Explore (Simple Spread)")
    print("3. 🔵 Run MADDPG + I-GO-Explore (Predator-Prey)")
    print("4. 🟠 Run PPO + I-GO-Explore (Predator-Prey)")
    print("5. ⚔️  Compare MADDPG vs PPO (Simple Spread)")
    print("6. ⚔️  Compare MADDPG vs PPO (Predator-Prey)")
    print("7. 🌍 Multi-Environment Comparison (Both environments)")
    print("8. 📊 View existing results")
    print("9. 📚 Show documentation")
    print("10. 🔧 Check environment")
    print("0. ❌ Exit")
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

def view_results():
    """Show available result files"""
    results_dir = "results"
    if not os.path.exists(results_dir):
        print("📂 No results directory found. Run some experiments first!")
        return
    
    files = [f for f in os.listdir(results_dir) if f.endswith(('.json', '.txt', '.png'))]
    if not files:
        print("📂 No result files found. Run some experiments first!")
        return
    
    print("\n📊 Available Results:")
    print("-" * 40)
    for i, file in enumerate(sorted(files), 1):
        print(f"{i:2d}. {file}")
    
    print("\nResult files are stored in the 'results/' directory")
    print("- .json files: Raw experimental data")
    print("- .txt files: Analysis reports")
    print("- .png files: Visualization plots")

def show_documentation():
    """Display project documentation"""
    doc_files = ["PROJECT_README.md", "I_GO_EXPLORE_README.md", "README.md"]
    
    print("\n📚 Documentation:")
    print("-" * 40)
    
    for doc in doc_files:
        if os.path.exists(doc):
            print(f"✅ {doc}")
        else:
            print(f"❌ {doc} (missing)")
    
    print("\nKey Files:")
    print("- PROJECT_README.md: Complete project overview")
    print("- I_GO_EXPLORE_README.md: Algorithm technical details")
    print("- comparison.py: Interactive comparison framework")
    print("- train_maddpg.py: MADDPG + I-GO-Explore")
    print("- train_ppo.py: PPO + I-GO-Explore")

def check_environment():
    """Test environment and basic functionality"""
    print("\n🔧 Environment Check:")
    print("-" * 40)
    
    # Check Python version
    print(f"Python version: {sys.version}")
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Test environment import
    try:
        from env.mpe_env import make_env
        env = make_env()
        obs = env.reset()
        print("✅ Environment creation successful")
        env.close()
    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        return
    
    # Test agent imports
    try:
        from agents.maddpg import MADDPGAgent
        from agents.ppo import PPOAgent
        from agents.icm import ICM
        from explorer.archive import StateArchive
        print("✅ All agent modules imported successfully")
    except Exception as e:
        print(f"❌ Agent import failed: {e}")
        return
    
    print("✅ Environment check completed successfully!")

def main():
    """Main launcher function"""
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (0-10): ").strip()
            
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
                print("\n⚔️  Running Single-Environment Comparison (Simple Spread)...")
                run_script("comparison.py")
            
            elif choice == '6':
                print("\n⚔️  Running Single-Environment Comparison (Predator-Prey)...")
                # Note: Would need to modify comparison.py to accept env parameter
                run_script("comparison.py")
            
            elif choice == '7':
                print("\n🌍 Running Multi-Environment Comparison...")
                run_script("multi_env_comparison.py")
            
            elif choice == '8':
                view_results()
            
            elif choice == '9':
                show_documentation()
            
            elif choice == '10':
                check_environment()
            
            else:
                print("❌ Invalid choice. Please select 0-10.")
            
            if choice in ['1', '2', '3', '4', '5', '6', '7']:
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
