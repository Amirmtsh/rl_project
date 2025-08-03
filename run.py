#!/usr/bin/env python3
"""
Script to run the I-GO-Explore with MADDPG algorithm
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("Requirements installed successfully!")

def run_training():
    """Run the training script"""
    print("Starting I-GO-Explore with MADDPG training...")
    subprocess.run([sys.executable, "main.py"])

if __name__ == "__main__":
    # Check if we're in the right directory
    if not os.path.exists("main.py"):
        print("Error: main.py not found. Please run this script from the project directory.")
        sys.exit(1)
    
    # Install requirements if needed
    try:
        import torch
        import pettingzoo
        print("Dependencies already installed.")
    except ImportError:
        install_requirements()
    
    # Run the training
    run_training()
