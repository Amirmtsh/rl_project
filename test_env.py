#!/usr/bin/env python3
"""
Test script to verify the environment setup
"""

import sys
import traceback

try:
    # Test basic imports
    print("Testing imports...")
    import numpy as np
    import torch
    print("✓ NumPy and PyTorch imported successfully")
    
    # Test PettingZoo import
    from pettingzoo.mpe import simple_spread_v3
    print("✓ PettingZoo imported successfully")
    
    # Test environment creation
    print("\nTesting environment creation...")
    from env.mpe_env import make_env, get_state, set_state
    env = make_env()
    print("✓ Environment created successfully")
    
    # Test environment reset
    print("\nTesting environment reset...")
    obs = env.reset()
    print(f"✓ Environment reset successfully")
    print(f"  Reset return type: {type(obs)}")
    
    # Handle tuple return
    if isinstance(obs, tuple):
        obs = obs[0]
        print("  Extracted observations from tuple")
    
    print(f"  Observation type: {type(obs)}")
    print(f"  Agent names: {list(obs.keys()) if isinstance(obs, dict) else 'Not a dict'}")
    
    if isinstance(obs, dict) and len(obs) > 0:
        agent_name = list(obs.keys())[0]
        print(f"  Sample observation shape: {np.array(obs[agent_name]).shape}")
        print(f"  Sample observation: {obs[agent_name][:5]}...")  # First 5 elements
        
        # Test action space
        action_space = env.action_space(agent_name)
        print(f"  Action space type: {type(action_space)}")
        print(f"  Action space: {action_space}")
        
        # Test step
        print("\nTesting environment step...")
        actions = {agent: action_space.sample() for agent in obs.keys()}
        print(f"  Sample actions: {actions}")
        
        step_result = env.step(actions)
        print(f"  Step result length: {len(step_result)}")
        print(f"  Step result types: {[type(x) for x in step_result]}")
        
    env.close()
    print("\n✓ All tests passed! Environment is working correctly.")
    
except Exception as e:
    print(f"\n✗ Error occurred: {e}")
    print("\nFull traceback:")
    traceback.print_exc()
    sys.exit(1)
