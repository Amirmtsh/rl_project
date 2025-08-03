"""
Test the archive fix for predator-prey environment cell discretization
"""
import numpy as np
from explorer.archive import StateArchive
from env.partial_obs_env import PartialObsPredatorPreyEnv

def test_archive_cell_discretization():
    """Test that the archive now properly discretizes predator-prey states"""
    print("Testing archive cell discretization fix...")
    
    # Create environment and archive
    env = PartialObsPredatorPreyEnv()
    archive = StateArchive(cell_resolution=0.1)
    
    # Reset environment and get initial state
    env.reset()
    state1 = env.get_state()
    
    print(f"State 1 format: {list(state1.keys())}")
    print(f"Predator positions: {state1['predator_positions']}")
    print(f"Prey positions: {state1['prey_positions']}")
    print(f"Prey alive: {state1['prey_alive']}")
    
    # Get cell key for initial state
    cell1 = archive._get_cell_key(state1)
    print(f"Cell 1: {len(cell1)} dimensions, first few: {cell1[:10]}")
    
    # Move agents and get new state
    env.predator_positions += np.random.uniform(-0.2, 0.2, (2, 2))
    env.prey_positions += np.random.uniform(-0.2, 0.2, (3, 2))
    state2 = env.get_state()
    
    cell2 = archive._get_cell_key(state2)
    print(f"Cell 2: {len(cell2)} dimensions, first few: {cell2[:10]}")
    
    # Check if cells are different
    print(f"Cells are different: {cell1 != cell2}")
    
    # Test with multiple random states
    unique_cells = set()
    for i in range(100):
        env.predator_positions = np.random.uniform(-1, 1, (2, 2))
        env.prey_positions = np.random.uniform(-1, 1, (3, 2))
        env.prey_alive = np.random.choice([True, False], 3)
        state = env.get_state()
        cell = archive._get_cell_key(state)
        unique_cells.add(cell)
    
    print(f"Unique cells discovered in 100 random states: {len(unique_cells)}")
    
    if len(unique_cells) > 10:
        print("✅ Archive fix is working! Multiple unique cells discovered.")
        return True
    else:
        print("❌ Archive fix may not be working properly.")
        return False

if __name__ == "__main__":
    test_archive_cell_discretization()
