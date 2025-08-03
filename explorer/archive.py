import numpy as np
import random
from collections import defaultdict
import heapq

class StateArchive:
    def __init__(self, max_size=10000, cell_resolution=0.1, pop_probability=0.3):
        self.max_size = max_size
        self.cell_resolution = cell_resolution
        self.pop_probability = pop_probability
        
        # Use priority queue for efficient popping of best states
        self.buffer = []  # List of (negative_score, timestamp, state, metadata)
        self.cells = defaultdict(list)  # Cell -> list of state indices
        self.timestamp = 0
        
    def _get_cell_key(self, state):
        """Convert state to discrete cell for archive organization"""
        if isinstance(state, dict):
            # Handle simple_spread format (MPE environments)
            if 'agents_pos' in state:
                positions = np.array(state['agents_pos']).flatten()
                return tuple(np.round(positions / self.cell_resolution).astype(int))
            
            # Handle predator_prey format
            elif 'predator_positions' in state and 'prey_positions' in state:
                # Combine all agent positions for cell discretization
                all_positions = []
                all_positions.extend(state['predator_positions'].flatten())
                all_positions.extend(state['prey_positions'].flatten())
                # Also include prey alive status as it affects the state space
                all_positions.extend(state['prey_alive'].astype(float))
                positions = np.array(all_positions)
                return tuple(np.round(positions / self.cell_resolution).astype(int))
        
        return tuple([0])  # Fallback
    
    def add(self, state, score, metadata=None):
        """Add state to archive with given score"""
        cell_key = self._get_cell_key(state)
        self.timestamp += 1
        
        # Add to buffer (use negative score for max-heap behavior)
        entry = (-score, self.timestamp, state, metadata)
        heapq.heappush(self.buffer, entry)
        
        # Track cell membership
        state_idx = len(self.buffer) - 1
        self.cells[cell_key].append(state_idx)
        
        # Maintain max size by removing worst states
        while len(self.buffer) > self.max_size:
            self._remove_worst_state()
    
    def sample(self, temperature=1.0, use_pop=True):
        """Sample state from archive, optionally removing it"""
        if not self.buffer:
            return None
            
        if use_pop and random.random() < self.pop_probability:
            return self.pop()
        else:
            return self.sample_without_removal(temperature)
    
    def pop(self):
        """Remove and return the best state from archive"""
        if not self.buffer:
            return None
            
        # Get best state (lowest negative score = highest actual score)
        neg_score, timestamp, state, metadata = heapq.heappop(self.buffer)
        
        # Update cell tracking
        cell_key = self._get_cell_key(state)
        if cell_key in self.cells:
            # Remove from cell tracking (approximate - exact tracking is complex with heaps)
            if self.cells[cell_key]:
                self.cells[cell_key].pop()
                if not self.cells[cell_key]:
                    del self.cells[cell_key]
        
        return state
    
    def sample_without_removal(self, temperature=1.0):
        """Sample state without removing it from archive"""
        if not self.buffer:
            return None
            
        if temperature == 0:
            # Greedy: return best state
            return self.buffer[0][2]  # state part of best entry
        
        # Temperature-based sampling
        scores = [-entry[0] for entry in self.buffer]  # Convert back to positive
        if temperature != 1.0:
            scores = np.array(scores) / temperature
        
        # Softmax sampling
        exp_scores = np.exp(scores - np.max(scores))  # Numerical stability
        probs = exp_scores / np.sum(exp_scores)
        
        idx = np.random.choice(len(self.buffer), p=probs)
        return self.buffer[idx][2]  # Return state
    
    def _remove_worst_state(self):
        """Remove worst state when archive is full"""
        if self.buffer:
            # Find and remove worst state (highest negative score = lowest actual score)
            worst_idx = max(range(len(self.buffer)), key=lambda i: self.buffer[i][0])
            worst_entry = self.buffer[worst_idx]
            
            # Remove from buffer
            self.buffer[worst_idx] = self.buffer[-1]
            self.buffer.pop()
            
            # Update cell tracking
            cell_key = self._get_cell_key(worst_entry[2])
            if cell_key in self.cells and self.cells[cell_key]:
                self.cells[cell_key].pop()
                if not self.cells[cell_key]:
                    del self.cells[cell_key]
    
    def get_statistics(self):
        """Get archive statistics"""
        return {
            'total_states': len(self.buffer),
            'unique_cells': len(self.cells),
            'avg_states_per_cell': np.mean([len(states) for states in self.cells.values()]) if self.cells else 0,
            'best_score': -self.buffer[0][0] if self.buffer else 0,
            'worst_score': -max(self.buffer, key=lambda x: x[0])[0] if self.buffer else 0
        }
    
    def clear(self):
        """Clear the archive"""
        self.buffer.clear()
        self.cells.clear()
        self.timestamp = 0