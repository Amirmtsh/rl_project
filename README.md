# I-GO-Explore with MADDPG Multi-Agent Reinforcement Learning

This project implements the I-GO-Explore algorithm combined with Multi-Agent Deep Deterministic Policy Gradient (MADDPG) for multi-agent reinforcement learning environments.

## Overview

The implementation includes:
- **MADDPG Agents**: Multi-agent actor-critic algorithm for continuous control
- **Intrinsic Curiosity Module (ICM)**: Generates intrinsic rewards based on prediction errors
- **State Archive**: Stores interesting states discovered during exploration
- **I-GO-Explore**: Initializes episodes from archived states to improve exploration

## Project Structure

```
rl_project/
├── main.py                 # Main training script
├── config.py              # Configuration parameters
├── requirements.txt       # Python dependencies
├── utils.py               # Replay buffer implementation
├── run.py                 # Easy run script
├── agents/
│   ├── maddpg.py          # MADDPG agent implementation
│   └── icm.py             # Intrinsic Curiosity Module
├── env/
│   └── mpe_env.py         # Environment wrapper for MPE
└── explorer/
    └── archive.py         # State archive for exploration
```

## Algorithm Components

### 1. MADDPG (Multi-Agent DDPG)
- Centralized training, decentralized execution
- Each agent has its own actor-critic network
- Critics observe global state and all actions during training
- Actors only observe local observations during execution

### 2. Intrinsic Curiosity Module (ICM)
- Forward model predicts next state features from current features and actions
- Inverse model predicts actions from current and next state features
- Intrinsic reward based on forward model prediction error
- Encourages exploration of novel states

### 3. I-GO-Explore
- Archives interesting states based on intrinsic reward threshold
- Randomly initializes episodes from archived states
- Improves exploration by revisiting promising areas

### 4. State Archive
- Stores states with high intrinsic rewards
- Maintains capacity limit and sorts by reward
- Enables reset to previously discovered interesting states

## Installation

1. **Install Python 3.8+**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training**:
   ```bash
   python main.py
   ```
   Or use the convenience script:
   ```bash
   python run.py
   ```

## Configuration

Edit `config.py` or modify the constants in `main.py` to adjust hyperparameters:

- `EPISODES`: Number of training episodes (default: 10000)
- `MAX_STEPS`: Maximum steps per episode (default: 25)
- `BATCH_SIZE`: Replay buffer batch size (default: 1024)
- `GAMMA`: Discount factor (default: 0.95)
- `TAU`: Soft update parameter (default: 0.01)
- `LR`: Learning rate (default: 1e-3)
- `ALPHA`: Intrinsic reward weight (default: 0.01)
- `ARCHIVE_PROB`: Probability of starting from archive (default: 0.3)
- `CURIOSITY_THRESHOLD`: Threshold for archiving states (default: 0.05)

## Environment

The default environment is `simple_spread_v3` from PettingZoo MPE:
- 3 agents need to cover 3 landmarks
- Agents receive rewards for covering landmarks
- Penalties for collisions between agents

To change environments, modify the `make_env()` function in `env/mpe_env.py`.

## Key Features

### Multi-Agent Coordination
- MADDPG enables learning in multi-agent settings
- Centralized critics help with non-stationarity
- Decentralized actors enable scalable execution

### Exploration Enhancement
- ICM provides intrinsic motivation for exploration
- State archive maintains discovered interesting states
- I-GO-Explore restarts from promising locations

### Modular Design
- Easy to swap different environments
- Configurable hyperparameters
- Extensible architecture for new algorithms

## Expected Output

During training, you'll see:
```
Environment initialized:
  Number of agents: 3
  Agent names: ['agent_0', 'agent_1', 'agent_2']
  Observation dimension: 18
  Action dimension: 5
[Episode 0] Rewards: [-13.15 -13.15 -13.15]
[Episode 1] Rewards: [-11.28 -11.28 -11.28]
...
```

## Troubleshooting

1. **Import errors**: Make sure all dependencies are installed
2. **CUDA errors**: The code automatically detects GPU availability
3. **Environment issues**: Ensure PettingZoo MPE environments are properly installed
4. **Memory issues**: Reduce batch size or replay buffer capacity

## References

- MADDPG: [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275)
- ICM: [Curiosity-driven Exploration by Self-supervised Prediction](https://arxiv.org/abs/1705.05363)
- Go-Explore: [Go-Explore: a New Approach for Hard-Exploration Problems](https://arxiv.org/abs/1901.10995)
- PettingZoo: [PettingZoo: Gym for Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2009.14471)
