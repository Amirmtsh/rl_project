# I-GO-Explore Multi-Agent Reinforcement Learning Framework

This project implements a comprehensive multi-agent reinforcement learning framework combining I-GO-Explore with both MADDPG and PPO algorithms for enhanced exploration in multi-agent environments.

## Overview

The implementation includes:
- **MADDPG Agents**: Multi-agent actor-critic algorithm for continuous control
- **PPO Agents**: Proximal Policy Optimization for multi-agent settings
- **Intrinsic Curiosity Module (ICM)**: Generates intrinsic rewards based on prediction errors
- **State Archive**: Stores interesting states discovered during exploration
- **I-GO-Explore**: Initializes episodes from archived states to improve exploration
- **Multi-Environment Support**: Simple Spread, Predator-Prey, and more
- **Comprehensive Analysis Tools**: Performance comparison and visualization

## Project Structure

```
rl_project/
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
├── utils.py                         # Replay buffer implementation
├── launcher.py                      # Easy launcher for experiments
├── comparison.py                    # Algorithm comparison utilities
├── multi_env_comparison.py         # Multi-environment comparison framework
├── archive_vs_baseline_comparison.py # Archive vs baseline analysis
├── train_maddpg.py                  # Single MADDPG training
├── train_maddpg_multi.py           # Multi-environment MADDPG training
├── train_ppo.py                     # Single PPO training
├── train_ppo_multi.py              # Multi-environment PPO training
├── agents/
│   ├── maddpg.py                   # MADDPG agent implementation
│   ├── ppo.py                      # PPO agent implementation
│   └── icm.py                      # Intrinsic Curiosity Module
├── env/
│   ├── mpe_env.py                  # Environment wrapper for MPE
│   ├── multi_env.py                # Multi-environment handler
│   └── partial_obs_env.py          # Partial observability wrapper
├── explorer/
│   └── archive.py                  # State archive for exploration
└── results/                        # Training results and plots
```

## Algorithm Components

### 1. MADDPG (Multi-Agent DDPG)
- Centralized training, decentralized execution
- Each agent has its own actor-critic network
- Critics observe global state and all actions during training
- Actors only observe local observations during execution

### 2. PPO (Proximal Policy Optimization)
- Policy gradient method with clipped objective
- More stable than vanilla policy gradients
- Adapted for multi-agent settings with shared value functions
- Better sample efficiency in many environments

### 3. Intrinsic Curiosity Module (ICM)
- Forward model predicts next state features from current features and actions
- Inverse model predicts actions from current and next state features
- Intrinsic reward based on forward model prediction error
- Encourages exploration of novel states

### 4. I-GO-Explore
- Archives interesting states based on intrinsic reward threshold
- Randomly initializes episodes from archived states
- Improves exploration by revisiting promising areas
- Can be enabled/disabled for baseline comparisons

### 5. State Archive
- Stores states with high intrinsic rewards
- Maintains capacity limit and sorts by reward
- Enables reset to previously discovered interesting states
- Tracks unique state positions and archive usage statistics

## Installation

1. **Install Python 3.8+**

2. **Clone the repository**:
   ```bash
   git clone https://github.com/Amirmtsh/rl_project.git
   cd rl_project
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start - Single Training

1. **Train MADDPG with I-GO-Explore**:
   ```bash
   python train_maddpg.py
   ```

2. **Train PPO with I-GO-Explore**:
   ```bash
   python train_ppo.py
   ```

### Multi-Environment Comparison

1. **Run comprehensive comparison**:
   ```bash
   python multi_env_comparison.py
   ```

2. **Compare algorithms across environments**:
   ```bash
   python launcher.py
   ```

### Analyze Existing Results

```bash
python archive_vs_baseline_comparison.py
```

### Available Training Scripts

- `train_maddpg.py` - Single environment MADDPG training
- `train_ppo.py` - Single environment PPO training
- `train_maddpg_multi.py` - Multi-environment MADDPG training
- `train_ppo_multi.py` - Multi-environment PPO training

## Configuration

The training scripts include configurable hyperparameters:

### Core Training Parameters
- `episodes`: Number of training episodes (default: 500)
- `max_steps`: Maximum steps per episode (default: 25)
- `batch_size`: Replay buffer batch size (default: 1024)
- `gamma`: Discount factor (default: 0.95)
- `tau`: Soft update parameter (default: 0.01)
- `lr`: Learning rate (default: 1e-3)

### I-GO-Explore Parameters
- `alpha`: Intrinsic reward weight (default: 0.1)
- `archive_prob`: Probability of starting from archive (default: 0.5)
- `curiosity_threshold`: Threshold for archiving states (default: 0.1)
- `enable_archive`: Enable/disable I-GO-Explore (default: True)

### Environment Configuration
- `env_type`: Environment to use ('simple_spread', 'predator_prey', etc.)
- `observation_type`: 'full' or 'partial' observability
- `difficulty`: Environment difficulty level

## Supported Environments

### 1. Simple Spread (simple_spread)
- 3 agents need to cover 3 landmarks
- Cooperative task with collision penalties
- Continuous action space
- Challenge: Coordination and coverage optimization

### 2. Predator-Prey (predator_prey)
- Predators chase prey in a bounded environment
- Mixed cooperative-competitive dynamics
- Asymmetric agent capabilities
- Challenge: Strategy learning and adaptation

### 3. Multi-Environment Support
- Easy environment switching via configuration
- Consistent API across different environments
- Automatic environment detection and setup

## Key Features

### Multi-Algorithm Support
- MADDPG for continuous control tasks
- PPO for stable policy learning
- Direct algorithm comparison capabilities
- Baseline vs I-GO-Explore comparisons

### Advanced Exploration
- ICM provides intrinsic motivation for exploration
- State archive maintains discovered interesting states
- I-GO-Explore restarts from promising locations
- Comprehensive exploration metrics tracking

### Analysis and Visualization
- Automatic plot generation for training results
- Multi-environment performance comparison
- Archive vs baseline analysis tools
- Statistical significance testing
- Export capabilities for further analysis

### Modular Design
- Easy to swap different environments
- Configurable hyperparameters
- Extensible architecture for new algorithms
- Clean separation of concerns

### Research Features
- Detailed logging of exploration metrics
- Archive usage statistics
- State coverage analysis
- Learning progress tracking
- Multiple runs aggregation

## Expected Output

### During Training
```
🚀 Starting MADDPG + I-GO-Explore Training
Environment: Simple Spread (MPE)
🌟 I-GO-Explore Mode: ENABLED

Environment initialized:
  Number of agents: 3
  Agent names: ['agent_0', 'agent_1', 'agent_2']
  Observation dimension: 18
  Action dimension: 5

[Episode 0] Rewards: [-13.15 -13.15 -13.15] | Archive: 0 states | Exploration bonus: 0.15
[Episode 1] Rewards: [-11.28 -11.28 -11.28] | Archive: 5 states | Exploration bonus: 0.12
[Episode 50] Rewards: [-8.45 -8.45 -8.45] | Archive: 23 states | From archive: True
...
Training complete! Results saved to: results/maddpg_simple_spread_20250809_143027.json
```

### Comparison Results
```
🔄 Multi-Environment Algorithm Comparison - I-GO-EXPLORE
MADDPG vs PPO on Multiple Multi-Agent Environments

🌍 TESTING ENVIRONMENT: SIMPLE_SPREAD
🔵 Running MADDPG + I-GO-Explore on simple_spread (2 runs)...
✅ MADDPG Run 1 completed - Final Avg Reward: -6.23
✅ MADDPG Run 2 completed - Final Avg Reward: -5.87

🟠 Running PPO + I-GO-Explore on simple_spread (2 runs)...
✅ PPO Run 1 completed - Final Avg Reward: -7.45
✅ PPO Run 2 completed - Final Avg Reward: -6.98

📊 Analysis plots saved to: results/
```

### Generated Analysis Files
The framework automatically generates:
- Learning curves for each algorithm
- Performance comparison charts
- Exploration efficiency radar plots
- Archive usage statistics
- Statistical analysis reports

## Troubleshooting

### Common Issues

1. **Import errors**: 
   ```bash
   pip install -r requirements.txt
   ```
   Make sure all dependencies are installed correctly

2. **CUDA errors**: 
   - The code automatically detects GPU availability
   - Falls back to CPU if CUDA is unavailable
   - Check PyTorch CUDA installation if needed

3. **Environment issues**: 
   ```bash
   pip install pettingzoo[mpe]
   ```
   Ensure PettingZoo MPE environments are properly installed

4. **Memory issues**: 
   - Reduce `batch_size` in training scripts
   - Decrease replay buffer `capacity`
   - Lower number of `episodes` for initial testing

5. **Training instability**:
   - Adjust learning rates (`lr_actor`, `lr_critic`)
   - Modify `tau` for target network updates
   - Check `alpha` weight for intrinsic rewards

6. **File not found errors**:
   - Run scripts from the project root directory
   - Check that `results/` folder exists
   - Verify JSON file paths for analysis scripts

### Performance Tips

- Use GPU for faster training when available
- Start with fewer episodes for initial testing
- Monitor archive size growth for I-GO-Explore effectiveness
- Compare baseline vs archive results for validation

## References

- **MADDPG**: [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275)
- **PPO**: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- **ICM**: [Curiosity-driven Exploration by Self-supervised Prediction](https://arxiv.org/abs/1705.05363)
- **Go-Explore**: [Go-Explore: a New Approach for Hard-Exploration Problems](https://arxiv.org/abs/1901.10995)
- **PettingZoo**: [PettingZoo: Gym for Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2009.14471)
- **MPE**: [Multi-Agent Particle Environment](https://github.com/openai/multiagent-particle-envs)

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{rl_project_igo_explore,
  title={I-GO-Explore Multi-Agent Reinforcement Learning Framework},
  author={Your Name},
  year={2025},
  howpublished={\url{https://github.com/Amirmtsh/rl_project}}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
