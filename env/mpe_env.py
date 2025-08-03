from pettingzoo.mpe import simple_spread_v3
import numpy as np

def make_env():
    env = simple_spread_v3.parallel_env(render_mode=None)
    return env

def get_state(env):
    """Get the current state of all agents"""
    try:
        # Try to access the world from the environment
        world = env.unwrapped.world if hasattr(env, 'unwrapped') else env.world
        return {
            "agents_pos": [agent.state.p_pos.copy() for agent in world.agents],
            "agents_vel": [agent.state.p_vel.copy() for agent in world.agents],
            "landmarks_pos": [landmark.state.p_pos.copy() for landmark in world.landmarks]
        }
    except AttributeError:
        # Fallback: return a simple state representation
        return {"episode_step": getattr(env, '_step_count', 0)}

def set_state(env, state):
    """Set the state of all agents"""
    try:
        # Try to access the world from the environment
        world = env.unwrapped.world if hasattr(env, 'unwrapped') else env.world
        if "agents_pos" in state:
            for i, agent in enumerate(world.agents):
                agent.state.p_pos = state["agents_pos"][i].copy()
                agent.state.p_vel = state["agents_vel"][i].copy()
            for i, landmark in enumerate(world.landmarks):
                landmark.state.p_pos = state["landmarks_pos"][i].copy()
    except (AttributeError, KeyError, IndexError):
        # Fallback: reset the environment if state setting fails
        env.reset()
