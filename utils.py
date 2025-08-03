import random
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = []
        self.capacity = capacity

    def push(self, obs, actions, rewards, next_obs):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append((obs, actions, rewards, next_obs))

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs = map(list, zip(*samples))
        obs = list(map(np.stack, zip(*obs)))
        actions = list(map(np.stack, zip(*actions)))
        rewards = list(map(np.stack, zip(*rewards)))
        next_obs = list(map(np.stack, zip(*next_obs)))
        return obs, actions, rewards, next_obs

    def __len__(self):
        return len(self.buffer)
