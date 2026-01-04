# -*- coding: utf-8 -*-
"""
Prioritized Experience Replay (PER) Buffer Class.
"""

import random
import numpy as np
from typing import List, Tuple

from src.core import settings

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER) buffer for the DRL Agent.
    It samples experiences with high TD-error more frequently.

    Capacity: The number of pages in the buffer (deletes the oldest when full).
    Alpha (α): "How much to trust the priority?" (0 for uniform, 1 for full priority).
    Beta (β): "Bias blocker." It increases over time to ensure the agent learns more balancedly.
    TD-Error: The amount of surprise. The more surprised the agent is, the more "prioritized" that moment becomes.
    
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.alpha = settings.PER_ALPHA
        self.beta = settings.PER_BETA_START
        self.beta_increment = (1.0 - settings.PER_BETA_START) / settings.PER_BETA_FRAMES
        self.epsilon = settings.PER_EPSILON

        self.buffer: List[Tuple] = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0

    def add(self, state, action, reward, next_state, done):
        """
        Adds a new experience to the buffer.
        New experiences are added with the highest priority to ensure they are sampled at least once.
        """
        experience = (state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
            
        # Give the new experience the highest priority to guarantee it's selected at least once
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[List[Tuple], np.ndarray, np.ndarray]:
        """
        Samples a batch from the buffer based on priorities.

        Returns:
            Tuple: (sampled_experiences, indices, weights)
        """
        if len(self.buffer) == 0:
            return [], np.array([]), np.array([])
            
        # Calculate priority probabilities
        current_size = len(self.buffer)
        priorities = self.priorities[:current_size]
        probs = priorities ** self.alpha
        probs /= probs.sum()

        # Sampling
        indices = np.random.choice(current_size, batch_size, p=probs)
        experiences = [self.buffer[i] for i in indices]

        # Calculate Importance Sampling weights
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)
        
        # Update beta for the next step (annealing)
        self.beta = min(1.0, self.beta + self.beta_increment)

        return experiences, indices, weights

    def update_priorities(self, batch_indices: np.ndarray, batch_td_errors: np.ndarray):
        """
        Updates the priorities of the sampled experiences based on their TD-errors.
        """
        if batch_indices.size == 0:
            return

        priorities = np.abs(batch_td_errors) + self.epsilon
        
        # Update the values in the original priorities list
        for idx, priority in zip(batch_indices, priorities):
            self.priorities[idx] = priority

        # Update the new max_priority value
        self.max_priority = max(self.max_priority, np.max(priorities))

    def __len__(self) -> int:
        return len(self.buffer)
