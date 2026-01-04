# -*- coding: utf-8 -*-
"""
DQN Agent and associated Neural Network Model.
"""
import math
import random
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from src.core import settings
from src.agent.replay_buffer import PrioritizedReplayBuffer

# Default maximum number of neighbors to keep the state vector at a fixed size.
# In a real application, this could be dynamically adjusted based on the network topology.
MAX_NEIGHBORS = 10 
# Number of features we use for each neighbor in the state.
FEATURES_PER_NEIGHBOR = 3 # (trust_score, belief, historical_credit)
STATE_DIM = MAX_NEIGHBORS * FEATURES_PER_NEIGHBOR

class DQN_MLP(nn.Module):
    """A simple Multi-Layer Perceptron (MLP) neural network model."""
    def __init__(self, input_dim: int, output_dim: int):
        super(DQN_MLP, self).__init__()
        self.layer1 = nn.Linear(input_dim, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

class DQNAgent:
    """
    The DQN Agent learns to navigate the network.
    """
    def __init__(self, buffer: PrioritizedReplayBuffer):
        self.action_dim = MAX_NEIGHBORS
        
        # Policy-Net: for immediate decisions, Target-Net: to stabilize learning targets.
        self.policy_net = DQN_MLP(STATE_DIM, self.action_dim).to(settings.DEVICE)
        self.target_net = DQN_MLP(STATE_DIM, self.action_dim).to(settings.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # Runs in evaluation mode only

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=settings.LEARNING_RATE)
        self.buffer = buffer
        self.steps_done = 0

    def _process_state(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        Converts the dictionary-formatted state from the environment into a fixed-size tensor.
        """
        neighbors = state['neighbors']
        # Sort neighbors by ID to ensure consistency
        neighbors.sort(key=lambda n: n['id'])
        
        state_vector = np.zeros(STATE_DIM, dtype=np.float32)
        
        for i, neighbor in enumerate(neighbors):
            if i >= MAX_NEIGHBORS:
                break
            # Normalizing data can improve learning, for now we use raw data.
            state_vector[i * FEATURES_PER_NEIGHBOR + 0] = neighbor['trust_score']
            state_vector[i * FEATURES_PER_NEIGHBOR + 1] = neighbor['belief']
            state_vector[i * FEATURES_PER_NEIGHBOR + 2] = neighbor['historical_credit'] / 100.0 # Normalization
            
        return torch.from_numpy(state_vector).unsqueeze(0).to(settings.DEVICE)

    def choose_action(self, state: Dict[str, Any]) -> int:
        """
        Chooses the next action using the Epsilon-Greedy strategy.
        """
        num_neighbors = len(state['neighbors'])
        if num_neighbors == 0:
            # No place to go, this situation needs to be handled
            # In practice, this should result in a dead-end and a large negative penalty
            return -1 # Invalid action

        # Calculate Epsilon (Exploration) Value
        epsilon = settings.EPSILON_END + (settings.EPSILON_START - settings.EPSILON_END) * \
                  math.exp(-1. * self.steps_done / settings.EPSILON_DECAY)
        self.steps_done += 1
        
        # --- Deadlock Avoidance Check ---
        # As in `algorithm.md`, if all neighbors are untrustworthy, apply Boltzmann exploration
        # Here we can do a simple threshold check
        # Boltzmann Exploration, also known as Softmax Action Selection, is a probabilistic method
        # for an agent to explore the world by giving other options a chance, instead of just
        # choosing the best path (exploitation).
        trust_scores = [n['trust_score'] for n in state['neighbors']]
        if all(ts < settings.ACTIVE_PROBING_THRESHOLD for ts in trust_scores):
            # Perform probabilistic selection with Softmax (Boltzmann)
            with torch.no_grad():
                processed_state = self._process_state(state)
                q_values = self.policy_net(processed_state)[0]
                # Mask invalid actions
                q_values[num_neighbors:] = -float('inf')
                # Boltzmann distribution
                prob_dist = F.softmax(q_values[:num_neighbors] / settings.BOLTZMANN_TEMP, dim=0)
                return torch.multinomial(prob_dist, 1).item()

        # --- Epsilon-Greedy Selection ---
        if random.random() < epsilon:
            # Explore: choose a random neighbor
            return random.randrange(num_neighbors)
        else:
            # Exploit: choose the neighbor with the best Q-value
            with torch.no_grad():
                processed_state = self._process_state(state)
                q_values = self.policy_net(processed_state)[0]
                # Ensure that invalid actions (if num_neighbors < MAX_NEIGHBORS)
                # are not selected.
                q_values[num_neighbors:] = -float('inf') 
                return q_values.argmax().item()

    def learn(self):
        """
        Trains the agent by sampling a batch of experiences from the buffer.
        """
        if len(self.buffer) < settings.BATCH_SIZE:
            return

        experiences, indices, weights = self.buffer.sample(settings.BATCH_SIZE)
        
        # Convert experiences to tensors
        batch_states = [self._process_state(e[0]) for e in experiences]
        batch_actions = [e[1] for e in experiences]
        batch_rewards = [e[2] for e in experiences]
        batch_next_states = [self._process_state(e[3]) for e in experiences]
        batch_dones = [e[4] for e in experiences]
        
        states_tensor = torch.cat(batch_states).to(settings.DEVICE)
        actions_tensor = torch.LongTensor(batch_actions).unsqueeze(1).to(settings.DEVICE)
        rewards_tensor = torch.FloatTensor(batch_rewards).to(settings.DEVICE)
        next_states_tensor = torch.cat(batch_next_states).to(settings.DEVICE)
        dones_tensor = torch.BoolTensor(batch_dones).to(settings.DEVICE)
        weights_tensor = torch.FloatTensor(weights).to(settings.DEVICE)

        # Calculate current Q values: Q(s, a)
        current_q_values = self.policy_net(states_tensor).gather(1, actions_tensor)

        # Calculate Q values of next states: max_a' Q(s', a')
        with torch.no_grad():
            next_q_values = self.target_net(next_states_tensor).max(1)[0]
            # If the episode is finished, the value of the next state is zero.
            next_q_values[dones_tensor] = 0.0

        # Calculate the expected Q value (TD Target)
        expected_q_values = (next_q_values * settings.GAMMA) + rewards_tensor
        
        # Calculate the loss (Huber Loss, with PER weights)
        td_errors = expected_q_values.unsqueeze(1) - current_q_values
        loss = (F.smooth_l1_loss(current_q_values, expected_q_values.unsqueeze(1), reduction='none') * weights_tensor.unsqueeze(1)).mean()

        # Update the model
        self.optimizer.zero_grad()
        loss.backward()
        # To prevent gradient explosion
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        # Update priorities in the buffer
        self.buffer.update_priorities(indices, td_errors.detach().cpu().numpy().flatten())

    def soft_update_target_net(self):
        """Slowly brings the target network closer to the policy network."""
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*settings.SOFT_UPDATE_TAU + target_net_state_dict[key]*(1-settings.SOFT_UPDATE_TAU)
        self.target_net.load_state_dict(target_net_state_dict)
