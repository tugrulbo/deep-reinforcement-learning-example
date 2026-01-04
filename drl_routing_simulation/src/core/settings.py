# -*- coding: utf-8 -*-
"""
Central Configuration File
This file contains all constants and hyperparameters for the simulation.
"""
import torch

# Device Configuration (CPU or GPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- General Simulation Settings ---
SIMULATION_EPISODES = 2000          # Total number of episodes to run
MAX_STEPS_PER_EPISODE = 100         # Maximum steps per episode (to prevent loops)

# --- Network and Node Parameters ---
WINDOW_SIZE = 50                    # Sliding window size (N) for Trust Score
INITIAL_HISTORICAL_CREDIT = 100     # Initial 'credit' for nodes
GREY_HOLE_ATTACK_PROBABILITY = 0.5  # Probability of a Grey-Hole attacker dropping a packet

# --- DRL Agent (DQN) Hyperparameters ---
GAMMA = 0.99                        # Discount factor for future rewards
EPSILON_START = 1.0                 # Initial epsilon value for exploration
EPSILON_END = 0.01                  # Minimum epsilon value
EPSILON_DECAY = 10000               # Epsilon decay rate
BATCH_SIZE = 64                     # Sample size to be taken from the Replay Buffer
BUFFER_SIZE = 50000                 # Maximum capacity of the Replay Buffer
LEARNING_RATE = 1e-4                # Learning rate for the Adam optimizer
SOFT_UPDATE_TAU = 0.01              # Tau value for Target Network update

# --- Replay Buffer (PER) Settings ---
PER_ALPHA = 0.6                     # Prioritization exponent (0: uniform, 1: full priority)
PER_BETA_START = 0.4                # Initial beta value for importance-sampling
PER_BETA_FRAMES = 100000            # Number of frames/steps for beta to reach 1.0
PER_EPSILON = 1e-5                  # A small value that prevents priority from being zero

# --- Custom Mechanism Parameters ---
# Dynamic Penalty
# Base penalty value for the formula P(t) = P_base * (2 - ε)
PENALTY_BASE = 1.0

# Active Probing
ACTIVE_PROBING_THRESHOLD = 0.3      # Active probing starts when the trust score falls below this threshold
ACTIVE_PROBING_REWARD_STEP = 0.05   # Increase to be added to the trust score after successful probing

# Deadlock Avoidance
BOLTZMANN_TEMP = 0.2                # Temperature parameter for Boltzmann exploration

# --- Reward Shaping ---
# R = R_target + (Hop_Count * HOP_PENALTY) - (Latency * LATENCY_PENALTY)
REWARD_TARGET = 100.0               # Reward for reaching the target
HOP_PENALTY = -0.1                  # Penalty for each hop
LATENCY_PENALTY = -0.05             # Penalty for latency
FAILURE_PENALTY = -25.0             # General penalty for the case where the packet fails to reach the target
