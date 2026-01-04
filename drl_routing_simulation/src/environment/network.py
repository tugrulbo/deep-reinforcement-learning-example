# -*- coding: utf-8 -*-
"""
Network Environment Class
This class manages the network of nodes and serves as an environment for the DRL agent.
"""

import numpy as np
import random
from typing import Dict, Any, Tuple, List

from src.core import settings
from src.environment.node import Node

# An example network topology for the simulation
# The 'neighbors' key indicates which other nodes that node is connected to.
# If 'is_attacker' is True, that node is a Grey-Hole attacker.
DEFAULT_TOPOLOGY = {
    'A': {'neighbors': ['B', 'C'], 'historical_credit': 100},
    'B': {'neighbors': ['A', 'D', 'E'], 'historical_credit': 50},
    'C': {'neighbors': ['A', 'F'], 'historical_credit': 20, 'is_attacker': True}, # This is an attacker
    'D': {'neighbors': ['B'], 'historical_credit': 80},
    'E': {'neighbors': ['B', 'G', 'H'], 'historical_credit': 10},
    'F': {'neighbors': ['C', 'I'], 'historical_credit': 90},
    'G': {'neighbors': ['E'], 'historical_credit': 100},
    'H': {'neighbors': ['E', 'J'], 'historical_credit': 5},
    'I': {'neighbors': ['F', 'J'], 'historical_credit': 15},
    'J': {'neighbors': ['H', 'I'], 'historical_credit': 100} # Target Node
}


class NetworkEnvironment:
    """
    Network simulation environment for the DRL Agent.
    """
    def __init__(self, topology: Dict = None, source_id: str = 'A', target_id: str = 'J'):
        if topology is None:
            topology = DEFAULT_TOPOLOGY
        
        self.topology = topology
        self.source_id = source_id
        self.target_id = target_id
        
        self.nodes: Dict[str, Node] = {}
        self._create_network()

        self.current_node: Node = self.nodes[self.source_id]
        self.steps_taken = 0
        self.total_latency = 0.0

    def _create_network(self):
        """Creates Node objects and their neighborhoods based on the topology definition."""
        # Step 1: Create Node objects
        for node_id, attrs in self.topology.items():
            self.nodes[node_id] = Node(
                node_id=node_id,
                historical_credit=attrs.get('historical_credit', 10),
                is_attacker=attrs.get('is_attacker', False)
            )
        
        # Step 2: Establish neighborhood relationships
        for node_id, attrs in self.topology.items():
            for neighbor_id in attrs['neighbors']:
                if neighbor_id in self.nodes:
                    self.nodes[node_id].add_neighbor(self.nodes[neighbor_id])

    def _get_state(self) -> Dict[str, Any]:
        """
        Returns a dictionary representing the current state for the agent.
        State: current node and metrics of its neighbors.
        """
        # Collect information from neighboring nodes
        neighbor_info = []
        for neighbor in self.current_node.neighbors:
            neighbor_info.append({
                'id': neighbor.id,
                'trust_score': neighbor.trust_score,
                'belief': neighbor.belief,
                'historical_credit': neighbor.historical_credit
            })
            
        return {
            'current_node_id': self.current_node.id,
            'neighbors': neighbor_info,
            'steps_taken': self.steps_taken
        }

    def reset(self) -> Dict[str, Any]:
        """Resets the environment for a new episode."""
        self.current_node = self.nodes[self.source_id]
        self.steps_taken = 0
        self.total_latency = 0.0
        # Note: Node metrics (trust, belief) are not reset between episodes.
        # This ensures that learning is persistent.
        return self._get_state()

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Executes the action chosen by the agent and returns the result.

        Args:
            action (int): The index of the neighbor node chosen by the agent.

        Returns:
            Tuple[Dict, float, bool, Dict]: (new_state, reward, done, info)
        """
        if not (0 <= action < len(self.current_node.neighbors)):
            raise ValueError(f"Invalid action: {action}. There are {len(self.current_node.neighbors)} neighbors for this node.")

        # 1. Select the next node based on the action
        next_node = self.current_node.neighbors[action]
        
        # 2. Add step and latency costs
        self.steps_taken += 1
        latency_this_step = random.uniform(0.5, 1.5) # Simulate a random latency
        self.total_latency += latency_this_step
        
        # 3. Simulate the packet processing behavior of the next node
        is_success = next_node.process_packet()
        
        # 4. Update the node's transmission record and metrics
        next_node.update_transmission_record(is_success)
        
        # 5. Determine the result and reward
        done = False
        info = {'cause': ''}
        
        if not is_success:
            # Packet dropped, episode ends
            reward = settings.FAILURE_PENALTY + \
                     (self.steps_taken * settings.HOP_PENALTY) + \
                     (self.total_latency * settings.LATENCY_PENALTY)
            done = True
            info['cause'] = f"Packet dropped by attacker {next_node.id}"
            
        elif next_node.id == self.target_id:
            # Target reached, episode ends
            reward = settings.REWARD_TARGET + \
                     (self.steps_taken * settings.HOP_PENALTY) + \
                     (self.total_latency * settings.LATENCY_PENALTY)
            done = True
            info['cause'] = "Target reached"
            self.current_node = next_node # To get the state from the target node
        
        elif self.steps_taken >= settings.MAX_STEPS_PER_EPISODE:
            # Maximum step count reached, episode ends
            reward = settings.FAILURE_PENALTY + \
                     (self.steps_taken * settings.HOP_PENALTY) + \
                     (self.total_latency * settings.LATENCY_PENALTY)
            done = True
            info['cause'] = "Max steps reached"
            self.current_node = next_node # To get the state from the last node

        else:
            # Episode continues
            reward = (settings.HOP_PENALTY) + (latency_this_step * settings.LATENCY_PENALTY)
            self.current_node = next_node
        
        next_state = self._get_state()
        
        return next_state, reward, done, info
