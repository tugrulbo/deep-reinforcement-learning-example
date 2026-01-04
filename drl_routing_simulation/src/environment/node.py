# -*- coding: utf-8 -*-
"""
Node Class
This class represents each node in the network and its associated metrics.
"""

from collections import deque
import random

# Importing settings from within the project
from src.core import settings

class Node:
    """
    Represents a node in the network. Manages trust and belief metrics.
    """
    def __init__(self, node_id: str, historical_credit: int = 10, is_attacker: bool = False):
        """
        Initializes the Node.

        Args:
            node_id (str): The unique identifier for the node.
            historical_credit (int): The initial reputation of the node.
            is_attacker (bool): Specifies if this node is a 'Grey-Hole' attacker.
        """
        self.id = node_id
        self.historical_credit = historical_credit
        self.is_attacker = is_attacker

        # Sliding Window for Trust Score
        self.sliding_window = deque(maxlen=settings.WINDOW_SIZE)
        
        # Alpha (success) and Beta (failure) parameters for Beta Distribution
        # Starting from 1 for Laplace smoothing
        self.alpha = 1
        self.beta = 1

        # Initial metrics
        self.trust_score = 0.5  # A neutral trust score initially
        self.belief = 0.5       # A neutral belief initially

        self.neighbors = []     # List of neighbor nodes (to be populated by the Network class)

    def __repr__(self):
        return (f"Node(id={self.id}, trust={self.trust_score:.2f}, "
                f"belief={self.belief:.2f}, attacker={self.is_attacker})")

    def add_neighbor(self, neighbor_node):
        """Adds a neighbor to this node."""
        if neighbor_node not in self.neighbors:
            self.neighbors.append(neighbor_node)

    def update_transmission_record(self, success: bool):
        """
        Records the result of a transmission attempt and updates the metrics.

        Args:
            success (bool): True if the transmission was successful, False otherwise.
        """
        self.sliding_window.append(1 if success else 0)
        
        if success:
            self.alpha += 1
        else:
            self.beta += 1
        
        self._recalculate_metrics()

    def _recalculate_metrics(self):
        """Recalculates the internal metrics (Trust Score and Belief)."""
        # Trust Score Calculation
        if not self.sliding_window:
            self.trust_score = 0.5
        else:
            # Takes the average of the current elements even if the window is not full
            self.trust_score = sum(self.sliding_window) / len(self.sliding_window)
            
        # Belief Calculation
        self.belief = self.alpha / (self.alpha + self.beta)

    def process_packet(self) -> bool:
        """
        Simulates the behavior of the node processing a packet.
        If it's an attacker, it might drop the packet; otherwise, it always forwards.

        Returns:
            bool: True if the packet was successfully forwarded, False if dropped.
        """
        if self.is_attacker:
            if random.random() < settings.GREY_HOLE_ATTACK_PROBABILITY:
                return False  # Packet dropped
        return True  # Packet successfully forwarded

    def apply_probing_success(self):
        """
        Called when the 'Active Probing' mechanism is successful.
        Increases the trust score by a specific step.
        """
        self.trust_score += settings.ACTIVE_PROBING_REWARD_STEP
        # Ensure the trust score does not exceed 1.0
        self.trust_score = min(self.trust_score, 1.0)
        
        # The increase in trust should also be reflected in the record
        self.sliding_window.append(1)
        self.alpha += 1
        self._recalculate_metrics()
