# Core Components

This section details the main classes that form the heart of the DRL simulation.

## The Agent

### `DQNAgent` (`src/agent/dqn_agent.py`)

The `DQNAgent` is the "brain" of the simulation. It is a Deep Q-Network that learns a policy to select the best next hop at any given node to reach the destination efficiently.

**Key Methods:**

*   **`__init__(...)`**: Initializes the agent, including:
    *   The **Policy Network**: This is the main neural network that the agent uses to make decisions. It's actively being trained.
    *   The **Target Network**: A copy of the policy network, but its weights are updated more slowly (using a "soft update"). This provides a stable target during the learning process, which is crucial for preventing oscillations and divergence.
    *   The **Optimizer**: The Adam optimizer is used to update the weights of the policy network based on the calculated loss.
    *   The **Replay Buffer**: An instance of `ReplayBuffer` to store experiences.

*   **`act(state, available_actions)`**: This is the decision-making function. Given the current `state` and a list of `available_actions` (next possible hops), it uses an **epsilon-greedy** strategy:
    *   With probability **epsilon (ε)**, it chooses a random action (exploration).
    *   With probability **1-epsilon**, it queries the policy network for the Q-values of all available actions and chooses the action with the highest Q-value (exploitation).

*   **`learn()`**: This is where the training happens. The agent samples a `BATCH_SIZE` of experiences from the `ReplayBuffer`. For each experience, it calculates the **Temporal Difference (TD) Error**—the difference between the Q-value it *expected* and the Q-value it *received*. This error is then used to update the policy network's weights through backpropagation.

*   **`update_target_network()`**: This method performs the "soft update." It slowly copies the weights from the policy network to the target network, controlled by the `SOFT_UPDATE_TAU` parameter.

### `ReplayBuffer` (`src/agent/replay_buffer.py`)

The `ReplayBuffer` stores the agent's experiences, which are tuples of `(state, action, reward, next_state, done)`. It serves two primary purposes:

1.  **Breaking Correlations:** By sampling experiences randomly from the buffer, it breaks the temporal correlation between consecutive experiences, which would otherwise violate the I.I.D (Independent and Identically Distributed) assumption of many machine learning algorithms.
2.  **Experience Re-use:** It allows the agent to learn from the same experience multiple times, which is much more data-efficient.

This project uses a **Prioritized Experience Replay (PER)** buffer. Instead of sampling uniformly, it prioritizes experiences that were "surprising" to the agent (i.e., those with a high TD-error). This allows the agent to focus its learning on the most informative experiences.

## The Environment

### `Network` (`src/environment/network.py`)

The `Network` class represents the entire simulation environment. It manages the state of all nodes and the connections between them.

**Key Responsibilities:**

*   **State Management**: It keeps track of the current state of the simulation, including the position of the data packet.
*   **Action Execution**: When the agent chooses an action (i.e., a next hop), the `Network` class executes this action, moving the packet to the next node and calculating the resulting latency and reward.
*   **State Observation**: It provides the agent with the current state observation. The state is a representation of the environment that the agent uses to make its decision.
*   **Resetting**: It resets the environment at the beginning of each new episode.

### `Node` (`src/environment/node.py`)

The `Node` class represents a single router or switch in the network. Each node has its own properties, such as its position, and can maintain metrics like a Trust Score.
