# Project Architecture

The project is structured into several key modules, each with a specific responsibility.

```
drl_routing_simulation/
├── src/
│   ├── agent/         # Contains the DRL agent logic (DQN)
│   ├── core/          # Core settings and configuration
│   ├── environment/   # Simulation environment (network, nodes)
│   └── utils/         # Utility functions (e.g., logging)
├── main.py            # Main script to run the simulation
└── reports/           # Output for logs, graphs, and summaries
```

## Module Breakdown

### `src/agent`

This is the "brain" of the operation.

*   **`dqn_agent.py`**: Implements the Deep Q-Network agent. It is responsible for making decisions (action selection), learning from its experiences, and updating its neural network model.
*   **`replay_buffer.py`**: A critical component for stabilizing the learning process. It stores past experiences (state, action, reward, next_state) so the agent can learn from a diverse set of non-sequential data points.

### `src/core`

*   **`settings.py`**: Contains all the configurable parameters for the simulation, from network topology to DRL hyperparameters. This is the primary file to modify for fine-tuning.

### `src/environment`

This module defines the world where the agent lives and learns.

*   **`network.py`**: Represents the entire network graph. It manages the nodes, connections, and the overall state of the simulation. It provides the agent with its observations and executes the agent's actions.
*   **`node.py`**: Represents a single node (or router) in the network. Each node has properties like its position and processing capacity.

### `src/utils`

*   **`logger.py`**: Handles logging for the simulation, providing detailed output for analysis.

### `main.py`

This is the entry point for the simulation. It initializes the environment, the agent, and runs the main training loop. It orchestrates the entire process of interaction between the agent and the environment and saves the final reports.
