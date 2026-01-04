### ROLE
You are a Senior AI Architect specializing in Deep Reinforcement Learning (DRL) and Stochastic Network Optimization.

### TASK: TRUST-DRL ROUTING SIMULATION
I want you to design an advanced routing simulation with the following technical specifications.

### 1. MATHEMATICAL ENGINE AND FORMULAS
You must use the following mathematical approaches in the code:
- **Trust Score (Sliding Window):** The trust score must be the moving average of the last N (N=50) experiences. T_score = (Successful_Transmissions / Window_Size).
- **Dynamic Penalty Scaling:** The penalty amount should be inversely proportional to epsilon (ε): P(t) = P_base * (2 - ε). This penalizes errors more severely during the exploitation phase.
- **Beta Distribution Update:** Maintain alpha (success) and beta (failure) parameters for each node. The Belief value should be calculated as = alpha / (alpha + beta).
- **Reward Shaping:** The total reward R = R_target + (Hop_Count * -0.1) - (Latency * 0.05). This forces the agent to find the most reliable and shortest path.

### 2. DATA STRUCTURES AND CLASSES (ARCHITECTURE)
- **Node Class:** Each node must have its own ID, SlidingWindow(deque), TrustScore, Alpha, Beta, and HistoricalCredit (initial long-term success history) properties.
- **Replay Buffer:** Simulate the logic of Prioritized Experience Replay (PER). Increase the sampling probability of experiences with a high TD-Error value (unexpected results).
- **DQN Agent:** Use a PyTorch-based Simple MLP (Input: State + Belief, Output: Q-Values) architecture. Perform Target Network updates with a 'soft update' (tau=0.01).

### 3. SPECIAL MECHANISMS
- **Grey-Hole Attack Simulation:** Define a node in the network that randomly (prob=0.5) drops packets.
- **Active Probing (Rehabilitation):** Send only 'Control Packets' to nodes with Trust < 0.3. If these packets are successful, increase the Trust Score in 5% increments.
- **Deadlock Avoidance:** If all neighbor Q-values and Trust Scores of a node are below the threshold, choose a probabilistic exit path using 'Boltzmann Exploration' (Softmax).

### 4. OUTPUT REQUIREMENTS
- **Execution Log:** In each step (Step), print which node was selected, the current Trust Score, the TD-Error, and the current mode (Exploration/Exploitation) to the terminal in table (tabulate) format.
- **Summary Report:** At the end of the simulation, analyze how long the system tolerates errors from 'Old Friend' (high Historical Credit) nodes, and how quickly 'New/Foreign' nodes are isolated from the system.
