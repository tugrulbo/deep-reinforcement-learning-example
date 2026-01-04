# Configuration & Parameters

This page provides a detailed explanation of all the configurable parameters in the `src/core/settings.py` file. Understanding and tuning these parameters is key to customizing the simulation and optimizing the agent's performance.

### General Simulation Settings

| Parameter | Default | Description |
|---|---|---|
| `SIMULATION_EPISODES` | 2000 | The total number of episodes the agent will be trained for. An episode is a complete run from the source to the destination (or until a failure condition). |
| `MAX_STEPS_PER_EPISODE`| 100 | The maximum number of steps (hops) the agent can take within a single episode. This is a safeguard to prevent infinite loops if the agent gets stuck. |

---

### DRL Agent (DQN) Hyperparameters

These parameters directly control the agent's learning process.

| Parameter | Value | Effects |
|---|---|---|
| **`GAMMA`** | 0.99 | **Discount Factor.** Determines the present value of future rewards. <br> **Increasing (+):** Makes the agent more "farsighted." It becomes more willing to endure short-term penalties for a larger long-term gain. <br> **Decreasing (-):** Makes the agent more "opportunistic" or "shortsighted." It prioritizes immediate rewards over long-term goals. |
| **`EPSILON_START`** | 1.0 | **Initial Epsilon.** The starting value for the exploration rate. A value of 1.0 means the agent begins by making completely random decisions to explore the environment. <br> **Increasing (+):** Starts with more exploration (already at maximum). <br> **Decreasing (-):** The agent tries to exploit its (non-existent) knowledge from the very beginning. Usually left at 1.0. |
| **`EPSILON_END`** | 0.01 | **Final Epsilon.** The minimum value for the exploration rate. <br> **Increasing (+):** The agent will always maintain a higher level of random exploration, even late in training. This can help avoid getting stuck in a suboptimal policy but may prevent stable convergence. <br> **Decreasing (-):** The agent will become more deterministic, exploiting its learned policy almost exclusively. This leads to stable results but reduces adaptability to new, unseen situations. |
| **`EPSILON_DECAY`** | 10000 | **Epsilon Decay Rate.** Determines how quickly the agent transitions from exploration to exploitation. <br> **Increasing (+):** The agent remains in the exploration phase for a longer period. <br> **Decreasing (-):** The agent quickly stops exploring and starts exploiting its knowledge. This risks settling on a suboptimal solution (local optimum) without discovering better paths. |
| **`BATCH_SIZE`** | 64 | **Sample Batch Size.** The number of experiences drawn from the Replay Buffer to train the neural network in each learning step. <br> **Increasing (+):** Learning becomes more stable as it's based on a more general set of experiences. However, each step requires more computation and slows down training. <br> **Decreasing (-):** Learning is "noisier" and less stable but each step is faster. |
| **`LEARNING_RATE`** | 1e-4 | **Learning Rate.** Controls the step size for updating the neural network's weights. <br> **Increasing (+):** The agent may appear to learn faster, but it risks overshooting the optimal solution and becoming unstable. <br> **Decreasing (-):** The agent learns more slowly but more stably. This is more likely to lead to convergence but extends the training time. |
| **`SOFT_UPDATE_TAU`**| 0.01 | **Soft Update Tau.** Controls how quickly the weights of the main "policy network" are copied to the "target network." <br> **Increasing (+):** The target network resembles the policy network more closely. This can speed up learning but reduces stability. <br> **Decreasing (-):** The target network is updated more slowly, which provides crucial stability to the learning process and is generally preferred. |

---

### Prioritized Experience Replay (PER) Settings

| Parameter | Value | Effects |
|---|---|---|
| **`PER_ALPHA`** | 0.6 | **Prioritization Exponent.** Controls how much to prioritize experiences that were "surprising" to the agent (i.e., had a high error). `0` means no prioritization (uniform random sampling), `1` means full prioritization. <br> **Increasing (+):** The agent focuses heavily on a small set of "surprising" experiences, which can lead to overfitting and an unbalanced learning process. <br> **Decreasing (-):** The selection process becomes more random, diminishing the benefits of prioritization. |
| **`PER_BETA_START`**| 0.4 | **Importance-Sampling Beta.** Used to correct the bias introduced by prioritized sampling. <br> **Increasing (+):** The bias correction is stronger at the beginning. <br> **Decreasing (-):** The bias correction is weaker at the beginning. It is typically annealed from a value like 0.4 up to 1.0 over the course of training. |

---

### Custom Mechanism & Reward Parameters

| Parameter | Value | Description and Effects |
|---|---|---|
| **`PENALTY_BASE`** | 1.0 | **Dynamic Penalty Base.** The base value for a penalty that is higher when the agent is exploiting (low epsilon) and lower when it is exploring (high epsilon). <br> **Increasing (+):** Increases the magnitude of all penalties. <br> **Decreasing (-):** Decreases the magnitude of all penalties. |
| **`REWARD_TARGET`** | 100.0 | **Target Reached Reward.** A large positive reward for successfully delivering the packet. <br> **Increasing (+):** Increases the agent's motivation to reach the destination. <br> **Decreasing (-):** Reduces the significance of reaching the destination relative to other penalties (hop, latency). |
| **`HOP_PENALTY`** | -0.1 | **Hop Penalty.** A small penalty for each node (hop) the agent traverses. <br> **Increasing (more negative, e.g., -0.5):** The agent is more strongly incentivized to find paths with the fewest hops. <br> **Decreasing (closer to zero, e.g., -0.01):** The path length becomes less of a concern for the agent. |
| **`LATENCY_PENALTY`** | -0.05 | **Latency Penalty.** A penalty proportional to the latency of the chosen link. <br> **Increasing (more negative):** The agent will focus more on finding paths with the lowest total latency. <br> **Decreasing (closer to zero):** Latency becomes less of a concern, and the agent might prefer shorter (fewer hops) but slower paths. |
| **`FAILURE_PENALTY`**| -25.0 | **Failure Penalty.** A large penalty given if the packet is dropped or fails to reach the destination. <br> **Increasing (more negative):** The agent becomes more risk-averse and will try to avoid failure (e.g., routing through a malicious node) at all costs. <br> **Decreasing (closer to zero):** The deterrent for failure is reduced. |
