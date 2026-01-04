# DRL Routing Simulation with Trust-Based Mechanisms

This project implements a Deep Reinforcement Learning (DRL) agent to solve dynamic routing problems in a simulated network environment. The primary goal is to train a Deep Q-Network (DQN) agent to find the most efficient and trustworthy paths from a source to a destination, learning to avoid malicious nodes (like Grey-Hole attackers) and adapt to changing network conditions. The code written by AI. 

## Key Features

- **Deep Q-Network (DQN):** The core of the agent, learning a policy to make optimal routing decisions.
- **Prioritized Experience Replay (PER):** Allows the agent to learn more efficiently from "surprising" or important events.
- **Trust and Belief Metrics:** Each node is evaluated based on a dynamic Trust Score (from recent performance) and a long-term Belief score (from historical performance), derived from a Beta distribution.
- **Dynamic Penalties:** A reward shaping mechanism that penalizes suboptimal choices more heavily as the agent becomes more confident (i.e., as epsilon decays).
- **Deadlock Avoidance:** Uses Boltzmann exploration (softmax selection) to make a probabilistic choice when all available paths are deemed untrustworthy, preventing the agent from getting stuck.
- **Detailed Logging & Visualization:** Generates comprehensive summary reports, step-by-step logs, and a final network graph visualizing node trust, credit, and the final learned paths.
- **Multi-Language Documentation:** Comes with a full-featured documentation site built with MkDocs, available in both English and Turkish.

## Project Structure

```
.
├── drl_routing_simulation/
│   ├── src/                 # Main source code for the agent, environment, etc.
│   ├── venv/                # Python virtual environment
│   ├── main.py              # Main script to run the simulation
│   └── requirements.txt     # Python dependencies
├── docs/
│   ├── en/                  # English documentation files
│   └── tr/                  # Turkish documentation files
├── reports/                 # Output directory for logs, summaries, and graphs
├── mkdocs.yml               # Configuration for the documentation site
└── README.md                # This file
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Set up the virtual environment:**
    This project is configured to use a local virtual environment. Ensure you have Python installed. If the `venv` directory is not already present, create it:
    ```bash
    python -m venv drl_routing_simulation/venv
    ```

3.  **Activate the virtual environment:**
    ```powershell
    # On Windows (PowerShell)
    .\drl_routing_simulation\venv\Scripts\Activate.ps1
    ```
    ```bash
    # On macOS/Linux
    source drl_routing_simulation/venv/bin/activate
    ```

4.  **Install the required packages:**
    ```bash
    pip install -r drl_routing_simulation/requirements.txt
    ```

## Usage

### Running the Simulation

Ensure your virtual environment is activated. Run the main script from the project root directory:

```bash
python drl_routing_simulation/main.py
```

The simulation will start, and you will see the progress in the console. Upon completion, all reports and graphs will be saved in the `reports/` directory.

### Viewing the Documentation

The documentation provides in-depth details on the project's architecture, components, and all configurable parameters.

1.  **Ensure you are in the project's root directory** and the virtual environment is activated.

2.  **Start the local documentation server:**
    ```bash
    mkdocs serve
    ```
    *Note: If you encounter issues, you can run it by calling the executable directly: `.\drl_routing_simulation\venv\Scripts\mkdocs.exe serve`*

3.  **Open your browser** and navigate to the address shown in the terminal (usually `http://127.0.0.1:8000`).

The site includes a language switcher at the top to toggle between English and Turkish.

## Configuration and Fine-Tuning

All hyperparameters for the DRL agent, simulation, and custom mechanisms are centralized in:
`drl_routing_simulation/src/core/settings.py`

Refer to the "Configuration & Parameters" section of the documentation for a detailed explanation of what each parameter does and how to tune it.
