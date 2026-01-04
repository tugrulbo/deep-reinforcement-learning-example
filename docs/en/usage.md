# Usage Guide

This guide explains how to run the simulation and view the documentation.

## Prerequisites

Ensure you have all the required Python packages installed by running:

```bash
# Make sure your virtual environment is activated
pip install -r drl_routing_simulation/requirements.txt
```

## Running the Simulation

The main entry point for the simulation is `main.py`.

1.  **Activate your virtual environment:**

    ```powershell
    .\drl_routing_simulation\venv\Scripts\Activate.ps1
    ```

2.  **Run the main script from the project root directory:**

    ```bash
    python drl_routing_simulation/main.py
    ```

The script will start the training process. You will see output in the console for each episode, showing the progress.

## Viewing the Results

After the simulation completes, all outputs are saved in the `drl_routing_simulation/reports/` directory.

*   **`simulation_log_*.log`**: A detailed log file containing step-by-step information for each episode.
*   **`summary_report_*.txt`**: A summary of the simulation, including key metrics and performance indicators.
*   **`network_graph_*.png`**: A visualization of the network topology.

## Viewing the Documentation

This documentation is built with MkDocs and supports both English and Turkish.

1.  **Activate your virtual environment** (if not already active).

2.  **Navigate to the `docs` directory:**

    ```bash
    cd docs
    ```

3.  **Start the local development server:**

    ```bash
    mkdocs serve
    ```

4.  **Open your web browser** and go to the address shown in the terminal, which is usually `http://127.0.0.1:8000`.

You will see the documentation in English by default. Use the language switcher (a globe icon) at the top of the page to switch to Turkish.
