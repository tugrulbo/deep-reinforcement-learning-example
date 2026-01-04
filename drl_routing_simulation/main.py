# -*- coding: utf-8 -*-
"""
Main Simulation Runner
Brings all components together to start the DRL-based routing simulation.
"""

import math
import torch
from tqdm import tqdm
import sys
import os

# Ensure access to modules in 'src' by adding the project root to the system path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

# Import project modules
from src.core import settings
from src.environment.network import NetworkEnvironment
from src.agent.replay_buffer import PrioritizedReplayBuffer
from src.agent.dqn_agent import DQNAgent
from src.utils.logger import Logger  # Updated import

def main():
    """Main simulation function."""
    
    # Check for the existence of the reports directory
    REPORTS_DIR = "reports"
    if not os.path.exists(REPORTS_DIR):
        os.makedirs(REPORTS_DIR)
        
    # Initialize the logger
    logger = Logger(log_dir=REPORTS_DIR)

    print("="*50)
    print("STARTING TRUST-DRL ROUTING SIMULATION")
    print(f"Device: {settings.DEVICE}")
    print("="*50)

    # 1. Initialize Components
    env = NetworkEnvironment()
    buffer = PrioritizedReplayBuffer(settings.BUFFER_SIZE)
    agent = DQNAgent(buffer)
    
    try:
        # tqdm for progress bar
        episode_progress_bar = tqdm(range(settings.SIMULATION_EPISODES), desc="Episodes")
        
        # Print log header
        logger.print_step_header()

        # 2. Main Simulation Loop
        for episode in episode_progress_bar:
            state = env.reset()
            
            for step in range(settings.MAX_STEPS_PER_EPISODE):
                # Agent chooses an action
                action = agent.choose_action(state)
                
                if action == -1 or action >= len(env.current_node.neighbors):
                    break

                # Save the current node and the node targeted by the action
                current_episode_node = env.current_node
                action_node = current_episode_node.neighbors[action]

                # Execute the action in the environment
                next_state, reward, done, info = env.step(action)
                
                # Add the experience to the memory buffer
                agent.buffer.add(state, action, reward, next_state, done)
                
                # Train the agent
                agent.learn()
                
                # Update the state
                state = next_state
                
                # Calculate the epsilon value
                epsilon = settings.EPSILON_END + (settings.EPSILON_START - settings.EPSILON_END) * \
                          math.exp(-1. * agent.steps_done / settings.EPSILON_DECAY)
                
                logger.log_step(
                    episode=episode + 1,
                    step=step + 1,
                    from_node=current_episode_node.id,
                    to_node=action_node.id,
                    reward=reward,
                    trust=action_node.trust_score,
                    epsilon=epsilon,
                    info=info.get('cause', 'Routing...')
                )
                
                if done:
                    break
            
            # Slowly update the Target Network at the end of each episode
            agent.soft_update_target_net()

            # Add information to the progress bar
            episode_progress_bar.set_postfix({
                "Last Reward": f"{reward:.2f}", 
                "Step": step + 1,
                "Epsilon": f"{epsilon:.3f}"
            })

        print("\nSimulation completed.")
        
        # 3. Save Final Reports and Graph
        logger.save_summary_report(env.nodes)
        logger.save_graph_visualization(
            nodes=env.nodes,
            topology=env.topology,
            source_id=env.source_id,
            target_id=env.target_id
        )

    finally:
        # Close the logger to ensure the file handler is released
        logger.close()


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        print(f"Error: A required library is missing -> {e.name}")
        print("Please install the missing libraries by running 'pip install -r requirements.txt'.")
        exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
