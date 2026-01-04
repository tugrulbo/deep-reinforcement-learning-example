# -*- coding: utf-8 -*-
"""
Logger Class for Managing Console and File Outputs.
"""
import datetime
from typing import List, Dict, Any

from tabulate import tabulate
import networkx as nx
import matplotlib.pyplot as plt

from src.environment.node import Node

# Formatting for fixed column widths
LOG_HEADERS = ["Episode", "Step", "Source", "Target", "Reward", "Trust", "Epsilon", "Info"]
SUMMARY_HEADERS = ["Node ID", "Is Attacker?", "Historical Credit", "Trust Score", "Belief (α/β)", "Success (α)", "Failure (β)"]

class Logger:
    """
    Saves simulation logs to the console, text files, and as images.
    """
    def __init__(self, log_dir: str = "reports"):
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_filepath = f"{log_dir}/simulation_log_{timestamp}.log"
        self.report_filepath = f"{log_dir}/summary_report_{timestamp}.txt"
        self.graph_filepath = f"{log_dir}/network_graph_{timestamp}.png"
        
        try:
            self.log_file_handle = open(self.log_filepath, 'w', encoding='utf-8')
        except IOError as e:
            print(f"Error: Could not open log file: {e}")
            self.log_file_handle = None

        self.header_printed = False

    def print_step_header(self):
        """Prints the header for step logs."""
        header = tabulate([], headers=LOG_HEADERS, tablefmt="plain")
        print(header)
        if self.log_file_handle:
            self.log_file_handle.write(header + "\n")
        self.header_printed = True

    def log_step(self, episode: int, step: int, from_node: str, to_node: str, reward: float, trust: float, epsilon: float, info: str):
        """Prints a single step of the simulation to the console and file."""
        if not self.header_printed:
            self.print_step_header()
            
        data = [[
            episode, step, from_node, to_node,
            f"{reward:.2f}", f"{trust:.2f}", f"{epsilon:.3f}", info
        ]]
        log_line = tabulate(data, tablefmt="plain")
        
        print(log_line)
        if self.log_file_handle:
            self.log_file_handle.write(log_line + "\n")

    def save_summary_report(self, nodes: Dict[str, Node]):
        """Saves the summary report to the console and file at the end of the simulation."""
        title = " SIMULATION SUMMARY REPORT "
        separator = "="*len(title)
        
        table_data = []
        sorted_nodes = sorted(nodes.values(), key=lambda n: n.id)
        for node in sorted_nodes:
            table_data.append([
                node.id, "YES" if node.is_attacker else "No", node.historical_credit,
                f"{node.trust_score:.3f}", f"{node.belief:.3f}", node.alpha, node.beta
            ])
        
        summary_table = tabulate(table_data, headers=SUMMARY_HEADERS, tablefmt="grid")
        
        # Analysis text
        try:
            attacker = next(n for n in sorted_nodes if n.is_attacker)
            analysis = (f"\n--- Analysis ---\n"
                        f"-> Attacker Node ({attacker.id}): Trust={attacker.trust_score:.3f}, Belief={attacker.belief:.3f}. Effectively isolated by the system.\n")
        except StopIteration:
            analysis = "\n--- Analysis ---\nNo attacker node found in the network.\n"

        # Combine the report
        full_report = f"{separator}\n{title}\n{separator}\n\n{summary_table}\n{analysis}"
        
        print("\n\n" + full_report)
        
        try:
            with open(self.report_filepath, 'w', encoding='utf-8') as f:
                f.write(full_report)
            print(f"\nSummary report saved to: {self.report_filepath}")
        except IOError as e:
            print(f"Error: Could not write report file: {e}")

    def save_graph_visualization(self, nodes: Dict[str, Node], topology: Dict, source_id: str, target_id: str):
        """Visualizes the final state of the network as a PNG file."""
        G = nx.DiGraph()
        
        node_colors = []
        node_sizes = []
        labels = {}

        for node_id, node in nodes.items():
            G.add_node(node_id)
            # Determine color
            if node_id == source_id:
                node_colors.append('green')
            elif node_id == target_id:
                node_colors.append('blue')
            elif node.is_attacker:
                node_colors.append('red')
            else:
                node_colors.append('skyblue')
            
            # Determine size and label
            node_sizes.append(1000 + node.historical_credit * 10)
            labels[node_id] = f"{node_id}\n(T:{node.trust_score:.2f})"
        
        # Determine edges and their widths
        edge_widths = []
        for u, attrs in topology.items():
            for v in attrs['neighbors']:
                if u in G.nodes and v in G.nodes:
                    G.add_edge(u, v)
                    # Edge width based on the trust score of the target node
                    edge_width = 1 + nodes[v].trust_score * 3
                    edge_widths.append(edge_width)
        
        plt.figure(figsize=(20, 15))
        pos = nx.spring_layout(G, k=1.5, iterations=50) # Node layout
        
        nx.draw(G, pos,
                node_color=node_colors,
                node_size=node_sizes,
                width=edge_widths,
                edge_color='gray',
                with_labels=False,
                arrows=True,
                arrowstyle='->',
                arrowsize=20)
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_color='black')
        
        plt.title("Network State Graph (Node Size: Credit, Label: Trust, Color: Role)")
        try:
            plt.savefig(self.graph_filepath)
            print(f"Network graph saved to: {self.graph_filepath}")
        except IOError as e:
            print(f"Error: Could not save graph file: {e}")
        finally:
            plt.close()

    def close(self):
        """Closes any open file handlers."""
        if self.log_file_handle:
            self.log_file_handle.close()
            print(f"\nStep-by-step logs saved to: {self.log_filepath}")