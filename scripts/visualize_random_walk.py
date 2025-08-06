#!/usr/bin/env python3
"""
Multi-level random walk visualization script
Shows micro, meso, and macro levels with proper coarse-graining
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
from scripts.create_random_walk_processes import create_random_walk_processes

def create_animation():
    # Create the processes
    micro_process, meso_process, macro_process, dic_node, dic_comm = create_random_walk_processes()
    
    # Define parameters
    L0 = [2,2,2,3,3,4,4]  # Community sizes
    n = sum(L0)  # Total nodes
    N_com = len(L0)  # Number of communities
    cards = list(sorted(set(L0)))  # Unique community sizes
    N_cards = len(cards)
    
    # Generate micro-level walk
    num_steps = 100
    micro_positions = []
    micro_symbols = []
    
    # Start at a random node
    current_node = np.random.randint(0, n)
    micro_positions.append(current_node)
    
    # Generate micro-level walk with emissions
    for step in range(num_steps):
        # Get transition probabilities for current node
        T_current = micro_process.transition_matrix[:, current_node, :]
        
        # Sample emission and next state
        # For this process, the emission is the next state (Markovian)
        next_node = np.random.choice(n, p=T_current.sum(axis=0))
        micro_positions.append(next_node)
        
        # Emit binary symbol based on the transition
        # We'll use a simple rule: even nodes emit 0, odd nodes emit 1
        emission = next_node % 2
        micro_symbols.append(emission)
        current_node = next_node
    
    # Induce meso and macro levels from micro
    meso_positions = [dic_node[node] for node in micro_positions]
    macro_positions = [dic_comm[community] for community in meso_positions]
    
    # Create symbol sequences for meso and macro levels
    # For meso: community index mod 2
    meso_symbols = [dic_node[node] % 2 for node in micro_positions[1:]]  # Skip initial position
    # For macro: size index mod 2  
    macro_symbols = [dic_comm[dic_node[node]] % 2 for node in micro_positions[1:]]  # Skip initial position
    
    # Create figure with 7 subplots (3 networks + 1 symbol stream + 3 state streams)
    fig, axes = plt.subplots(7, 1, figsize=(12, 18))
    fig.suptitle('Multi-level Random Walk: Micro → Meso → Macro', fontsize=16)
    
    # Color mapping based on community sizes
    size_colors = {2: 'red', 3: 'orange', 4: 'yellow'}
    
    # Create networks for each level
    networks = []
    
    # Micro level network
    G_micro = nx.Graph()
    for i in range(n):
        G_micro.add_node(i)
    # Add edges within communities
    start_idx = 0
    for community_size in L0:
        for i in range(start_idx, start_idx + community_size):
            for j in range(i + 1, start_idx + community_size):
                G_micro.add_edge(i, j)
        start_idx += community_size
    
    # Meso level network (communities as nodes)
    G_meso = nx.Graph()
    for i in range(N_com):
        G_meso.add_node(i)
    # Add edges between communities
    for i in range(N_com):
        for j in range(i + 1, N_com):
            G_meso.add_edge(i, j)
    
    # Macro level network (community sizes as nodes)
    G_macro = nx.Graph()
    for i in range(N_cards):
        G_macro.add_node(i)
    # Add edges between different sizes
    for i in range(N_cards):
        for j in range(i + 1, N_cards):
            G_macro.add_edge(i, j)
    
    networks = [G_micro, G_meso, G_macro]
    network_names = ['Micro Level', 'Meso Level', 'Macro Level']
    
    def animate(frame):
        # Clear all axes
        for ax in axes:
            ax.clear()
        
        # Plot networks
        for i, (G, name) in enumerate(zip(networks, network_names)):
            ax = axes[i]
            
            if i == 0:  # Micro level
                # Custom layout for communities
                pos = {}
                start_idx = 0
                for comm_idx, community_size in enumerate(L0):
                    for node_idx in range(start_idx, start_idx + community_size):
                        angle = 2 * np.pi * (node_idx - start_idx) / community_size
                        radius = 0.3
                        x = comm_idx * 2 + radius * np.cos(angle)
                        y = radius * np.sin(angle)
                        pos[node_idx] = (x, y)
                    start_idx += community_size
                
                # Draw nodes colored by community size
                for node in G.nodes():
                    community = dic_node[node]
                    community_size = L0[community]
                    color = size_colors[community_size]
                    nx.draw_networkx_nodes(G, pos, nodelist=[node], node_color=color, 
                                         node_size=300, ax=ax)
                
                # Draw edges
                nx.draw_networkx_edges(G, pos, alpha=0.6, width=2, ax=ax)
                
                # Highlight current position
                if frame < len(micro_positions):
                    current_node = micro_positions[frame]
                    # Draw a small black dot overlay without changing node color
                    current_pos = pos[current_node]
                    ax.plot(current_pos[0], current_pos[1], 'ko', markersize=8, markeredgecolor='white', markeredgewidth=1)
                
            elif i == 1:  # Meso level
                pos = {node: (node, 0) for node in G.nodes()}
                
                # Draw nodes colored by community size
                for node in G.nodes():
                    community_size = L0[node]
                    color = size_colors[community_size]
                    nx.draw_networkx_nodes(G, pos, nodelist=[node], node_color=color, 
                                         node_size=400, ax=ax)
                
                # Draw edges
                nx.draw_networkx_edges(G, pos, alpha=0.6, width=3, ax=ax)
                
                # Highlight current position
                if frame < len(meso_positions):
                    current_community = meso_positions[frame]
                    # Draw a small black dot overlay without changing node color
                    current_pos = pos[current_community]
                    ax.plot(current_pos[0], current_pos[1], 'ko', markersize=10, markeredgecolor='white', markeredgewidth=1)
                
            else:  # Macro level
                pos = {node: (node, 0) for node in G.nodes()}
                
                # Draw nodes colored by size
                for node in G.nodes():
                    size = cards[node]
                    color = size_colors[size]
                    nx.draw_networkx_nodes(G, pos, nodelist=[node], node_color=color, 
                                         node_size=500, ax=ax)
                
                # Draw edges
                nx.draw_networkx_edges(G, pos, alpha=0.6, width=4, ax=ax)
                
                # Highlight current position
                if frame < len(macro_positions):
                    current_size = macro_positions[frame]
                    # Draw a small black dot overlay without changing node color
                    current_pos = pos[current_size]
                    ax.plot(current_pos[0], current_pos[1], 'ko', markersize=12, markeredgecolor='white', markeredgewidth=1)
            
            ax.set_title(name, fontsize=12, fontweight='bold')
            ax.axis('off')
        
        # Plot shared symbol stream (ax[3])
        ax = axes[3]
        if frame < len(micro_symbols):
            # Show last 20 symbols, scrolling right to left
            start_idx = max(0, frame - 19)
            end_idx = frame + 1
            visible_symbols = micro_symbols[start_idx:end_idx]
            
            # Create text display
            symbol_text = ' '.join([str(s) for s in visible_symbols])
            ax.text(0.5, 0.5, symbol_text, ha='center', va='center', 
                   fontsize=14, fontfamily='monospace')
        
        ax.set_title('Emitted Symbols', fontsize=12, fontweight='bold')
        ax.axis('off')
        
        # Plot state streams for each level
        state_streams = [
            (micro_positions, 'Micro States'),
            (meso_positions, 'Meso States'), 
            (macro_positions, 'Macro States')
        ]
        
        for i, (positions, name) in enumerate(state_streams):
            ax = axes[4 + i]
            
            if frame < len(positions):
                # Show last 20 states, scrolling right to left
                start_idx = max(0, frame - 19)
                end_idx = frame + 1
                visible_states = positions[start_idx:end_idx]
                
                # Create text display
                state_text = ' '.join([str(s) for s in visible_states])
                ax.text(0.5, 0.5, state_text, ha='center', va='center', 
                       fontsize=14, fontfamily='monospace')
            
            ax.set_title(name, fontsize=10)
            ax.axis('off')
        
        plt.tight_layout()
    
    # Create animation
    ani = animation.FuncAnimation(fig, animate, frames=min(100, num_steps), 
                                interval=200, repeat=True, blit=False)
    
    plt.show()
    return ani

if __name__ == "__main__":
    ani = create_animation() 