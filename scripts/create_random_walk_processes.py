#!/usr/bin/env python3
"""
Multi-level random walk process creation script
Based on Fernando Rosas' notebook implementation
"""

import numpy as np
from epsilon_transformers.process.processes import TransitionMatrixProcess

def create_random_walk_processes():
    # Defining main parameters of the process
    L0 = [2,2,2,3,3,4,4] # The size of each community, which implicitly defines the number of communities
    
    Lc = np.array(L0)
    n = Lc.sum() # total number of nodes
    N_com = len(Lc) # number of communities
    
    # Other parameters
    q = 0.95 # q: probability of leaving the current node and move to another
    r_w = 8.0 # r_w: weight within module
    r_b = 1.0 # r_b: weight between modules
    
    # Building the transition probabilities as given by Eq. (13) in the paper
    phi = r_w * (Lc-1) + r_b * (n - Lc) # there is a typo in the paper, this is the right equation of phi
    p_stay = q*r_w / phi
    p_leave = q*r_b / phi
    
    # Building a dictionary that maps each node to its community
    boundaries = Lc.cumsum()
    dic_node = {a: np.searchsorted(boundaries, a, side='right') for a in range(n)}
    
    # Building transition probability matrices for the micro-level e-machine T[i,j,k],
    # where i is the emmited symbol, j is the current causal state, and k next causal state
    # Note that the process is Markovian, so that the emited symbol=next causal state, so T[i,j,k]=0 if i!=k
    T_micro = np.zeros([n,n,n])
    for i in range(n):
        T_micro[i,i,i] = (1-q) # the probability of staying in the same node is always 1-q
        com_i = dic_node[i] # the community of the current node
        for j in range(n):
            if j != i:
                com_j = dic_node[j]
                if com_i == com_j:
                    T_micro[i,j,i] = p_stay[com_j]
                else:
                    T_micro[i,j,i] = p_leave[com_j]
    
    # Building the transition probability matrices for the meso-level e-machine T_meso[i,j,k],
    # based on the dynamics between comminities (and not between specific nodes)
    dic_com_size = {a:Lc[a] for a in range(N_com)}
    T_meso = np.zeros([N_com,N_com,N_com])
    for i, j, k in np.ndindex(T_micro.shape):
        node_i = dic_node[i]
        node_j = dic_node[j]
        node_k = dic_node[k]
        T_meso[node_i,node_j,node_k] += T_micro[i,j,k] / dic_com_size[node_j] # applying bayes rule and using the uniform stationary distribution
    
    # Building the transition probability matrices for the macro-level e-machine T_macro[i,j,k],
    # based on the dynamics between community sizes (and not between specific communities)
    cards = list(sorted(set(Lc)))
    N_cards = len(cards)
    dic_comm = {a:cards.index(Lc[a]) for a in range(N_com)} # This gives the macro index of the community
    dic_comm_num = {a: L0.count(cards[a]) for a in range(N_cards)}
    #
    T_macro = np.zeros([N_cards,N_cards,N_cards])
    for i, j, k in np.ndindex(T_meso.shape):
        macro_i = dic_comm[i]
        macro_j = dic_comm[j]
        macro_k = dic_comm[k]
        T_macro[macro_i,macro_j,macro_k] += T_meso[i,j,k] / dic_comm_num[macro_j] # applying bayes rule and using the uniform stationary distribution
    
    # Building the MSPs for the micro, meso, and macro processes
    micro_process = TransitionMatrixProcess(T_micro)
    meso_process = TransitionMatrixProcess(T_meso)
    macro_process = TransitionMatrixProcess(T_macro)
    
    return micro_process, meso_process, macro_process, dic_node, dic_comm

if __name__ == "__main__":
    micro_process, meso_process, macro_process, dic_node, dic_comm = create_random_walk_processes()
    print("Random walk processes created successfully!")
    print(f"Micro process: {micro_process.num_states} states")
    print(f"Meso process: {meso_process.num_states} states") 
    print(f"Macro process: {macro_process.num_states} states") 