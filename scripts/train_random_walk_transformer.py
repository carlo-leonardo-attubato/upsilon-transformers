#!/usr/bin/env python3
"""
Train transformer on micro-level random walk process
Based on Fernando Rosas' notebook implementation
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformer_lens import HookedTransformer, HookedTransformerConfig
from tqdm import tqdm
from sklearn.linear_model import LinearRegression

from scripts.create_random_walk_processes import create_random_walk_processes
from epsilon_transformers.analysis.activation_analysis import get_beliefs_for_transformer_inputs
from epsilon_transformers.process.MixedStateTree import MixedStateTree

def calculate_myopic_entropy_rate(process, depth=9):
    """Calculate the myopic entropy rate for a process"""
    msp = process.derive_mixed_state_presentation(depth=depth)
    return msp.myopic_entropy

def build_process_msp(process, depth, name, verbose=False):
    """Build the MSP for a process and return relevant data"""
    msp = process.derive_mixed_state_presentation(depth=depth)
    tree_paths, tree_beliefs = msp.paths_and_belief_states
    myopic_entropy_rate = msp.myopic_entropy
    
    if verbose:
        print(f"{name} myopic_entropy_rate: {myopic_entropy_rate}")
        print(f"Number of unique beliefs: {len(set(tuple(round(b, 5) for b in belief) for belief in tree_beliefs))}")
    
    msp_beliefs = [tuple(round(b, 5) for b in belief) for belief in tree_beliefs]
    msp_belief_index = {b: i for i, b in enumerate(set(msp_beliefs))}
    
    return msp, tree_paths, tree_beliefs, msp_belief_index, myopic_entropy_rate

class CustomProcessDataset(torch.utils.data.IterableDataset):
    """Custom dataset for the random walk process"""
    
    def __init__(self, process, sequence_length, num_samples, fixed=False):
        super().__init__()
        self.process = process
        self.sequence_length = sequence_length
        self.num_samples = num_samples
        self.fixed = fixed
        if self.fixed:
            self.samples = list(self._get_samples())
        else:
            self.samples = None

    def _get_samples(self):
        return self.process.yield_emissions(
            sequence_len=self.num_samples * (self.sequence_length + 1)
        )

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        samples = self._get_samples() if self.samples is None else iter(self.samples)
        for _ in range(self.num_samples):
            process_history = [
                next(samples) for _ in range(self.sequence_length + 1)
            ]
            yield (process_history[:-1], process_history[1:])

def process_dataset_collate_fn(batch):
    """Collate function for the process dataset"""
    data = [x[0] for x in batch]
    labels = [x[1] for x in batch]
    return torch.tensor(data, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

def compute_losses(loss, minimum_cross_entropy):
    """Compute mean loss and relative loss"""
    per_position_loss = loss.mean(dim=0)
    relative_loss = per_position_loss[:len(minimum_cross_entropy)] / minimum_cross_entropy
    mean_loss = per_position_loss.mean()
    return mean_loss, relative_loss

def train_model(model, optimizer, train_dataloader, criterion, minimum_cross_entropy, device, patience=50, min_improvement=0.001):
    """Train the model until convergence"""
    import time
    model.train()
    losses = []
    best_loss = float('inf')
    patience_counter = 0
    
    print("Training until convergence...")
    start_time = time.time()
    batch_idx = 0
    while patience_counter < patience:
        X, Y_true = next(iter(train_dataloader))
        X, Y_true = X.to(device), Y_true.to(device)
        
        optimizer.zero_grad()
        Y = model(X)
        loss = criterion(Y.view(-1, model.cfg.d_vocab), Y_true.view(-1))
        loss = loss.view(X.shape[0], X.shape[1])
        mean_loss, relative_loss = compute_losses(loss, minimum_cross_entropy)
        mean_loss.backward()
        optimizer.step()
        
        current_loss = mean_loss.item()
        losses.append(current_loss)
        
        if batch_idx % 1 == 0:  # Show every batch
            elapsed = time.time() - start_time
            print(f"Batch {batch_idx:3d}, Loss: {current_loss:.4f}, Time: {elapsed:.1f}s")
        
        # Check for improvement
        if current_loss < best_loss - min_improvement:
            best_loss = current_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        batch_idx += 1
    
    print(f"Converged after {batch_idx} batches")
    return losses

def regression_activation_to_beliefs(activations, transformer_input_beliefs):
    """Perform linear regression between activations and belief states"""
    batch_size, n_ctx, d_model = activations.shape
    belief_dim = transformer_input_beliefs.shape[-1]
    activations_flattened = activations.view(-1, d_model).cpu().numpy()
    transformer_input_beliefs_flattened = transformer_input_beliefs.view(-1, belief_dim).cpu().numpy()

    regression = LinearRegression()
    regression.fit(activations_flattened, transformer_input_beliefs_flattened)
    belief_predictions = regression.predict(activations_flattened)
    belief_predictions = belief_predictions.reshape(batch_size, n_ctx, belief_dim)
    
    error = regression.score(activations_flattened, transformer_input_beliefs_flattened)
    return error, belief_predictions

def main():
    # Create the processes
    micro_process, meso_process, macro_process, dic_node, dic_comm = create_random_walk_processes()
    
    # Define mapping functions
    def micro_to_meso(node):
        return dic_node[node]

    def meso_to_macro(community):
        return dic_comm[community]

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Build MSPs for each level
    depth = 3
    print("Building MSPs...")
    micro_msp, micro_tree_paths, micro_tree_beliefs, micro_msp_belief_index, micro_myopic_entropy_rate = build_process_msp(micro_process, depth, "Micro", verbose=True)
    meso_msp, meso_tree_paths, meso_tree_beliefs, meso_msp_belief_index, meso_myopic_entropy_rate = build_process_msp(meso_process, depth, "Meso", verbose=True)
    macro_msp, macro_tree_paths, macro_tree_beliefs, macro_msp_belief_index, macro_myopic_entropy_rate = build_process_msp(macro_process, depth, "Macro", verbose=True)

    # Set up transformer inputs
    transformer_inputs = [x for x in micro_tree_paths if len(x) == depth-1]
    transformer_inputs = torch.tensor(transformer_inputs, dtype=torch.int).to(device)

    # Create meso and macro inputs by mapping from micro
    meso_transformer_inputs = torch.tensor([micro_to_meso(x.item()) for x in transformer_inputs.flatten()]).reshape(transformer_inputs.shape).to(device)
    macro_transformer_inputs = torch.tensor([meso_to_macro(x.item()) for x in meso_transformer_inputs.flatten()]).reshape(meso_transformer_inputs.shape).to(device)

    # Get belief states for each level
    micro_transformer_input_beliefs, transformer_input_belief_indices = get_beliefs_for_transformer_inputs(
        transformer_inputs, micro_msp_belief_index, micro_tree_paths, micro_tree_beliefs)
    meso_transformer_input_beliefs, meso_transformer_input_belief_indices = get_beliefs_for_transformer_inputs(
        meso_transformer_inputs, meso_msp_belief_index, meso_tree_paths, meso_tree_beliefs)
    macro_transformer_input_beliefs, macro_transformer_input_belief_indices = get_beliefs_for_transformer_inputs(
        macro_transformer_inputs, macro_msp_belief_index, macro_tree_paths, macro_tree_beliefs)

    # Define transformer configuration (matching Fernando exactly)
    n_layers = 2
    n_heads = 12
    d_model = 100
    n_ctx = 10
    d_head = 48
    d_mlp = 12

    train_config = {
        'n_ctx': n_ctx,
        'd_model': d_model,
        'n_layers': n_layers,
        'n_heads': n_heads,
        'd_head': d_head,
        'd_mlp': d_mlp,
        'act_fn': 'relu',
        'seed': 42,
        'd_vocab': micro_process.num_states,  # 20 for micro process
        'attn_only': False,
        'optimizer': 'adamw',
        'batch_size': 500,
        'weight_decay': 0.0,
        'attention_dir': 'causal',
        'learning_rate': 3e-5,
        'normalization_type': 'LN',
    }

    # Create transformer model
    config = HookedTransformerConfig(
        d_model=train_config['d_model'],
        d_head=train_config['d_head'],
        n_layers=train_config['n_layers'],
        n_ctx=train_config['n_ctx'],
        n_heads=train_config['n_heads'],
        d_mlp=train_config['d_mlp'],
        d_vocab=train_config['d_vocab'],
        seed=train_config['seed'],
        device=device,
        act_fn=train_config['act_fn'],
        attn_only=train_config['attn_only'],
        normalization_type=train_config['normalization_type'],
    )
    
    model = HookedTransformer(config)
    print(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters")

    # Create optimizer and criterion
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config['learning_rate'], weight_decay=train_config['weight_decay'])
    criterion = nn.CrossEntropyLoss(reduction="none")

    # Calculate minimum cross entropy
    minimum_cross_entropy = calculate_myopic_entropy_rate(micro_process, depth=train_config['n_ctx']+1)
    minimum_loss = torch.tensor(minimum_cross_entropy, dtype=torch.float32).to(device)

    # Create infinite dataset and dataloader
    train_dataset = CustomProcessDataset(micro_process, sequence_length=train_config['n_ctx'], 
                                       num_samples=1000, fixed=False)  # Infinite data
    train_dataloader = DataLoader(train_dataset, batch_size=train_config['batch_size'], 
                                 collate_fn=process_dataset_collate_fn)

    # Train the model
    losses = train_model(model, optimizer, train_dataloader, criterion, minimum_loss, device, patience=20, min_improvement=0.01)
    
    # Check if loss is decreasing
    print(f"\nLoss trend: {losses[0]:.4f} -> {losses[-1]:.4f}")
    if losses[-1] < losses[0]:
        print("✓ Loss is decreasing - model is learning!")
    else:
        print("✗ Loss is not decreasing - model may not be learning properly")

    # Evaluate model performance on different levels
    print("\nEvaluating model performance on different levels...")
    model.eval()
    logits, cache = model.run_with_cache(transformer_inputs, names_filter=lambda name: 'resid_post' in name)

    # Calculate R2 scores for each level
    name = f'blocks.{n_layers-1}.hook_resid_post'
    activations = cache[name]
    
    micro_error, micro_belief_predictions = regression_activation_to_beliefs(activations, micro_transformer_input_beliefs)
    meso_error, meso_belief_predictions = regression_activation_to_beliefs(activations, meso_transformer_input_beliefs)
    macro_error, macro_belief_predictions = regression_activation_to_beliefs(activations, macro_transformer_input_beliefs)

    print(f"Micro level R2 score: {micro_error:.4f}")
    print(f"Meso level R2 score: {meso_error:.4f}")
    print(f"Macro level R2 score: {macro_error:.4f}")

    # Calculate R2 scores across all layers
    print("\nR2 scores across layers:")
    for k in range(n_layers):
        name = f'blocks.{k}.hook_resid_post'
        activations = cache[name]
        
        micro_er, _ = regression_activation_to_beliefs(activations, micro_transformer_input_beliefs)
        meso_er, _ = regression_activation_to_beliefs(activations, meso_transformer_input_beliefs)
        macro_er, _ = regression_activation_to_beliefs(activations, macro_transformer_input_beliefs)
        
        print(f"Layer {k+1}: Micro={micro_er:.4f}, Meso={meso_er:.4f}, Macro={macro_er:.4f}")

if __name__ == "__main__":
    main() 