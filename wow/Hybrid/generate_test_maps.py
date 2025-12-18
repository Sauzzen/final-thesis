"""
Generate Hybrid RL Maps with Full Pipeline Tracking
Saves: Perlin init → After RL → After rule polish
"""
import os
import time
import numpy as np
import torch
from map_env import MapEnvironment
from train_agent import ImprovedRLAgent
from rule_based_polish_enhanced import EnhancedRuleBasedPolisher
import visualize_map
import json

# Configuration
NUM_MAPS = 50
WORLD_SIZE = 64
MODEL_PATH = "checkpoints/best_model.pth"
OUTPUT_DIR = "evaluation"
SEEDS = list(range(NUM_MAPS))

def generate_evaluation_maps():
    """Generate Hybrid RL+Rules maps - simplified to match UI approach"""
    
    # Create output directories
    maps_dir = os.path.join(OUTPUT_DIR, "maps")
    perlin_init_dir = os.path.join(OUTPUT_DIR, "perlin_init")
    after_rl_dir = os.path.join(OUTPUT_DIR, "after_rl")
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(perlin_init_dir, exist_ok=True)
    os.makedirs(after_rl_dir, exist_ok=True)
    
    # Load trained agent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    
    env = MapEnvironment(size=WORLD_SIZE, action_mode="hierarchical")
    action_size = 9
    agent = ImprovedRLAgent(
        state_size=(WORLD_SIZE, WORLD_SIZE),
        action_size=action_size,
        input_channels=4,  # Hybrid uses 4 channels
        device=device
    )
    
    # Initialize ENHANCED rule-based polisher (aggressive hole filling + smoothing)
    polisher = EnhancedRuleBasedPolisher(
        max_hole_size=25,          # Fill water holes up to 25 pixels
        border_width=1,            # 1-pixel sand border
        smooth_iterations=1,       # 1 smoothing pass
        keep_top_n_islands=5       # Keep 5 largest land regions
    )
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        return
    
    agent.load_checkpoint(MODEL_PATH, load_buffer=False)
    print(f"✅ Loaded trained model from {MODEL_PATH}")
    
    # Storage for metadata
    metadata = []
    
    print(f"\n🗺️  Generating {NUM_MAPS} Hybrid RL+Rules maps...")
    print("=" * 60)
    print("3-Stage Process: Perlin Init → RL Refinement → Rule Enhancement")
    print("=" * 60)
    
    for i, seed in enumerate(SEEDS):
        # Set seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        start_time = time.time()
        
        # Reset with explicit seed (generates Perlin init)
        state = env.reset(init_mode="perlin", init_seed=seed)
        
        # Capture Perlin initialization BEFORE RL
        perlin_init = env.get_full_world().copy()
        np.save(os.path.join(perlin_init_dir, f"perlin_init_seed_{seed}.npy"), perlin_init)
        
        # Run RL refinement (exactly as UI does it)
        done = False
        steps = 0
        max_steps = env.max_regions if hasattr(env, 'max_regions') else 15
        
        while not done and steps < max_steps:
            action_mask = env.get_valid_action_mask()
            action = agent.act(state, action_mask, deterministic=True)
            next_state, reward, done = env.step(action)
            state = next_state
            steps += 1
        
        # Save after RL (before rules)
        after_rl = env.get_full_world().copy()
        np.save(os.path.join(after_rl_dir, f"after_rl_seed_{seed}.npy"), after_rl)
        
        # Apply rule-based polish
        try:
            final_map = polisher.apply(after_rl)
        except Exception as e:
            print(f"⚠️  Rule polish failed for seed {seed}: {e}")
            final_map = after_rl
        
        generation_time = time.time() - start_time
        
        # Save final map
        visualize_map.save_full_map(final_map, f"seed_{seed}", save_dir=maps_dir)
        
        # Save final map as numpy
        grid_filename = f"grid_seed_{seed}.npy"
        grid_path = os.path.join(maps_dir, grid_filename)
        np.save(grid_path, final_map)
        
        # The actual filename created by visualize_map
        map_filename = f"full_map_epseed_{seed}.png"
        
        # Calculate metrics on final map
        from map_env import compute_map_metrics
        metrics = compute_map_metrics(final_map)
        
        # Store metadata
        metadata.append({
            'seed': seed,
            'map_filename': map_filename,
            'generation_time_seconds': round(generation_time, 4),
            'steps': steps,
            'land_fraction': round(metrics['land_frac'], 4),
            'water_fraction': round(metrics['water_frac'], 4),
            'sand_fraction': round(metrics['sand_frac'], 4),
            'largest_land_fraction': round(metrics['largest_land_frac'], 4),
            'sand_quality': round(metrics['sand_quality'], 4)
        })
        
        # Progress update
        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{NUM_MAPS} maps... (avg time: {generation_time:.3f}s)")
    
    print("=" * 60)
    
    # Save metadata to CSV
    import pandas as pd
    metadata_df = pd.DataFrame(metadata)
    metadata_csv = os.path.join(OUTPUT_DIR, "generation_metadata.csv")
    metadata_df.to_csv(metadata_csv, index=False)
    
    # Calculate and save summary statistics
    summary = {
        'total_maps': NUM_MAPS,
        'stages_tracked': 3,  # Perlin init → RL → Rules
        'avg_generation_time': round(metadata_df['generation_time_seconds'].mean(), 4),
        'std_generation_time': round(metadata_df['generation_time_seconds'].std(), 4),
        'min_generation_time': round(metadata_df['generation_time_seconds'].min(), 4),
        'max_generation_time': round(metadata_df['generation_time_seconds'].max(), 4),
        'avg_steps': round(metadata_df['steps'].mean(), 2),
        'avg_land_fraction': round(metadata_df['land_fraction'].mean(), 4),
        'avg_largest_land_fraction': round(metadata_df['largest_land_fraction'].mean(), 4),
        'std_largest_land_fraction': round(metadata_df['largest_land_fraction'].std(), 4)
    }
    
    summary_path = os.path.join(OUTPUT_DIR, "generation_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("\n📊 GENERATION SUMMARY")
    print("=" * 60)
    print(f"Total maps generated: {summary['total_maps']}")
    print(f"Stages tracked: Perlin init → RL refinement → Rule enhancement")
    print(f"Average generation time: {summary['avg_generation_time']}s (±{summary['std_generation_time']}s)")
    print(f"Generation time range: {summary['min_generation_time']}s - {summary['max_generation_time']}s")
    print(f"Average steps per map: {summary['avg_steps']}")
    print(f"Average land fraction: {summary['avg_land_fraction']}")
    print(f"Average connectivity: {summary['avg_largest_land_fraction']}")
    print("=" * 60)
    
    print(f"\n✅ Files saved:")
    print(f"   📁 Maps: {maps_dir}/")
    print(f"   📄 Metadata: {metadata_csv}")
    print(f"   📄 Summary: {summary_path}")
    print(f"\n🎯 Next step: Run analyze_sequential_results.py to calculate quality metrics")

if __name__ == "__main__":
    generate_evaluation_maps()
