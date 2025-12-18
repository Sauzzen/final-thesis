"""
Map Generator GUI - Thesis Defense Demo
Compatible with the three-phase hierarchical RL system
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from PIL import Image, ImageTk
import os
import sys
import subprocess
import shutil

# Add hierarchical directory to path for imports
_HIERARCHICAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hierarchical')
if _HIERARCHICAL_PATH not in sys.path:
    sys.path.insert(0, _HIERARCHICAL_PATH)

# Type hints for imported modules (resolved at runtime)
try:
    from map_env import MapEnvironment  # type: ignore
    from train_agent import ImprovedRLAgent  # type: ignore
except ImportError:
    # Will be imported when needed in load_model()
    MapEnvironment = None  # type: ignore
    ImprovedRLAgent = None  # type: ignore

class MapGeneratorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("2D Game Map Generator - Hybrid RL + Rule-Based System")
        self.root.geometry("1000x900")
        self.root.configure(bg="#f0f0f0")
        
        # Initialize variables
        self.hierarchical_loaded = False
        self.hybrid_loaded = False
        self.hierarchical_env = None
        self.hierarchical_agent = None
        self.hybrid_env = None
        self.hybrid_agent = None
        self.current_map = None
        
        # Create UI
        self.create_widgets()
        
        # Try to load trained model
        self.attempt_load_model()
    
    def create_widgets(self):
        """Create all UI components"""
        
        # Header
        header_frame = tk.Frame(self.root, bg="#2c3e50", height=80)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="2D Game Map Generator",
            font=("Arial", 24, "bold"),
            bg="#2c3e50",
            fg="white"
        )
        title_label.pack(pady=10)
        
        subtitle_label = tk.Label(
            header_frame,
            text="Hybrid Reinforcement Learning + Rule-Based System",
            font=("Arial", 12),
            bg="#2c3e50",
            fg="#ecf0f1"
        )
        subtitle_label.pack()
        
        # Main container
        main_container = tk.Frame(self.root, bg="#f0f0f0")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Left panel - Controls
        control_panel = tk.LabelFrame(
            main_container,
            text="Generation Controls",
            font=("Arial", 14, "bold"),
            bg="white",
            padx=15,
            pady=15
        )
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Method selection
        tk.Label(
            control_panel,
            text="Generation Method:",
            font=("Arial", 12, "bold"),
            bg="white"
        ).pack(anchor="w", pady=(5, 5))
        
        self.method_var = tk.StringVar(value="perlin")
        
        methods = [
            ("RL-Based (Pure Hierarchical)", "hierarchical", 
             "Pure RL approach (no rule-based polish)\nSame model as Hybrid, RL-only output"),
            ("Hybrid (RL + Rule-Based)", "hybrid",
             "RL generation + rule-based polish\nBalanced approach, smoothest shores"),
            ("Perlin Noise (Procedural)", "perlin",
             "Uses fractal Perlin noise\nFast procedural generation")
        ]
        
        for text, value, tooltip in methods:
            rb = tk.Radiobutton(
                control_panel,
                text=text,
                variable=self.method_var,
                value=value,
                font=("Arial", 11),
                bg="white",
                activebackground="white",
                command=self.on_method_change
            )
            rb.pack(anchor="w", pady=3)
        
        tk.Frame(control_panel, height=20, bg="white").pack()  # Spacer
        
        # Seed input
        tk.Label(
            control_panel,
            text="Random Seed:",
            font=("Arial", 12, "bold"),
            bg="white"
        ).pack(anchor="w", pady=(5, 5))
        
        seed_frame = tk.Frame(control_panel, bg="white")
        seed_frame.pack(fill=tk.X, pady=5)
        
        self.seed_entry = tk.Entry(
            seed_frame,
            font=("Arial", 12),
            width=15
        )
        self.seed_entry.pack(side=tk.LEFT, padx=(0, 5))
        self.seed_entry.insert(0, str(np.random.randint(0, 100000)))
        
        tk.Button(
            seed_frame,
            text="Randomize",
            font=("Arial", 10),
            command=self.randomize_seed,
            width=10
        ).pack(side=tk.LEFT)
        
        tk.Frame(control_panel, height=20, bg="white").pack()  # Spacer
        
        # Generate button
        self.generate_btn = tk.Button(
            control_panel,
            text="Generate Map",
            font=("Arial", 14, "bold"),
            bg="#27ae60",
            fg="white",
            activebackground="#229954",
            activeforeground="white",
            command=self.generate_map,
            height=2,
            cursor="hand2"
        )
        self.generate_btn.pack(fill=tk.X, pady=10)
        
        # Export button
        self.export_btn = tk.Button(
            control_panel,
            text="Export Map",
            font=("Arial", 12),
            bg="#3498db",
            fg="white",
            activebackground="#2980b9",
            activeforeground="white",
            command=self.export_map,
            state=tk.DISABLED
        )
        self.export_btn.pack(fill=tk.X, pady=5)
        
        # Play Map button
        self.play_btn = tk.Button(
            control_panel,
            text="Play This Map",
            font=("Arial", 12, "bold"),
            bg="#e74c3c",
            fg="white",
            activebackground="#c0392b",
            activeforeground="white",
            command=self.play_map,
            state=tk.DISABLED,
            cursor="hand2"
        )
        self.play_btn.pack(fill=tk.X, pady=5)
        
        # Show Pipeline Stages button (for Hybrid only)
        self.pipeline_btn = tk.Button(
            control_panel,
            text="📊 Show Pipeline Stages",
            font=("Arial", 11),
            bg="#9b59b6",
            fg="white",
            activebackground="#8e44ad",
            activeforeground="white",
            command=self.show_pipeline_stages,
            state=tk.DISABLED,
            cursor="hand2"
        )
        self.pipeline_btn.pack(fill=tk.X, pady=5)
        
        tk.Frame(control_panel, height=20, bg="white").pack()  # Spacer
        
        # Status indicator
        self.status_frame = tk.Frame(control_panel, bg="white")
        self.status_frame.pack(fill=tk.X, pady=10)
        
        tk.Label(
            self.status_frame,
            text="System Status:",
            font=("Arial", 11, "bold"),
            bg="white"
        ).pack(anchor="w")
        
        self.status_label = tk.Label(
            self.status_frame,
            text="Initializing...",
            font=("Arial", 10),
            bg="white",
            fg="gray",
            wraplength=200,
            justify=tk.LEFT
        )
        self.status_label.pack(anchor="w", pady=(5, 0))
        
        # Right panel - Display
        display_panel = tk.Frame(main_container, bg="white")
        display_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Map canvas
        canvas_frame = tk.LabelFrame(
            display_panel,
            text="Generated Map (64×64)",
            font=("Arial", 12, "bold"),
            bg="white",
            padx=10,
            pady=10
        )
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.canvas = tk.Canvas(
            canvas_frame,
            width=640,
            height=640,
            bg="#ecf0f1",
            highlightthickness=1,
            highlightbackground="#bdc3c7"
        )
        self.canvas.pack()
        
        # Initial placeholder
        self.canvas.create_text(
            320, 320,
            text="Click 'Generate Map' to start",
            font=("Arial", 16),
            fill="#7f8c8d"
        )
        
        # Metrics panel
        metrics_frame = tk.LabelFrame(
            display_panel,
            text="Quality Metrics",
            font=("Arial", 12, "bold"),
            bg="white",
            padx=15,
            pady=10
        )
        metrics_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        self.metrics_container = tk.Frame(metrics_frame, bg="white")
        self.metrics_container.pack()
        
        # Initial metrics placeholder
        tk.Label(
            self.metrics_container,
            text="No metrics available yet",
            font=("Arial", 11),
            bg="white",
            fg="gray"
        ).pack()
    
    def attempt_load_model(self):
        """Try to load trained RL models"""
        # Try loading hybrid model FIRST (used for both Hybrid AND Hierarchical)
        hybrid_path = "Hybrid/checkpoints/best_model.pth"
        if os.path.exists(hybrid_path):
            try:
                self.load_model(hybrid_path, model_type='hybrid')
                # If Hybrid loads successfully, use it for Hierarchical too
                if self.hybrid_loaded:
                    self.hierarchical_loaded = True
                    self.hierarchical_env = self.hybrid_env
                    self.hierarchical_agent = self.hybrid_agent
                    print("✓ Using Hybrid model for both Hierarchical and Hybrid generation (consistency)")
            except Exception as e:
                print(f"Failed to load hybrid model: {e}")
        
        # Update status
        if self.hierarchical_loaded or self.hybrid_loaded:
            models = []
            if self.hierarchical_loaded and self.hybrid_loaded:
                models.append("Hierarchical (via Hybrid)")
                models.append("Hybrid")
            elif self.hybrid_loaded:
                models.append("Hybrid")
            
            self.status_label.config(
                text=f"✓ Models loaded:\n{', '.join(models)}",
                fg="#27ae60"
            )
        else:
            print("\n" + "="*60)
            print("  ⚠ NO TRAINED MODELS FOUND")
            print("  Running in PERLIN NOISE MODE")
            print("="*60 + "\n")
            
            self.status_label.config(
                text="⚠ No trained models found\nUsing Perlin noise generation",
                fg="#e67e22"
            )
    
    def load_model(self, model_path, model_type='hierarchical'):
        """Load trained RL model"""
        print(f"Loading {model_type} model from: {model_path}")
        
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Import torch
            import torch
            import importlib
            
            # Determine input channels based on model type
            # Load the actual model to check its expected input channels
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            if isinstance(checkpoint, dict) and 'policy_state' in checkpoint:
                first_layer_key = list(checkpoint['policy_state'].keys())[0]
                first_layer = checkpoint['policy_state'][first_layer_key]
            else:
                first_layer_key = list(checkpoint.keys())[0]
                first_layer = checkpoint[first_layer_key]
            
            # Extract input channels from first conv layer shape
            input_channels = first_layer.shape[1] if len(first_layer.shape) == 4 else 5
            
            print(f"Detected input channels: {input_channels}")
            
            if model_type == 'hierarchical':
                subfolder = 'hierarchical'
            else:  # hybrid
                subfolder = 'Hybrid'
            
            # Clear any cached imports and set correct path
            module_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), subfolder)
            
            # Temporarily modify sys.path to import from correct folder
            original_path = sys.path.copy()
            sys.path.insert(0, module_path)
            
            # Force reload to get the correct version
            # Clear all related modules to prevent cross-contamination
            modules_to_clear = [
                'map_env', 
                'train_agent', 
                'rule_based_polish', 
                'rule_based_polish_enhanced'
            ]
            for module in modules_to_clear:
                if module in sys.modules:
                    del sys.modules[module]
            
            from map_env import MapEnvironment  # type: ignore
            from train_agent import ImprovedRLAgent  # type: ignore
            
            # Initialize environment
            env = MapEnvironment(
                size=64,
                action_mode='hierarchical',
                max_steps=20 if model_type == 'hierarchical' else 15
            )

            # Initialize agent with correct parameters
            agent = ImprovedRLAgent(
                state_size=(64, 64),
                action_size=9,
                input_channels=input_channels,
                device=torch.device('cpu'),
                gamma=0.98,
                lr=5e-4,
                batch_size=32,
                eps_start=0.0,  # No exploration for inference
                eps_end=0.0,
                eps_decay_episodes=1,
                eps_schedule="linear"
            )
            
            # Checkpoint already loaded above for channel detection
            
            # Load the policy network state
            if isinstance(checkpoint, dict):
                if 'policy_state' in checkpoint:
                    agent.policy_net.load_state_dict(checkpoint['policy_state'])
                elif 'model_state_dict' in checkpoint:
                    agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
                else:
                    # Assume whole checkpoint is the state_dict
                    agent.policy_net.load_state_dict(checkpoint)
            else:
                agent.policy_net.load_state_dict(checkpoint)
            
            agent.policy_net.eval()
            
            # Restore original sys.path
            sys.path = original_path
            
            # Store based on model type
            if model_type == 'hierarchical':
                self.hierarchical_env = env
                self.hierarchical_agent = agent
                self.hierarchical_loaded = True
            else:  # hybrid
                self.hybrid_env = env
                self.hybrid_agent = agent
                self.hybrid_loaded = True
            
            print(f"✓ {model_type.capitalize()} model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading {model_type} model: {e}")
            import traceback
            traceback.print_exc()
            # Restore path even on error
            if 'original_path' in locals():
                sys.path = original_path


    
    def on_method_change(self):
        """Handle method selection change"""
        method = self.method_var.get()
        
        if method == "hierarchical" and not self.hierarchical_loaded:
            messagebox.showwarning(
                "Model Not Available",
                "Hierarchical model not found. Switching to Perlin noise generation."
            )
            self.method_var.set("perlin")
        elif method == "hybrid" and not self.hybrid_loaded:
            messagebox.showwarning(
                "Model Not Available",
                "Hybrid model not found. Switching to Perlin noise generation."
            )
            self.method_var.set("perlin")
    
    def randomize_seed(self):
        """Generate random seed"""
        self.seed_entry.delete(0, tk.END)
        self.seed_entry.insert(0, str(np.random.randint(0, 100000)))
    
    def generate_map(self):
        """Generate a map using selected method"""
        import time
        
        self.status_label.config(text="⏳ Generating map...", fg="#3498db")
        self.generate_btn.config(state=tk.DISABLED)
        self.root.update()
        
        try:
            method = self.method_var.get()
            seed = int(self.seed_entry.get())
            
            # Track generation time and steps
            start_time = time.time()
            
            if method == "hierarchical" and self.hierarchical_loaded:
                # Use Hierarchical RL generation
                world, steps = self.generate_rl(seed, self.hierarchical_env, self.hierarchical_agent)
            elif method == "hybrid" and self.hybrid_loaded:
                # Use Hybrid RL generation
                world, steps = self.generate_rl(seed, self.hybrid_env, self.hybrid_agent)
            else:
                # Use Perlin noise generation
                world, steps = self.generate_perlin(seed)
            
            generation_time = time.time() - start_time
            
            # Store current map and metadata
            self.current_map = world
            self.current_generation_time = generation_time
            self.current_steps = steps
            self.current_seed = seed  # Store seed for pipeline visualization
            
            # Display map
            self.display_map(world)
            
            # Compute and display metrics
            metrics = self.compute_metrics(world)
            self.display_metrics(metrics, method, seed, generation_time, steps)
            
            # Enable export and play buttons
            self.export_btn.config(state=tk.NORMAL)
            self.play_btn.config(state=tk.NORMAL)
            
            # Enable pipeline button only for Hybrid method
            if method == "hybrid":
                self.pipeline_btn.config(state=tk.NORMAL)
            else:
                self.pipeline_btn.config(state=tk.DISABLED)
            
            self.status_label.config(
                text="✓ Generation complete!",
                fg="#27ae60"
            )
            
        except Exception as e:
            messagebox.showerror("Generation Error", str(e))
            self.status_label.config(
                text=f"✗ Error: {str(e)[:40]}...",
                fg="#e74c3c"
            )
            print(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            
        finally:
            self.generate_btn.config(state=tk.NORMAL)
    
    def generate_rl(self, seed, env, agent):
        """Generate map using RL model"""
        import torch
        
        # Reset environment with proper signature
        np.random.seed(seed)
        
        method = self.method_var.get()
        
        # Both methods use Perlin initialization (from Hybrid codebase)
        state = env.reset(init_mode='perlin', init_seed=seed)
        
        # Save Perlin initialization for pipeline visualization (both methods)
        if method == "hybrid":
            perlin_init = env.world.copy()
            os.makedirs('Hybrid/evaluation/perlin_init', exist_ok=True)
            np.save(f'Hybrid/evaluation/perlin_init/perlin_init_seed_{seed}.npy', perlin_init)
        elif method == "hierarchical":
            # Also save for hierarchical to show it's using same initialization
            perlin_init = env.world.copy()
            os.makedirs('Hybrid/evaluation/perlin_init', exist_ok=True)
            np.save(f'Hybrid/evaluation/perlin_init/perlin_hierarchical_seed_{seed}.npy', perlin_init)
        
        # Check if we need to trim channels (model expects fewer channels than env provides)
        expected_channels = agent.policy_net.conv1.in_channels
        actual_channels = state.shape[0]
        
        if actual_channels > expected_channels:
            print(f"Note: Trimming state from {actual_channels} to {expected_channels} channels for model compatibility")
            state = state[:expected_channels]
        
        done = False
        steps = 0
        max_steps = env.max_regions if hasattr(env, 'max_regions') else 20
        
        print(f"Generating with {method.upper()} (seed={seed})...")
        
        while not done and steps < max_steps:
            # Get valid action mask for current phase
            action_mask = env.get_valid_action_mask()
            
            # Select action (deterministic)
            with torch.no_grad():
                action = agent.act(state, action_mask, deterministic=True)
            
            # Take step
            next_state, reward, done = env.step(action)
            
            # Trim channels if needed
            if next_state.shape[0] > expected_channels:
                next_state = next_state[:expected_channels]
            
            state = next_state
            steps += 1
            
            # Update progress
            if steps % 5 == 0:
                progress = min(100, int(steps / max_steps * 100))
                self.status_label.config(
                    text=f"⏳ Generating... {progress}%",
                    fg="#3498db"
                )
                self.root.update()
        
        # Save after RL stage for pipeline visualization
        after_rl = env.world.copy()
        os.makedirs('Hybrid/evaluation/after_rl', exist_ok=True)
        if method == "hybrid":
            np.save(f'Hybrid/evaluation/after_rl/after_rl_seed_{seed}.npy', after_rl)
        else:
            np.save(f'Hybrid/evaluation/after_rl/after_rl_hierarchical_seed_{seed}.npy', after_rl)
        
        # KEY DIFFERENCE: Only apply rule-based polish for Hybrid, NOT for Hierarchical
        if method == "hybrid":
            print("Applying enhanced rule-based polish (Hybrid mode)...")
            polished_world = env.polish()
            env.world = polished_world  # Update environment's world
        else:
            print("Skipping rule-based polish (Hierarchical pure-RL mode)")
        
        print(f"✓ Generated in {steps} steps")
        return env.world, steps
    
    def generate_perlin(self, seed):
        """Generate map using Perlin noise (matches Hybrid/Hierarchical initialization EXACTLY)"""
        print(f"Generating with Perlin noise (seed={seed})...")
        
        # Import the SAME noise generation function that Hybrid uses
        hybrid_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Hybrid')
        if hybrid_path not in sys.path:
            sys.path.insert(0, hybrid_path)
        
        try:
            from map_env import generate_fractal_noise_2d
        except ImportError:
            print("Warning: Could not import Hybrid's noise function, using fallback")
            return self._generate_perlin_fallback(seed)
        
        size = 64
        steps = 1  # Perlin is single-step generation
        
        # Use EXACT same parameters as Hybrid initialization
        noise = generate_fractal_noise_2d(
            (size, size), 
            res=(4, 4),      # Same as Hybrid
            octaves=3,       # Same as Hybrid
            seed=seed
        )
        
        # Threshold to create land/water (EXACT same as Hybrid)
        threshold = 0.45 + (seed % 500) / 2000.0
        world = np.where(noise > threshold, 0, 1)  # 0=LAND, 1=WATER
        
        print("✓ Generated with Perlin noise (matches Hybrid init)")
        return world, steps
    
    def _generate_perlin_fallback(self, seed):
        """Fallback if Hybrid import fails"""
        np.random.seed(seed)
        size = 64
        noise = self._generate_fractal_noise(size, seed)
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-9)
        threshold = 0.45 + (seed % 500) / 2000.0
        world = np.where(noise > threshold, 0, 1)
        return world, 1
    
    def _generate_fractal_noise(self, size, seed):
        """Generate fractal Perlin-like noise"""
        np.random.seed(seed)
        noise = np.zeros((size, size), dtype=np.float32)
        
        # Multi-octave noise generation
        octaves = 3
        persistence = 0.5
        amplitude = 1.0
        frequency = 1.0
        
        for octave in range(octaves):
            # Generate random gradients
            grid_size = max(2, int(4 * frequency))
            gradients = np.random.randn(grid_size, grid_size)
            
            # Interpolate to full size
            from scipy.ndimage import zoom
            zoom_factor = size / grid_size
            octave_noise = zoom(gradients, zoom_factor, order=1)
            
            # Ensure correct size
            octave_noise = octave_noise[:size, :size]
            
            # Add to cumulative noise
            noise += amplitude * octave_noise
            
            # Update for next octave
            amplitude *= persistence
            frequency *= 2.0
        
        # Normalize to [0, 1]
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-9)
        return noise
    
    def _apply_shorelines(self, world):
        """Apply sand shorelines between land and water"""
        n = world.shape[0]
        new_world = world.copy()
        
        for r in range(n):
            for c in range(n):
                if world[r, c] == 1:  # WATER tile
                    # Check if adjacent to land
                    has_land = False
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < n and 0 <= nc < n and world[nr, nc] == 0:
                            has_land = True
                            break
                    
                    if has_land:
                        new_world[r, c] = 2  # SAND
        
        return new_world
    
    def display_map(self, world):
        """Display map on canvas"""
        # Color scheme
        colors = {
            0: (34, 139, 34),    # LAND - Forest Green
            1: (30, 144, 255),   # WATER - Dodger Blue
            2: (238, 214, 175)   # SAND - Wheat/Tan
        }
        
        # Create RGB image
        h, w = world.shape
        img_array = np.zeros((h, w, 3), dtype=np.uint8)
        
        for tile_type, color in colors.items():
            mask = (world == tile_type)
            img_array[mask] = color
        
        # Scale up to 640x640
        img = Image.fromarray(img_array, mode='RGB')
        img = img.resize((640, 640), Image.NEAREST)
        
        # Convert to PhotoImage
        self.photo = ImageTk.PhotoImage(img)
        
        # Display on canvas
        self.canvas.delete("all")
        self.canvas.create_image(320, 320, image=self.photo)
    
    def compute_metrics(self, world):
        """Compute quality metrics"""
        total_tiles = world.size
        
        # Count tile types
        water_count = np.sum(world == 1)
        sand_count = np.sum(world == 2)
        land_count = np.sum(world == 0)
        
        # Ratios
        water_ratio = water_count / total_tiles
        sand_ratio = sand_count / total_tiles
        land_ratio = land_count / total_tiles
        
        # Water ratio error (target: 35-45%)
        water_target = 0.40
        water_error = abs(water_ratio - water_target)
        
        # Sand quality (% of sand tiles at boundaries)
        sand_quality = self.compute_sand_quality(world)
        
        # Island coherence (largest island size)
        island_coherence = self.compute_island_coherence(world)
        
        # Acceptance criteria
        accepted = (
            water_error <= 0.02 and
            sand_quality >= 0.75 and
            0.20 <= island_coherence <= 0.60
        )
        
        return {
            'water_ratio': water_ratio,
            'sand_ratio': sand_ratio,
            'land_ratio': land_ratio,
            'water_error': water_error,
            'sand_quality': sand_quality,
            'island_coherence': island_coherence,
            'accepted': accepted
        }
    
    def compute_sand_quality(self, world):
        """Compute % of sand tiles properly positioned"""
        sand_tiles = (world == 2)
        if np.sum(sand_tiles) == 0:
            return 0.0
        
        # Check each sand tile
        valid_sand = 0
        total_sand = 0
        
        h, w = world.shape
        for r in range(h):
            for c in range(w):
                if world[r, c] == 2:
                    total_sand += 1
                    # Check if adjacent to both land and water
                    neighbors = []
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            neighbors.append(world[nr, nc])
                    
                    has_land = 0 in neighbors
                    has_water = 1 in neighbors
                    
                    if has_land and has_water:
                        valid_sand += 1
        
        return valid_sand / total_sand if total_sand > 0 else 0.0
    
    def compute_island_coherence(self, world):
        """Compute largest island as % of map"""
        from scipy.ndimage import label
        
        land_mask = (world == 0)
        labeled, num_features = label(land_mask)
        
        if num_features == 0:
            return 0.0
        
        sizes = [np.sum(labeled == i) for i in range(1, num_features + 1)]
        largest = max(sizes)
        
        return largest / world.size
    
    def display_metrics(self, metrics, method, seed, generation_time, steps):
        """Display quality metrics"""
        # Clear previous metrics
        for widget in self.metrics_container.winfo_children():
            widget.destroy()
        
        # Header
        header = tk.Frame(self.metrics_container, bg="white")
        header.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            header,
            text=f"Method: {method.upper()} | Seed: {seed}",
            font=("Arial", 11, "bold"),
            bg="white"
        ).pack(side=tk.LEFT)
        
        # Acceptance status
        status_color = "#27ae60" if metrics['accepted'] else "#e74c3c"
        status_text = "✓ PASS" if metrics['accepted'] else "✗ FAIL"
        
        tk.Label(
            header,
            text=status_text,
            font=("Arial", 11, "bold"),
            bg="white",
            fg=status_color
        ).pack(side=tk.RIGHT)
        
        # Performance metrics section
        perf_frame = tk.Frame(self.metrics_container, bg="white")
        perf_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            perf_frame,
            text=f"Generation Time: {generation_time:.3f}s | Steps: {steps}",
            font=("Arial", 10, "bold"),
            bg="white",
            fg="#3498db"
        ).pack()
        
        # Metrics grid
        metrics_grid = tk.Frame(self.metrics_container, bg="white")
        metrics_grid.pack(fill=tk.X)
        
        metric_data = [
            ("Water Ratio:", f"{metrics['water_ratio']*100:.1f}%", 
             f"(Target: 35-45%, Error: {metrics['water_error']*100:.1f}%)"),
            ("Sand Quality:", f"{metrics['sand_quality']*100:.1f}%", 
             "(Target: ≥75%)"),
            ("Island Size:", f"{metrics['island_coherence']*100:.1f}%", 
             "(Target: 20-60%)"),
            ("Land Ratio:", f"{metrics['land_ratio']*100:.1f}%", ""),
            ("Sand Ratio:", f"{metrics['sand_ratio']*100:.1f}%", "")
        ]
        
        for i, (label, value, target) in enumerate(metric_data):
            row = tk.Frame(metrics_grid, bg="white")
            row.pack(fill=tk.X, pady=2)
            
            tk.Label(
                row,
                text=label,
                font=("Arial", 10),
                bg="white",
                width=15,
                anchor="w"
            ).pack(side=tk.LEFT)
            
            tk.Label(
                row,
                text=value,
                font=("Arial", 10, "bold"),
                bg="white",
                width=10,
                anchor="w"
            ).pack(side=tk.LEFT)
            
            if target:
                tk.Label(
                    row,
                    text=target,
                    font=("Arial", 9),
                    bg="white",
                    fg="gray"
                ).pack(side=tk.LEFT)
    
    def export_map(self):
        """Export current map as image and JSON"""
        if self.current_map is None:
            return
        
        try:
            import json
            import time
            
            # Create export directory
            os.makedirs("exports", exist_ok=True)
            
            # Get method name for filename
            method = self.method_var.get()
            method_prefix = {
                "hierarchical": "hierarchical",
                "hybrid": "hybrid",
                "perlin": "perlin"
            }.get(method, "map")
            
            # Find next available number for this method
            existing_files = [f for f in os.listdir("exports") if f.startswith(method_prefix) and f.endswith(".png")]
            next_num = 1
            if existing_files:
                # Extract numbers from existing files
                numbers = []
                for f in existing_files:
                    try:
                        # Extract number between method prefix and .png
                        num_part = f.replace(method_prefix + "_map_", "").replace(".png", "")
                        numbers.append(int(num_part))
                    except:
                        pass
                if numbers:
                    next_num = max(numbers) + 1
            
            # Generate filename base with method and number
            png_filename = f"exports/{method_prefix}_map_{next_num}.png"
            json_filename = f"exports/{method_prefix}_map_{next_num}.json"
            
            # Save map visualization (PNG)
            colors = {
                0: (34, 139, 34),
                1: (30, 144, 255),
                2: (238, 214, 175)
            }
            
            h, w = self.current_map.shape
            img_array = np.zeros((h, w, 3), dtype=np.uint8)
            
            for tile_type, color in colors.items():
                mask = (self.current_map == tile_type)
                img_array[mask] = color
            
            img = Image.fromarray(img_array, mode='RGB')
            img = img.resize((640, 640), Image.NEAREST)
            img.save(png_filename)
            
            # Save map data (JSON)
            map_data = {
                "width": int(w),
                "height": int(h),
                "tiles": self.current_map.tolist(),
                "metadata": {
                    "generation_method": self.method_var.get(),
                    "seed": int(self.seed_entry.get()),
                    "generation_time_seconds": getattr(self, 'current_generation_time', 0.0),
                    "generation_steps": getattr(self, 'current_steps', 0),
                    "tile_legend": {
                        "0": "LAND",
                        "1": "WATER",
                        "2": "SAND"
                    }
                }
            }
            
            with open(json_filename, 'w') as f:
                json.dump(map_data, f, indent=2)
            
            messagebox.showinfo(
                "Export Successful",
                f"Map saved to:\n{png_filename}\n{json_filename}"
            )
            
        except Exception as e:
            messagebox.showerror("Export Error", str(e))
    
    def show_pipeline_stages(self):
        """Show visual comparison of Hybrid pipeline stages (Perlin → RL → Rules)"""
        if not hasattr(self, 'current_seed') or self.method_var.get() != "hybrid":
            messagebox.showwarning("Pipeline View", "This feature is only available for Hybrid generation!\nPlease generate a map with 'Hybrid RL + Rules' method first.")
            return
        
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
            from scipy.ndimage import label
            
            seed = self.current_seed
            
            # Tile colors (match main UI color scheme)
            LAND_COLOR = "#228b22"  # Forest Green (matches UI)
            WATER_COLOR = "#1e90ff"  # Dodger Blue (matches UI)
            SAND_COLOR = "#eed6af"   # Wheat/Tan (matches UI)
            TILE_CMAP = ListedColormap([LAND_COLOR, WATER_COLOR, SAND_COLOR])
            
            # Load all three stages
            eval_dir = 'Hybrid/evaluation'
            perlin_path = os.path.join(eval_dir, 'perlin_init', f'perlin_init_seed_{seed}.npy')
            rl_path = os.path.join(eval_dir, 'after_rl', f'after_rl_seed_{seed}.npy')
            
            # Check if stages were saved
            if not os.path.exists(perlin_path) or not os.path.exists(rl_path):
                messagebox.showinfo("Pipeline View", 
                    "Pipeline stages not available for this seed.\n\n"
                    "To enable pipeline visualization:\n"
                    "1. Generate maps in evaluation mode\n"
                    "2. Or run the evaluation script first"
                )
                return
            
            perlin = np.load(perlin_path)
            rl = np.load(rl_path)
            rules = self.current_map  # Current displayed map
            
            # Calculate metrics for each stage
            def calc_metrics(grid):
                LAND, WATER, SAND = 0, 1, 2
                land_mask = (grid == LAND)
                land_tiles = np.sum(land_mask)
                water_tiles = np.sum(grid == WATER)
                sand_tiles = np.sum(grid == SAND)
                
                labeled_land, _ = label(land_mask)
                if land_tiles > 0:
                    land_sizes = np.bincount(labeled_land.flatten())[1:]
                    connectivity = np.max(land_sizes) / land_tiles if len(land_sizes) > 0 else 0
                else:
                    connectivity = 0
                
                return {
                    'land': land_tiles, 'water': water_tiles, 'sand': sand_tiles,
                    'connectivity': connectivity
                }
            
            perlin_m = calc_metrics(perlin)
            rl_m = calc_metrics(rl)
            rules_m = calc_metrics(rules)
            
            # Create figure
            fig = plt.figure(figsize=(20, 7))
            fig.suptitle(f'🗺️ Hybrid Pipeline Progression: Seed {seed}', 
                         fontsize=18, fontweight='bold', y=0.98)
            
            axes = [plt.subplot(1, 3, i+1) for i in range(3)]
            
            # Stage 1: Perlin
            axes[0].imshow(perlin, cmap=TILE_CMAP, vmin=0, vmax=2, interpolation='nearest')
            axes[0].set_title('Stage 1: Perlin Initialization\n(Starting Point)', 
                              fontsize=14, fontweight='bold', pad=15)
            axes[0].axis('off')
            
            info_text = (
                f"PERLIN BASELINE\n\n"
                f"Method: Perlin Noise\n"
                f"Octaves: 3\n"
                f"Smoothing: Yes (σ=1.5)\n"
                f"Island extraction: Yes\n\n"
                f"Land:  {perlin_m['land']} tiles\n"
                f"Water: {perlin_m['water']} tiles\n"
                f"Sand:  {perlin_m['sand']} tiles\n\n"
                f"Connectivity: {perlin_m['connectivity']:.3f}"
            )
            axes[0].text(0.02, 0.02, info_text, transform=axes[0].transAxes,
                         fontsize=10, verticalalignment='bottom',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
                         family='monospace')
            
            # Stage 2: After RL
            axes[1].imshow(rl, cmap=TILE_CMAP, vmin=0, vmax=2, interpolation='nearest')
            axes[1].set_title('Stage 2: After RL Refinement\n(Learned Improvements)', 
                              fontsize=14, fontweight='bold', pad=15)
            axes[1].axis('off')
            
            delta_conn = rl_m['connectivity'] - perlin_m['connectivity']
            delta_land = rl_m['land'] - perlin_m['land']
            
            info_text = (
                f"AFTER RL AGENT\n\n"
                f"Model: Trained DQN\n"
                f"Action mode: Hierarchical\n"
                f"Input channels: 4\n\n"
                f"Land:  {rl_m['land']} tiles ({delta_land:+d})\n"
                f"Water: {rl_m['water']} tiles\n"
                f"Sand:  {rl_m['sand']} tiles\n\n"
                f"Connectivity: {rl_m['connectivity']:.3f}\n"
                f"Δ: {delta_conn:+.3f}"
            )
            axes[1].text(0.02, 0.02, info_text, transform=axes[1].transAxes,
                         fontsize=10, verticalalignment='bottom',
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9),
                         family='monospace')
            
            # Stage 3: After Rules
            axes[2].imshow(rules, cmap=TILE_CMAP, vmin=0, vmax=2, interpolation='nearest')
            axes[2].set_title('Stage 3: After Rule-Based Polish\n(Final Output)', 
                              fontsize=14, fontweight='bold', pad=15)
            axes[2].axis('off')
            
            delta_conn_final = rules_m['connectivity'] - perlin_m['connectivity']
            delta_land_final = rules_m['land'] - perlin_m['land']
            
            info_text = (
                f"FINAL HYBRID OUTPUT\n\n"
                f"Rules applied:\n"
                f"- Island adjustment\n"
                f"- Shoreline sand\n"
                f"- Pocket filling\n"
                f"- Sand cleanup\n\n"
                f"Land:  {rules_m['land']} tiles ({delta_land_final:+d})\n"
                f"Water: {rules_m['water']} tiles\n"
                f"Sand:  {rules_m['sand']} tiles\n\n"
                f"Connectivity: {rules_m['connectivity']:.3f}\n"
                f"Δ Total: {delta_conn_final:+.3f}"
            )
            axes[2].text(0.02, 0.02, info_text, transform=axes[2].transAxes,
                         fontsize=10, verticalalignment='bottom',
                         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9),
                         family='monospace')
            
            # Add arrows between stages
            fig.text(0.315, 0.5, '→', fontsize=60, ha='center', va='center', 
                     fontweight='bold', color='gray', alpha=0.5)
            fig.text(0.645, 0.5, '→', fontsize=60, ha='center', va='center',
                     fontweight='bold', color='gray', alpha=0.5)
            
            # Add legend
            legend_elements = [
                plt.Rectangle((0, 0), 1, 1, fc=LAND_COLOR, label='Land'),
                plt.Rectangle((0, 0), 1, 1, fc=WATER_COLOR, label='Water'),
                plt.Rectangle((0, 0), 1, 1, fc=SAND_COLOR, label='Sand')
            ]
            fig.legend(handles=legend_elements, loc='lower center', 
                       ncol=3, fontsize=12, frameon=True, fancybox=True)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.96])
            plt.show()
            
        except Exception as e:
            messagebox.showerror("Pipeline View Error", f"Could not display pipeline stages:\n{str(e)}")
            print(f"Pipeline view error: {e}")
            import traceback
            traceback.print_exc()
    
    def play_map(self):
        """Launch the Game Demo with the current map"""
        if self.current_map is None:
            messagebox.showwarning("No Map", "Please generate a map first!")
            return
        
        try:
            import json
            
            # Create Game_demo/maps directory if it doesn't exist
            game_maps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Game_demo', 'maps')
            os.makedirs(game_maps_dir, exist_ok=True)
            
            # Save current map to game's maps folder
            current_map_path = os.path.join(game_maps_dir, 'current_map.json')
            
            h, w = self.current_map.shape
            map_data = {
                "width": int(w),
                "height": int(h),
                "tiles": self.current_map.tolist(),
                "metadata": {
                    "generation_method": self.method_var.get(),
                    "seed": int(self.seed_entry.get()),
                    "generation_time_seconds": getattr(self, 'current_generation_time', 0.0),
                    "generation_steps": getattr(self, 'current_steps', 0),
                    "tile_legend": {
                        "0": "LAND",
                        "1": "WATER",
                        "2": "SAND"
                    }
                }
            }
            
            with open(current_map_path, 'w') as f:
                json.dump(map_data, f, indent=2)
            
            # Launch the game
            game_main_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Game_demo', 'main.py')
            game_demo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Game_demo')
            
            if not os.path.exists(game_main_path):
                messagebox.showerror("Game Not Found", f"Could not find Game Demo at:\n{game_main_path}")
                return
            
            # Launch game as subprocess with correct working directory and relative map path
            subprocess.Popen(
                [sys.executable, 'main.py', 'maps/current_map.json'],
                cwd=game_demo_dir
            )
            
            messagebox.showinfo(
                "Game Launched",
                "Game Demo is starting!\nYour generated map will load automatically."
            )
            
        except Exception as e:
            messagebox.showerror("Launch Error", f"Failed to launch game:\n{str(e)}")

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("exports", exist_ok=True)
    
    # Launch GUI
    root = tk.Tk()
    app = MapGeneratorGUI(root)
    root.mainloop()
