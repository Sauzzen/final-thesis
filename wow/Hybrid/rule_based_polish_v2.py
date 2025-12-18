# rule_based_polish_v2.py - IMPROVED VERSION
import numpy as np
from scipy.ndimage import (label, binary_fill_holes, binary_erosion, binary_dilation, 
                           binary_opening, binary_closing, generate_binary_structure,
                           distance_transform_edt, gaussian_filter)
from map_env import LAND, WATER, SAND, NUM_TILES

class RuleBasedPolisherV2:
    """
    Enhanced rule-based polishing combining:
    1. RL's learned patterns (preserved)
    2. Morphological operations (smoothing)
    3. Connected component filtering (noise removal)
    4. Water ratio optimization (target constraints)
    """
    
    def __init__(self, 
                 min_island_frac: float = 0.15, 
                 max_island_frac: float = 0.6,
                 min_component_size: int = 5,
                 morphology_iterations: int = 2,
                 target_water_ratio: float = 0.35,
                 water_tolerance: float = 0.05,
                 smoothing_sigma: float = 1.0):
        """
        Enhanced polisher with scientific algorithms
        
        Args:
            min_island_frac: Minimum main island size fraction
            max_island_frac: Maximum main island size fraction
            min_component_size: Remove disconnected regions smaller than this
            morphology_iterations: Smoothing strength (1-3 recommended)
            target_water_ratio: Desired water fraction (0.3-0.4 typical)
            water_tolerance: Acceptable water ratio deviation
            smoothing_sigma: Gaussian smoothing strength
        """
        self.min_island_frac = min_island_frac
        self.max_island_frac = max_island_frac
        self.min_component_size = min_component_size
        self.morphology_iterations = morphology_iterations
        self.target_water_ratio = target_water_ratio
        self.water_tolerance = water_tolerance
        self.smoothing_sigma = smoothing_sigma
        self.struct = generate_binary_structure(2, 2)  # 8-connectivity

    # ========================================
    # MAIN PIPELINE
    # ========================================
    
    def apply(self, grid: np.ndarray) -> np.ndarray:
        """
        Apply full polishing pipeline
        
        Pipeline:
        1. Remove small disconnected components (noise)
        2. Morphological smoothing (remove spots, smooth boundaries)
        3. Optimize sand placement (beaches only)
        4. Adjust water ratio (target constraint)
        5. Final cleanup
        """
        n = grid.shape[0]
        result = grid.copy()
        
        # Step 1: Remove noise (small isolated regions)
        result = self._remove_small_components(result)
        
        # Step 2: Morphological smoothing
        result = self._morphological_smoothing(result)
        
        # Step 3: Optimize sand placement (land-water boundaries only)
        result = self._optimize_sand_placement(result)
        
        # Step 4: Adjust water ratio to target
        result = self._adjust_water_ratio(result, n)
        
        # Step 5: Final small component cleanup
        result = self._remove_small_components(result, min_size=3)
        
        # Step 6: Ensure main island constraints (original logic preserved)
        self._adjust_islands(result, n)
        
        return result

    # ========================================
    # ALGORITHM 1: Connected Component Filtering
    # ========================================
    
    def _remove_small_components(self, grid, min_size=None):
        """
        Remove small disconnected regions (noise removal)
        Scientific basis: Connected component analysis
        """
        if min_size is None:
            min_size = self.min_component_size
            
        result = grid.copy()
        
        for tile_type in [LAND, WATER, SAND]:
            mask = (grid == tile_type)
            labeled, num_features = label(mask)
            
            for region_id in range(1, num_features + 1):
                region_mask = (labeled == region_id)
                region_size = region_mask.sum()
                
                # Remove small regions
                if region_size < min_size:
                    # Replace with most common neighbor
                    neighbor_mask = binary_dilation(region_mask, self.struct) & ~region_mask
                    
                    if neighbor_mask.any():
                        neighbor_tiles = grid[neighbor_mask]
                        # Find most common neighbor type
                        counts = np.bincount(neighbor_tiles, minlength=NUM_TILES)
                        most_common = np.argmax(counts)
                        result[region_mask] = most_common
                    else:
                        # No neighbors (shouldn't happen), default to land
                        result[region_mask] = LAND
        
        return result

    # ========================================
    # ALGORITHM 2: Morphological Operations
    # ========================================
    
    def _morphological_smoothing(self, grid):
        """
        Smooth boundaries and remove small spots
        Scientific basis: Mathematical morphology (image processing)
        
        Operations:
        - Opening = erosion + dilation (removes small white spots)
        - Closing = dilation + erosion (fills small holes)
        """
        land_mask = (grid == LAND)
        water_mask = (grid == WATER)
        sand_mask = (grid == SAND)
        
        # Smooth each layer
        water_cleaned = binary_opening(water_mask, structure=self.struct, 
                                       iterations=self.morphology_iterations)
        land_cleaned = binary_opening(land_mask, structure=self.struct, 
                                      iterations=self.morphology_iterations)
        sand_cleaned = binary_closing(sand_mask, structure=self.struct, 
                                      iterations=1)  # Less aggressive on sand
        
        # Reconstruct map (priority: water > sand > land)
        result = np.zeros_like(grid)
        result[:] = LAND  # Default
        result[sand_cleaned] = SAND
        result[water_cleaned] = WATER
        
        return result

    # ========================================
    # ALGORITHM 3: Sand Belt Optimization
    # ========================================
    
    def _optimize_sand_placement(self, grid):
        """
        Place sand only at land-water boundaries (beaches)
        Remove sand from interior land or deep water
        Scientific basis: Boundary detection via dilation
        """
        result = grid.copy()
        
        land_mask = (grid == LAND)
        water_mask = (grid == WATER)
        
        # Find boundaries (where land and water are adjacent)
        land_boundary = binary_dilation(land_mask, structure=self.struct)
        water_boundary = binary_dilation(water_mask, structure=self.struct)
        
        # Transition zone = where they overlap
        transition_zone = land_boundary & water_boundary
        
        # Sand should only be in transition zone
        # Place sand on the land side of boundaries
        sand_zone = transition_zone & (grid == LAND)
        
        # Also keep existing sand if it's already in transition zone
        existing_sand_valid = (grid == SAND) & transition_zone
        
        # Clear all sand first
        result[result == SAND] = LAND
        
        # Place sand in valid zones
        result[sand_zone | existing_sand_valid] = SAND
        
        return result

    # ========================================
    # ALGORITHM 4: Water Ratio Adjustment
    # ========================================
    
    def _adjust_water_ratio(self, grid, n):
        """
        Adjust water amount to hit target ratio
        Scientific basis: Distance transform for natural boundary expansion
        """
        current_water = (grid == WATER).sum() / grid.size
        
        # Already good?
        if abs(current_water - self.target_water_ratio) < self.water_tolerance:
            return grid
        
        result = grid.copy()
        
        # Too much water? Convert water edges to land
        if current_water > self.target_water_ratio:
            water_mask = (grid == WATER)
            land_mask = (grid == LAND)
            
            # Distance from land (for each water pixel)
            dist_from_land = distance_transform_edt(~land_mask)
            
            # Get water coordinates and sort by distance (closest first)
            water_coords = np.argwhere(water_mask)
            water_distances = [(dist_from_land[y, x], y, x) for y, x in water_coords]
            water_distances.sort()
            
            # Convert closest water to land
            excess = current_water - self.target_water_ratio
            pixels_to_convert = int(excess * grid.size * 1.1)  # 10% extra for buffer
            
            for i in range(min(pixels_to_convert, len(water_distances))):
                _, y, x = water_distances[i]
                result[y, x] = LAND
        
        # Too little water? Convert land edges to water
        else:
            land_mask = (grid == LAND)
            water_mask = (grid == WATER)
            
            # Distance from water (for each land pixel)
            dist_from_water = distance_transform_edt(~water_mask)
            
            # Get land coordinates and sort by distance (closest first)
            land_coords = np.argwhere(land_mask)
            land_distances = [(dist_from_water[y, x], y, x) for y, x in land_coords]
            land_distances.sort()
            
            # Convert closest land to water
            deficit = self.target_water_ratio - current_water
            pixels_to_convert = int(deficit * grid.size * 1.1)
            
            for i in range(min(pixels_to_convert, len(land_distances))):
                _, y, x = land_distances[i]
                result[y, x] = WATER
        
        return result

    # ========================================
    # ORIGINAL LOGIC (Preserved)
    # ========================================
    
    @staticmethod
    def get_neighbors(r, c, n):
        return [(nr, nc) for nr in (r-1, r, r+1) for nc in (c-1, c, c+1)
                if 0 <= nr < n and 0 <= nc < n and not (nr == r and nc == c)]

    def _adjust_islands(self, grid, n):
        """Original island size adjustment (preserved for compatibility)"""
        labeled, _ = label(grid == LAND)
        sizes = np.bincount(labeled.flatten())[1:]
        
        if len(sizes) == 0:
            return
        
        largest_idx = np.argmax(sizes)
        largest_size = sizes[largest_idx]
        frac = largest_size / (n * n)
        
        # Remove smaller islands if main island is too big
        if frac > self.max_island_frac:
            mask = labeled != (largest_idx + 1)
            grid[mask & (grid == LAND)] = WATER
        
        elif frac < self.min_island_frac:
            # Expand largest island
            island_mask = labeled == (largest_idx + 1)
            target_size = int(self.min_island_frac * n * n)
            current_size = largest_size
            
            for _ in range(20):  # Max iterations
                if current_size >= target_size:
                    break
                
                # Find water adjacent to island
                candidates = []
                for r in range(n):
                    for c in range(n):
                        if island_mask[r, c]:
                            for nr, nc in self.get_neighbors(r, c, n):
                                if grid[nr, nc] == WATER:
                                    candidates.append((nr, nc))
                
                candidates = list(set(candidates))
                if not candidates:
                    break
                
                # Convert to land
                for r, c in candidates:
                    grid[r, c] = LAND
                
                island_mask = (grid == LAND)
                current_size = island_mask.sum()


# ========================================
# FACTORY FUNCTIONS
# ========================================

def create_conservative_polisher():
    """Safe, proven parameters"""
    return RuleBasedPolisherV2(
        min_component_size=5,
        morphology_iterations=2,
        target_water_ratio=0.35,
        water_tolerance=0.05,
        smoothing_sigma=1.0
    )

def create_aggressive_polisher():
    """Higher quality potential, more smoothing"""
    return RuleBasedPolisherV2(
        min_component_size=8,
        morphology_iterations=3,
        target_water_ratio=0.35,
        water_tolerance=0.03,
        smoothing_sigma=1.5
    )

def create_balanced_polisher():
    """Middle ground"""
    return RuleBasedPolisherV2(
        min_component_size=6,
        morphology_iterations=2,
        target_water_ratio=0.35,
        water_tolerance=0.04,
        smoothing_sigma=1.2
    )
