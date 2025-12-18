# rule_based_polish_enhanced.py
"""
ENHANCED rule-based polish with aggressive hole filling and noise removal
Specifically targets the "swiss cheese" problem
"""
import numpy as np
from scipy.ndimage import label, binary_dilation, binary_opening, binary_closing, generic_filter, distance_transform_edt

# Tile constants (avoid circular import from map_env)
LAND = 0
WATER = 1
SAND = 2
NUM_TILES = 3

class EnhancedRuleBasedPolisher:
    def __init__(self, 
                 max_hole_size: int = 25,
                 border_width: int = 1,
                 smooth_iterations: int = 1,
                 keep_top_n_islands: int = 5):
        """
        Enhanced polisher with aggressive hole filling
        
        Args:
            max_hole_size: Maximum size of water holes to fill (pixels)
            border_width: Width of sand border (1-2 recommended)
            smooth_iterations: How many smoothing passes (0-2)
            keep_top_n_islands: Keep only N largest land regions (0=keep all)
        """
        self.max_hole_size = max_hole_size
        self.border_width = border_width
        self.smooth_iterations = smooth_iterations
        self.keep_top_n_islands = keep_top_n_islands

    def apply(self, grid: np.ndarray) -> np.ndarray:
        """
        Complete polishing pipeline
        Order matters! Each step builds on previous
        """
        new_grid = grid.copy()
        
        # Step 1: Remove single-pixel noise (FAST & EFFECTIVE!)
        new_grid = self._remove_isolated_pixels(new_grid)
        
        # Step 2: Fill water holes (FIXES SWISS CHEESE!)
        new_grid = self._fill_water_holes(new_grid)
        
        # Step 3: Keep largest land regions (OPTIONAL)
        if self.keep_top_n_islands > 0:
            new_grid = self._keep_largest_land_regions(new_grid)
        
        # Step 4: Smooth boundaries (AESTHETIC)
        if self.smooth_iterations > 0:
            new_grid = self._smooth_boundaries(new_grid)
        
        # Step 5: CRITICAL - Remove any remaining sand before placing new sand
        # (Start fresh for accurate sand placement)
        new_grid[new_grid == SAND] = LAND
        
        # Step 6: Enforce complete sand borders (MUST BE LAST!)
        new_grid = self._enforce_sand_borders(new_grid)
        
        return new_grid

    # ========================================
    # ENHANCEMENT 1: Remove Isolated Pixels
    # ========================================
    def _remove_isolated_pixels(self, grid: np.ndarray) -> np.ndarray:
        """
        Remove single pixels that don't match neighbors
        Uses majority voting - EXTREMELY EFFECTIVE!
        """
        def majority_vote(window):
            """Return most common value in 3x3 window"""
            # Flatten window and find most common
            unique, counts = np.unique(window, return_counts=True)
            return unique[np.argmax(counts)]
        
        # Apply majority filter
        cleaned = generic_filter(grid, majority_vote, size=3, mode='constant', cval=WATER)
        
        return cleaned

    # ========================================
    # ENHANCEMENT 2: Fill Water Holes
    # ========================================
    def _fill_water_holes(self, grid: np.ndarray) -> np.ndarray:
        """
        Fill small water regions surrounded by land
        This FIXES the swiss cheese problem!
        """
        water_mask = (grid == WATER)
        labeled_water, num_regions = label(water_mask)
        
        filled_grid = grid.copy()
        
        for region_id in range(1, num_regions + 1):
            region_mask = (labeled_water == region_id)
            region_size = np.sum(region_mask)
            
            # Only process small regions
            if region_size < self.max_hole_size:
                # Check if surrounded by land
                dilated = binary_dilation(region_mask, iterations=2)
                surrounding = dilated & ~region_mask
                
                if np.sum(surrounding) > 0:
                    land_ratio = np.sum(surrounding & (grid == LAND)) / np.sum(surrounding)
                    
                    # If 60%+ surrounded by land, it's a hole → fill it!
                    if land_ratio > 0.6:
                        filled_grid[region_mask] = LAND
        
        return filled_grid

    # ========================================
    # ENHANCEMENT 3: Keep Largest Land Regions
    # ========================================
    def _keep_largest_land_regions(self, grid: np.ndarray) -> np.ndarray:
        """
        Keep only the N largest land regions, convert rest to water
        Ensures strong connectivity
        """
        land_mask = (grid == LAND) | (grid == SAND)  # Consider sand as land
        labeled, num_regions = label(land_mask)
        
        if num_regions <= self.keep_top_n_islands:
            return grid  # Already good!
        
        # Find sizes of each region
        region_sizes = []
        for region_id in range(1, num_regions + 1):
            size = np.sum(labeled == region_id)
            region_sizes.append((region_id, size))
        
        # Sort by size (largest first)
        region_sizes.sort(key=lambda x: x[1], reverse=True)
        
        # Keep top N
        keep_ids = set([r[0] for r in region_sizes[:self.keep_top_n_islands]])
        
        result = grid.copy()
        for region_id in range(1, num_regions + 1):
            if region_id not in keep_ids:
                region_mask = (labeled == region_id)
                result[region_mask] = WATER
        
        return result

    # ========================================
    # ENHANCEMENT 4: Smooth Boundaries
    # ========================================
    def _smooth_boundaries(self, grid: np.ndarray) -> np.ndarray:
        """
        Apply morphological operations to smooth coastlines
        Creates more organic-looking boundaries
        """
        result = grid.copy()
        
        # Smooth each terrain type
        for terrain_type in [LAND, WATER]:
            mask = (result == terrain_type)
            
            # Opening: removes small protrusions
            mask = binary_opening(mask, structure=np.ones((3,3)), iterations=self.smooth_iterations)
            
            # Closing: fills small gaps
            mask = binary_closing(mask, structure=np.ones((3,3)), iterations=self.smooth_iterations)
            
            result[mask] = terrain_type
        
        return result

    # ========================================
    # ENHANCEMENT 5: Enforce Complete Sand Borders
    # ========================================
    def _enforce_sand_borders(self, grid: np.ndarray) -> np.ndarray:
        """
        Place thin (1-pixel) sand borders between land and water
        ONLY converts LAND tiles to SAND (not water) for proper sand quality metrics
        """
        result = grid.copy()
        H, W = grid.shape
        
        # For each LAND tile, check if it should become sand
        for i in range(H):
            for j in range(W):
                # Only process LAND tiles (not water, not existing sand)
                if result[i, j] != LAND:
                    continue
                
                # Check 4-directional neighbors (not diagonal)
                has_water = False
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < H and 0 <= nj < W:
                        if grid[ni, nj] == WATER:
                            has_water = True
                            break
                
                # Convert land to sand if adjacent to water
                if has_water:
                    result[i, j] = SAND
        
        return result


# ========================================
# Convenience function for backward compatibility
# ========================================
def apply_enhanced_polish(grid: np.ndarray, 
                         max_hole_size: int = 25,
                         border_width: int = 1,
                         smooth_iterations: int = 1,
                         keep_top_n_islands: int = 5) -> np.ndarray:
    """
    Apply enhanced polishing with default parameters
    
    Args:
        grid: Input map (64x64 with LAND, WATER, SAND)
        max_hole_size: Max water hole size to fill (default: 25 pixels)
        border_width: Sand border width (default: 1 pixel)
        smooth_iterations: Smoothing passes (default: 1)
        keep_top_n_islands: Keep N largest islands (default: 5, 0=keep all)
    
    Returns:
        Polished map
    """
    polisher = EnhancedRuleBasedPolisher(
        max_hole_size=max_hole_size,
        border_width=border_width,
        smooth_iterations=smooth_iterations,
        keep_top_n_islands=keep_top_n_islands
    )
    return polisher.apply(grid)
