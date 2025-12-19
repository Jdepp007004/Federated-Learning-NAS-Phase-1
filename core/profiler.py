import numpy as np

class ResourceProfiler:
    def __init__(self):
        # Define approximate FLOPs limits for each tier (simulated)
        # These numbers are relative to our specific small model
        self.TIERS = {
            "High":      {"max_flops": 40e6}, # 40 MFLOPs
            "Medium":    {"max_flops": 30e6},
            "Low":       {"max_flops": 20e6},
            "Ultra-low": {"max_flops": 12e6}  # Very restrictive
        }

    def estimate_flops(self, model, config):
        """
        Calculates FLOPs for a specific boolean configuration.
        """
        total_flops = 0
        
        # 1. First Conv FLOPs (Always runs)
        # 3 input channels, 32 output, 32x32 image, 3x3 kernel
        # Formula: H * W * Cin * Cout * K * K
        total_flops += 32 * 32 * 3 * 32 * 3 * 3
        
        input_h, input_w = 32, 32
        
        for i, block in enumerate(model.blocks):
            # Determine if block is running
            must_run = block.stride != 1 or block.in_channels != block.out_channels
            is_active = config[i] or must_run
            
            if is_active:
                # Calculate Block FLOPs
                # A) Pointwise Expansion
                expand_c = int(block.in_channels * block.expand_ratio)
                total_flops += input_h * input_w * block.in_channels * expand_c
                
                # B) Depthwise Conv
                out_h = input_h // block.stride
                out_w = input_w // block.stride
                total_flops += out_h * out_w * expand_c * 9 # 3x3 kernel
                
                # C) Pointwise Projection
                total_flops += out_h * out_w * expand_c * block.out_channels
                
                # Update dims for next block
                input_h, input_w = out_h, out_w
            else:
                # If skipped, dimensions stay same (identity)
                pass
                
        # Final layers (simplified)
        total_flops += 20000 
        
        return total_flops

    def check_constraint(self, flops, tier_name):
        limit = self.TIERS[tier_name]["max_flops"]
        return flops <= limit