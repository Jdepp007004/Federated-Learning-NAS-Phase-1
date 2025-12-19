import torch
import torch.nn as nn
from models.blocks import MBConvBlock

class Supernet(nn.Module):
    def __init__(self, n_classes=10, input_size=32, width_mult=1.0):
        super(Supernet, self).__init__()
        
        # [kernel, expand_ratio, channels, stride]
        self.cfgs = [
            [3, 1, 16, 1], # Block 0
            [3, 4, 24, 2], # Block 1 (Stride 2 - Essential)
            [3, 3, 24, 1], # Block 2 (Stride 1 - Skippable?)
            [5, 3, 40, 2], # Block 3 (Stride 2 - Essential)
            [5, 3, 40, 1], # Block 4 (Skippable?)
            [7, 6, 80, 2], # Block 5 (Stride 2 - Essential)
            [7, 6, 80, 1], # Block 6 (Skippable?)
            [3, 6, 112, 1],# Block 7 (Skippable?)
            [3, 6, 160, 2],# Block 8 (Stride 2 - Essential)
            [3, 6, 160, 1],# Block 9 (Skippable?)
        ]
        
        # Initialize configuration: All blocks active (True)
        self.active_config = [True] * len(self.cfgs)

        input_channel = int(32 * width_mult)
        self.first_conv = nn.Sequential(
            nn.Conv2d(3, input_channel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True)
        )
        
        self.blocks = nn.ModuleList([])
        for k, t, c, s in self.cfgs:
            output_channel = int(c * width_mult)
            self.blocks.append(MBConvBlock(input_channel, output_channel, k, s, t))
            input_channel = output_channel

        self.last_channel = int(1280 * width_mult)
        self.conv_last = nn.Sequential(
            nn.Conv2d(input_channel, self.last_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.last_channel),
            nn.ReLU6(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.last_channel, n_classes)

    def set_active_config(self, config_list):
        """
        config_list: list of booleans, e.g. [True, True, False, ...]
        Only allows skipping if stride=1 and cin=cout.
        """
        if len(config_list) != len(self.cfgs):
            raise ValueError("Config length must match number of blocks")
        self.active_config = config_list

    def forward(self, x):
        x = self.first_conv(x)
        
        for i, block in enumerate(self.blocks):
            # Check if we should run this block
            is_active = self.active_config[i]
            
            # Check physical constraints (Cannot skip if dimensions change)
            # We must run it if stride != 1 or in_channels != out_channels
            must_run = block.stride != 1 or block.in_channels != block.out_channels
            
            if is_active or must_run:
                x = block(x)
            else:
                # Skip this block (Identity connection)
                pass
            
        x = self.conv_last(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x