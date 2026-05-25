# Copyright (c) OpenMMLab. All rights reserved.
"""RGB-D Backbone Adapter for Early-Fusion.

This module provides utilities to adapt a standard 3-channel image backbone
(e.g., SwinTransformer pretrained on ImageNet) to accept 4-channel RGB-D
inputs, where the 4th channel is a projected sparse depth map.

The key challenge is loading pretrained weights when the first conv layer
in_channel changes from 3 to 4. The typical strategy:
    - Retain pretrained weights for the first 3 (RGB) channels.
    - Initialize the 4th (Depth) channel weights to zero (or Kaiming init).
"""

from typing import Optional

import torch
import torch.nn as nn

from mmengine.model import BaseModule
from mmengine.registry import MODELS
from mmengine.logging import print_log


@MODELS.register_module()
class RGBDBackboneWrapper(BaseModule):
    """Wrapper that adapts a 3-channel image backbone to 4-channel RGB-D input.

    The wrapper builds the inner backbone from config, then modifies its first
    convolutional layer (typically a PatchEmbed.proj Conv2d) to accept 4
    channels instead of 3. When loading pretrained weights, RGB channel weights
    are retained from the checkpoint while the depth channel is initialized
    separately.

    Args:
        img_backbone (dict): Config dict for the inner image backbone
            (e.g., SwinTransformer). The wrapper will automatically set
            ``init_cfg=None`` on the inner backbone to prevent it from
            loading weights prematurely.
        depth_init (str): Initialization strategy for the 4th (depth)
            channel weights. Options:
            - ``'zero'``: Initialize with zeros.
            - ``'kaiming'``: Kaiming normal init.
            Defaults to ``'zero'``.
    """

    _first_conv_found: bool = False

    def __init__(self,
                 img_backbone: dict,
                 depth_init: str = 'zero',
                 init_cfg: Optional[dict] = None):
        # Prevent the inner backbone from loading its own pretrained weights,
        # because we will handle weight loading manually after resolving the
        # 4-channel adaptation.
        inner_cfg = img_backbone.copy()
        inner_cfg['init_cfg'] = None

        super().__init__(init_cfg=init_cfg)

        self.depth_init = depth_init
        self.backbone = MODELS.build(inner_cfg)
        # The first conv layer to patch after weight loading
        self._first_conv_ref: Optional[nn.Conv2d] = None

        # ---- Locate the first convolutional layer ----
        # For SwinTransformer: backbone.patch_embed.proj (Conv2d)
        # For ResNet: backbone.conv1 (Conv2d)
        # Generic fallback: iterate over named_children
        self._locate_first_conv()

        if self._first_conv_ref is None:
            print_log(
                'RGBDBackboneWrapper: could not auto-detect the first '
                'Conv2d layer. The backbone input channels will NOT be '
                'modified. Please override _locate_first_conv or ensure '
                'the backbone config sets in_channels correctly.',
                logger='current',
                level='WARNING')
        else:
            # Physically replace the Conv2d with a 4-channel version
            self._replace_first_conv()

    def _locate_first_conv(self):
        """Auto-detect the first Conv2d layer in the backbone.

        Override this in subclasses if your backbone uses a non-standard name.
        """
        backbone = self.backbone
        # Try SwinTransformer pattern
        if hasattr(backbone, 'patch_embed') and hasattr(
                backbone.patch_embed, 'proj'):
            conv = backbone.patch_embed.proj
            if isinstance(conv, nn.Conv2d):
                self._first_conv_ref = conv
                self._first_conv_found = True
                return

        # Try ResNet / common pattern
        if hasattr(backbone, 'conv1') and isinstance(backbone.conv1,
                                                      nn.Conv2d):
            self._first_conv_ref = backbone.conv1
            self._first_conv_found = True
            return

        # Generic iterative search (only looks at direct children)
        for name, module in backbone.named_children():
            if isinstance(module, nn.Conv2d):
                self._first_conv_ref = module
                self._first_conv_found = True
                return
            # Check one level deeper for common container modules
            for sub_name, sub_module in module.named_children():
                if isinstance(sub_module, nn.Conv2d):
                    self._first_conv_ref = sub_module
                    self._first_conv_found = True
                    return

    def _replace_first_conv(self):
        """Replace the first Conv2d with a new one that has 4 input channels.

        The original 3-channel weights will be filled later in
        ``init_weights``.
        """
        old_conv = self._first_conv_ref
        new_conv = nn.Conv2d(
            in_channels=4,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=old_conv.bias is not None,
            padding_mode=old_conv.padding_mode,
            device=old_conv.weight.device,
            dtype=old_conv.weight.dtype,
        )
        # Initialize the new conv with zeros first (RGB will be copied,
        # depth will be re-initialized)
        nn.init.zeros_(new_conv.weight)
        if new_conv.bias is not None:
            nn.init.zeros_(new_conv.bias)

        # Replace the conv in the parent module
        parent = self._find_parent_module(self.backbone, old_conv)
        if parent is not None:
            # Find the attribute name in the parent that references old_conv
            for attr_name, attr_value in list(parent.named_children()):
                if attr_value is old_conv:
                    setattr(parent, attr_name, new_conv)
                    break
            else:
                # For deeper paths (e.g., backbone.patch_embed.proj)
                # we need to set on the grandparent
                grandparent = self._find_parent_module(self.backbone, parent)
                if grandparent is not None:
                    for attr_name, attr_value in list(
                            grandparent.named_children()):
                        if attr_value is parent:
                            setattr(parent,
                                    self._find_attr_name(parent, old_conv),
                                    new_conv)
                            break
                else:
                    # Direct attribute assignment on backbone itself
                    for attr_name, attr_value in list(
                            self.backbone.named_children()):
                        if attr_value is parent:
                            setattr(parent,
                                    self._find_attr_name(parent, old_conv),
                                    new_conv)
                            break

        self._first_conv_ref = new_conv

    @staticmethod
    def _find_parent_module(root, target):
        """Find the immediate parent module that contains `target` as a direct
        child attribute."""
        for name, module in root.named_modules():
            for child_name, child in module.named_children():
                if child is target:
                    return module
        return None

    @staticmethod
    def _find_attr_name(parent, target):
        for attr_name, attr_value in list(parent.named_children()):
            if attr_value is target:
                return attr_name
        return None

    def load_pretrained(self):
        """Load pretrained weights and adapt the first conv layer.

        This method is called during ``init_weights``. It loads the
        checkpoint into the backbone (which now has a 4-channel first conv),
        copies the RGB weights from the checkpoint, and initializes the
        depth channel separately.
        """
        if self.init_cfg is None:
            return
        if 'checkpoint' not in self.init_cfg:
            return

        checkpoint_path = self.init_cfg['checkpoint']
        print_log(
            f'RGBDBackboneWrapper: loading checkpoint from {checkpoint_path}',
            logger='current',
            level='INFO')

        # Load checkpoint weights (3-channel)
        checkpoint = torch.load(checkpoint_path, map_location='cpu',
                                weights_only=False)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint

        # The first conv key in state_dict (typically
        # 'patch_embed.proj.weight' or 'backbone.patch_embed.proj.weight')
        # We need to locate it in state_dict
        conv_weight_key = None
        conv_bias_key = None
        for key in state_dict.keys():
            if key.endswith('proj.weight') or key.endswith('conv1.weight'):
                conv_weight_key = key
            if key.endswith('proj.bias') or key.endswith('conv1.bias'):
                conv_bias_key = key

        if conv_weight_key is not None and conv_weight_key in state_dict:
            pretrained_conv_weight = state_dict[conv_weight_key]
            # pretrained_conv_weight shape: (out_channels, 3, k, k)
            with torch.no_grad():
                # Copy RGB channels (first 3)
                self._first_conv_ref.weight[:, :3, :, :].copy_(
                    pretrained_conv_weight)
                # Initialize depth channel (4th channel)
                if self.depth_init == 'zero':
                    nn.init.zeros_(self._first_conv_ref.weight[:, 3:4, :, :])
                elif self.depth_init == 'kaiming':
                    nn.init.kaiming_normal_(
                        self._first_conv_ref.weight[:, 3:4, :, :],
                        mode='fan_in',
                        nonlinearity='relu')
        else:
            print_log(
                'RGBDBackboneWrapper: could not find first conv weight in '
                'checkpoint. The first layer will use random '
                'initialization.',
                logger='current',
                level='WARNING')

        # Load the remaining weights (excluding the first conv)
        # We need to filter out the first conv weight and bias from state_dict
        keys_to_remove = [k for k in [conv_weight_key, conv_bias_key]
                          if k is not None]
        filtered_state_dict = {
            k: v
            for k, v in state_dict.items() if k not in keys_to_remove
        }

        # Try loading: the keys may have 'backbone.' prefix
        # First try direct load
        missing, unexpected = self.backbone.load_state_dict(
            filtered_state_dict, strict=False)
        if len(missing) == len(filtered_state_dict):
            # Keys may have 'backbone.' prefix in the checkpoint (e.g., from
            # mmdet pretrained). Try removing the 'backbone.' prefix.
            filtered_state_dict_no_prefix = {}
            prefix = 'backbone.'
            for k, v in filtered_state_dict.items():
                if k.startswith(prefix):
                    filtered_state_dict_no_prefix[k[len(prefix):]] = v
                else:
                    filtered_state_dict_no_prefix[k] = v
            missing, unexpected = self.backbone.load_state_dict(
                filtered_state_dict_no_prefix, strict=False)

        print_log(
            f'RGBDBackboneWrapper: loaded pretrained weights. '
            f'Missing keys: {len(missing)}, Unexpected keys: '
            f'{len(unexpected)}',
            logger='current',
            level='INFO')

    def init_weights(self):
        """Initialize weights.

        First loads pretrained weights (if configured) with RGB-D channel
        adaptation, then calls the backbone's own init_weights for any
        remaining layers.
        """
        self.load_pretrained()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the adapted backbone.

        Args:
            x (torch.Tensor): Input tensor of shape (B, 4, H, W).

        Returns:
            torch.Tensor or tuple: Output feature maps from the backbone.
        """
        return self.backbone(x)

    def train(self, mode: bool = True):
        """Set training mode."""
        super().train(mode)
        self.backbone.train(mode)
        return self