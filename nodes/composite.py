from __future__ import annotations

import numpy as np
import torch


class CorridorKeyComposite:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "foreground": ("IMAGE",),
                "alpha": ("MASK",),
                "background": ("IMAGE",),
            },
            "optional": {
                "fg_is_linear": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Set True if the foreground is already in linear color space.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("composite",)
    FUNCTION = "composite"
    CATEGORY = "CorridorKey"
    DESCRIPTION = (
        "Composite a keyed foreground over a background with proper "
        "linear-space blending and sRGB output."
    )

    def composite(
        self,
        foreground: torch.Tensor,
        alpha: torch.Tensor,
        background: torch.Tensor,
        fg_is_linear: bool = False,
    ):
        from CorridorKeyModule.core import color_utils as cu

        batch_size = foreground.shape[0]
        results = []

        for i in range(batch_size):
            fg_np = foreground[i].cpu().numpy().astype(np.float32)
            bg_np = background[min(i, background.shape[0] - 1)].cpu().numpy().astype(np.float32)

            # Alpha: [B,H,W] -> [H,W,1]
            a_np = alpha[min(i, alpha.shape[0] - 1)].cpu().numpy().astype(np.float32)
            if a_np.ndim == 2:
                a_np = a_np[:, :, np.newaxis]

            # Resize background to match foreground if needed
            if bg_np.shape[:2] != fg_np.shape[:2]:
                import cv2
                bg_np = cv2.resize(bg_np, (fg_np.shape[1], fg_np.shape[0]), interpolation=cv2.INTER_LANCZOS4)

            # Convert everything to linear for compositing
            fg_lin = fg_np if fg_is_linear else cu.srgb_to_linear(fg_np)
            bg_lin = cu.srgb_to_linear(bg_np)

            # Straight-over composite in linear space
            comp_lin = cu.composite_straight(fg_lin, bg_lin, a_np)

            # Back to sRGB for ComfyUI display
            comp_srgb = cu.linear_to_srgb(comp_lin)
            comp_srgb = np.clip(comp_srgb, 0.0, 1.0)

            results.append(torch.from_numpy(comp_srgb))

        return (torch.stack(results, dim=0).float(),)
