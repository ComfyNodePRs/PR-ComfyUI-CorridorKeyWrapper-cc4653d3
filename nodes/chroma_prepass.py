from __future__ import annotations

import logging
import time

import numpy as np
import torch
from comfy.utils import ProgressBar

logger = logging.getLogger("CorridorKey")


class ChromaKeyPrepass:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "screen_color": (["green", "blue"], {"default": "green"}),
                "threshold": ("FLOAT", {
                    "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much the screen channel must exceed the others to be considered background. Lower = more aggressive keying.",
                }),
                "softness": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 0.5, "step": 0.01,
                    "tooltip": "Width of the soft falloff between foreground and background. 0 = hard edge.",
                }),
                "erode": ("INT", {
                    "default": 2, "min": 0, "max": 50, "step": 1,
                    "tooltip": "Shrink the foreground mask by this many pixels. Helps CorridorKey by pulling the hint away from edges.",
                }),
                "blur": ("INT", {
                    "default": 5, "min": 0, "max": 50, "step": 1,
                    "tooltip": "Gaussian blur radius on the final mask. Makes the hint coarser, which CorridorKey handles well.",
                }),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("alpha_hint",)
    FUNCTION = "generate"
    CATEGORY = "CorridorKey"
    DESCRIPTION = (
        "Fast chroma key pre-pass that generates a coarse alpha hint from "
        "green/blue screen footage. Designed as input to CorridorKey Greenscreen — "
        "does not need to be precise."
    )

    def generate(
        self,
        image: torch.Tensor,
        screen_color: str = "green",
        threshold: float = 0.3,
        softness: float = 0.1,
        erode: int = 2,
        blur: int = 5,
    ):
        import cv2

        batch_size = image.shape[0]
        logger.info(
            "ChromaPrepass: %d frame%s | screen=%s threshold=%.2f softness=%.2f erode=%d blur=%d",
            batch_size, "s" if batch_size > 1 else "",
            screen_color, threshold, softness, erode, blur,
        )

        image = image.float()
        pbar = ProgressBar(batch_size)
        start_time = time.perf_counter()
        masks = []

        for i in range(batch_size):
            img = image[i].cpu().numpy()  # [H, W, 3] float32 0-1
            r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

            # Difference key: how much does the screen channel exceed the others?
            if screen_color == "green":
                diff = g - np.maximum(r, b)
            else:
                diff = b - np.maximum(r, g)

            # Soft threshold: background where diff > threshold
            if softness > 0.001:
                # Smooth ramp from 1 (foreground) to 0 (background)
                alpha = 1.0 - np.clip((diff - threshold + softness) / (2.0 * softness), 0.0, 1.0)
            else:
                alpha = np.where(diff > threshold, 0.0, 1.0).astype(np.float32)

            alpha = alpha.astype(np.float32)

            # Erode to pull mask away from edges
            if erode > 0:
                kernel_size = erode * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                alpha = cv2.erode(alpha, kernel)

            # Blur for coarseness
            if blur > 0:
                blur_size = blur * 2 + 1
                alpha = cv2.GaussianBlur(alpha, (blur_size, blur_size), 0)

            alpha = np.clip(alpha, 0.0, 1.0)
            masks.append(torch.from_numpy(alpha))

            pbar.update(1)

        elapsed = time.perf_counter() - start_time
        logger.info(
            "ChromaPrepass: finished %d frame%s in %.2fs",
            batch_size, "s" if batch_size > 1 else "", elapsed,
        )

        mask_batch = torch.stack(masks, dim=0).float()  # [B, H, W]
        return (mask_batch,)
