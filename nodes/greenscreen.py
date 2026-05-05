from __future__ import annotations

import logging
import time

import numpy as np
import torch
from comfy.utils import ProgressBar

logger = logging.getLogger("CorridorKey")


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055,
    )


class CorridorKeyGreenscreen:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ck_model": ("CK_MODEL",),
                "image": ("IMAGE",),
                "alpha_hint": ("MASK",),
            },
            "optional": {
                "despill_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                    "tooltip": "Strength of green spill removal. 0 = no despill.",
                }),
                "refiner_scale": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Multiplier for the CNN refiner. 1.0 = default, 0.0 = disable refiner.",
                }),
                "auto_despeckle": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Remove small disconnected alpha islands (tracking markers, noise).",
                }),
                "despeckle_size": ("INT", {
                    "default": 400, "min": 0, "max": 10000, "step": 50,
                    "tooltip": "Minimum pixel area to keep when despeckling.",
                }),
                "input_is_linear": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Set True if your input image is in linear color space (e.g. from EXR loader).",
                }),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("alpha", "foreground", "processed_rgba", "comp_preview")
    FUNCTION = "key"
    CATEGORY = "CorridorKey"
    DESCRIPTION = (
        "Neural network greenscreen keying. Produces a clean alpha matte, "
        "despilled sRGB foreground, straight sRGB RGBA, and a "
        "checkerboard composite preview."
    )

    def key(
        self,
        ck_model,
        image: torch.Tensor,
        alpha_hint: torch.Tensor,
        despill_strength: float = 1.0,
        refiner_scale: float = 1.0,
        auto_despeckle: bool = True,
        despeckle_size: int = 400,
        input_is_linear: bool = False,
    ):
        batch_size = image.shape[0]
        h, w = image.shape[1], image.shape[2]

        logger.info(
            "CorridorKey: keying %d frame%s at %dx%d | despill=%.1f refiner=%.2f despeckle=%s(%d)",
            batch_size, "s" if batch_size > 1 else "", w, h,
            despill_strength, refiner_scale, auto_despeckle, despeckle_size,
        )

        alphas = []
        fgs = []
        processed_list = []
        comps = []

        # Ensure float32 — ComfyUI may pass BFloat16 tensors which numpy can't handle
        image = image.float()
        alpha_hint = alpha_hint.float()

        pbar = ProgressBar(batch_size)
        batch_start = time.perf_counter()

        for i in range(batch_size):
            frame_start = time.perf_counter()

            # Convert ComfyUI IMAGE [B,H,W,C] -> numpy [H,W,C] float32
            img_np = image[i].cpu().numpy()

            # Convert ComfyUI MASK [B,H,W] -> numpy [H,W] float32
            if alpha_hint.dim() == 3:
                mask_np = alpha_hint[min(i, alpha_hint.shape[0] - 1)].cpu().numpy()
            else:
                # Single mask without batch dim
                mask_np = alpha_hint.cpu().numpy()

            result = ck_model.process_frame(
                image=img_np,
                mask_linear=mask_np,
                refiner_scale=refiner_scale,
                input_is_linear=input_is_linear,
                despill_strength=despill_strength,
                auto_despeckle=auto_despeckle,
                despeckle_size=despeckle_size,
            )

            # alpha: [H,W,1] linear float -> MASK [H,W]
            alpha_out = result["alpha"]
            if alpha_out.ndim == 3:
                alpha_out = alpha_out[:, :, 0]
            alphas.append(torch.from_numpy(alpha_out))

            # Derive clean despilled foreground from processed RGBA:
            # processed is [H,W,4] linear premultiplied — un-premultiply, then
            # convert to sRGB to get a foreground that looks like comp_preview
            # but without any background baked in.
            processed_raw = result["processed"]  # [H,W,4] linear premul
            proc_alpha = processed_raw[:, :, 3:4]
            proc_rgb = processed_raw[:, :, :3]
            safe_alpha = np.maximum(proc_alpha, 1e-7)
            straight_lin = proc_rgb / safe_alpha
            straight_srgb = _linear_to_srgb(np.clip(straight_lin, 0.0, 1.0))
            fgs.append(torch.from_numpy(np.clip(straight_srgb, 0.0, 1.0).astype(np.float32)))

            # processed RGBA: convert to sRGB straight for usable output
            proc_srgb = np.concatenate([straight_srgb, proc_alpha], axis=2)
            processed_list.append(torch.from_numpy(np.clip(proc_srgb, 0.0, 1.0).astype(np.float32)))

            # comp: [H,W,3] sRGB checkerboard composite -> IMAGE [H,W,C]
            comps.append(torch.from_numpy(result["comp"]))

            frame_time = time.perf_counter() - frame_start
            elapsed = time.perf_counter() - batch_start
            avg_per_frame = elapsed / (i + 1)
            remaining = avg_per_frame * (batch_size - i - 1)

            logger.info(
                "CorridorKey: frame %d/%d done in %.2fs (avg %.2fs/frame, ~%.0fs remaining)",
                i + 1, batch_size, frame_time, avg_per_frame, remaining,
            )
            pbar.update(1)

        total_time = time.perf_counter() - batch_start
        logger.info(
            "CorridorKey: finished %d frame%s in %.1fs (%.2fs avg/frame)",
            batch_size, "s" if batch_size > 1 else "", total_time, total_time / batch_size,
        )

        # Stack into batched tensors
        alpha_batch = torch.stack(alphas, dim=0).float()       # [B, H, W]
        fg_batch = torch.stack(fgs, dim=0).float()             # [B, H, W, 3]
        processed_batch = torch.stack(processed_list, dim=0).float()  # [B, H, W, 4]
        comp_batch = torch.stack(comps, dim=0).float()         # [B, H, W, 3]

        # Clamp to valid range
        alpha_batch = torch.clamp(alpha_batch, 0.0, 1.0)
        fg_batch = torch.clamp(fg_batch, 0.0, 1.0)
        processed_batch = torch.clamp(processed_batch, 0.0, 1.0)
        comp_batch = torch.clamp(comp_batch, 0.0, 1.0)

        return (alpha_batch, fg_batch, processed_batch, comp_batch)
