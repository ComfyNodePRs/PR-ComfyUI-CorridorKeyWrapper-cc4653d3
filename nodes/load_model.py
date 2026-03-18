from __future__ import annotations

import glob
import logging
import os

import torch
import comfy.model_management
import folder_paths

logger = logging.getLogger(__name__)

# Register a "corridorkey" model folder so users can place checkpoints in
# ComfyUI/models/corridorkey/  (created automatically if missing).
_CK_MODEL_DIR = os.path.join(folder_paths.models_dir, "corridorkey")
os.makedirs(_CK_MODEL_DIR, exist_ok=True)
folder_paths.folder_names_and_paths["corridorkey"] = (
    [_CK_MODEL_DIR],
    folder_paths.supported_pt_extensions,
)


_HF_REPO_ID = "nikopueringer/CorridorKey_v1.0"
_HF_FILENAME = "CorridorKey_v1.0.pth"
_LOCAL_FILENAME = "CorridorKey.pth"


def _download_checkpoint() -> str:
    """Download the CorridorKey checkpoint from HuggingFace Hub."""
    from huggingface_hub import hf_hub_download

    logger.info("Downloading CorridorKey model from %s ...", _HF_REPO_ID)
    downloaded = hf_hub_download(
        repo_id=_HF_REPO_ID,
        filename=_HF_FILENAME,
        local_dir=_CK_MODEL_DIR,
    )
    # Rename to the canonical local name
    dest = os.path.join(_CK_MODEL_DIR, _LOCAL_FILENAME)
    if downloaded != dest:
        os.replace(downloaded, dest)
    logger.info("CorridorKey model saved to %s", dest)
    return dest


def _find_checkpoint() -> str:
    """Find or auto-download the CorridorKey checkpoint.

    Lookup order:
      1. ComfyUI/models/corridorkey/*.pth  (recommended)
      2. <pip package>/CorridorKeyModule/checkpoints/*.pth  (fallback)
      3. Auto-download from HuggingFace Hub
    """
    # 1. ComfyUI models directory
    candidates = glob.glob(os.path.join(_CK_MODEL_DIR, "*.pth"))
    if candidates:
        return candidates[0]

    # 2. Inside the pip-installed package
    try:
        import CorridorKeyModule
        pkg_ckpt_dir = os.path.join(os.path.dirname(CorridorKeyModule.__file__), "checkpoints")
        candidates = glob.glob(os.path.join(pkg_ckpt_dir, "*.pth"))
        if candidates:
            return candidates[0]
    except ImportError:
        pass

    # 3. Auto-download
    return _download_checkpoint()


class LoadCorridorKeyModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "precision": (["auto", "fp16", "fp32"], {"default": "auto"}),
                "use_refiner": ("BOOLEAN", {"default": True}),
                "mixed_precision": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("CK_MODEL",)
    RETURN_NAMES = ("ck_model",)
    FUNCTION = "load_model"
    CATEGORY = "CorridorKey"
    DESCRIPTION = "Load the CorridorKey GreenFormer neural network model for greenscreen keying."

    def load_model(self, precision="auto", use_refiner=True, mixed_precision=True):
        try:
            from CorridorKeyModule import CorridorKeyEngine
        except ImportError:
            import subprocess, sys
            logger.info("CorridorKeyModule not found — installing …")
            pkg_dir = os.path.dirname(os.path.dirname(__file__))
            subprocess.check_call([sys.executable, "-m", "pip", "install",
                                   "--no-deps", "corridorkey @ git+https://github.com/nikopueringer/CorridorKey.git"])
            subprocess.check_call([sys.executable, "-m", "pip", "install",
                                   "-r", os.path.join(pkg_dir, "requirements.txt")])
            from CorridorKeyModule import CorridorKeyEngine

        checkpoint_path = _find_checkpoint()

        device = comfy.model_management.get_torch_device()

        # Model weights are always stored as fp32 — the engine's mixed_precision
        # autocast handles fp16 inference automatically for speed.
        # BFloat16 weights cause issues with numpy conversion downstream.
        if precision == "fp16":
            model_precision = torch.float16
        else:
            model_precision = torch.float32

        logger.info("Loading CorridorKey on %s with %s precision", device, model_precision)

        engine = CorridorKeyEngine(
            checkpoint_path=checkpoint_path,
            device=str(device),
            img_size=2048,
            use_refiner=use_refiner,
            mixed_precision=mixed_precision,
            model_precision=model_precision,
        )

        return (engine,)
