"""ComfyUI-CorridorKey: Neural network greenscreen keying nodes for ComfyUI."""

import os

# OpenEXR support must be enabled before any OpenCV import
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
