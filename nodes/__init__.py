from .load_model import LoadCorridorKeyModel
from .greenscreen import CorridorKeyGreenscreen
from .composite import CorridorKeyComposite
from .chroma_prepass import ChromaKeyPrepass

NODE_CLASS_MAPPINGS = {
    "LoadCorridorKeyModel": LoadCorridorKeyModel,
    "CorridorKeyGreenscreen": CorridorKeyGreenscreen,
    "CorridorKeyComposite": CorridorKeyComposite,
    "ChromaKeyPrepass": ChromaKeyPrepass,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadCorridorKeyModel": "Load CorridorKey Model",
    "CorridorKeyGreenscreen": "CorridorKey Greenscreen",
    "CorridorKeyComposite": "CorridorKey Composite",
    "ChromaKeyPrepass": "Chroma Key Prepass",
}
