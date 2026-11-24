"""chibi-tts: a small Japanese speech synthesizer. ``load`` and ``speak`` are those of ``chibi_tts.infer``."""
import importlib

__all__ = ["load", "speak"]


def __getattr__(name):
    # Loaded when first used, so that the Modal image of the teacher, which has no PyTorch, can import the package.
    if name in __all__:
        return getattr(importlib.import_module(".infer", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
