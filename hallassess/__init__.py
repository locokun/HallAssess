"""HallAssess multi-agent system for microscopy restoration assessment."""
__version__ = "1.0.0"


def __getattr__(name):
    if name == "HallAssess":
        from .api import HallAssess
        return HallAssess
    raise AttributeError(name)
