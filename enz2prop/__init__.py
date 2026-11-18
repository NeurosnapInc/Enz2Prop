"""Enzyme kinetics prediction. Heavy model dependencies load only when needed."""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "Predictor":
        from .inference import Predictor

        return Predictor
    raise AttributeError(name)
