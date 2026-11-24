"""Enzyme kinetics prediction. Heavy model dependencies load only when needed."""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "Enz2Prop":
        from .models.shared_first import Enz2Prop

        return Enz2Prop
    if name == "Predictor":
        from .inference import Predictor

        return Predictor
    raise AttributeError(name)
