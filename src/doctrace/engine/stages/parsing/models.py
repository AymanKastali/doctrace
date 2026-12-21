from doctrace.engine.frozen_model import FrozenModel


class ParseInput(FrozenModel):
    """The uploaded PDF as bytes: the stage makes no file-system assumptions."""

    pdf: bytes
    filename: str
