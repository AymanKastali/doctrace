"""The base of every engine model: stage inputs and outputs are values, never changed in place."""

from pydantic import BaseModel, ConfigDict


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)
