"""Selectable numerical engines. Importing this namespace never initializes a GPU or a JIT."""
from .runtime import (
    EngineUnavailable, acceleration_log, available_engines, configure, get_config, use_engine,
)
from .kernels import matmul

__all__ = ["EngineUnavailable", "acceleration_log", "available_engines", "configure",
           "get_config", "use_engine", "matmul"]
