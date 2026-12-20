"""Specialist definitions. Importing the package registers the built-in specialists."""

from app.agents import builtin  # noqa: F401
from app.agents.registry import (
    SpecialistDefinition,
    UnknownSpecialistError,
    all_specialists,
    get_specialist,
    register_specialist,
    specialist_names,
)

__all__ = [
    "SpecialistDefinition",
    "UnknownSpecialistError",
    "all_specialists",
    "get_specialist",
    "register_specialist",
    "specialist_names",
]
