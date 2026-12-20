"""Registry of specialist definitions. The supervisor reads this registry at run time."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class UnknownSpecialistError(KeyError):
    pass


@dataclass(frozen=True)
class SpecialistDefinition:
    name: str
    description: str
    system_prompt: str
    tools: tuple[str, ...] = ()
    max_tool_rounds: int | None = None


_SPECIALISTS: dict[str, SpecialistDefinition] = {}


def register_specialist(definition: SpecialistDefinition) -> SpecialistDefinition:
    if not _NAME_RE.match(definition.name):
        raise ValueError("Specialist name must be lowercase letters, digits or underscores")
    if definition.name in _SPECIALISTS:
        raise ValueError(f"Specialist '{definition.name}' is already registered")
    _SPECIALISTS[definition.name] = definition
    return definition


def specialist_names() -> list[str]:
    return list(_SPECIALISTS)


def all_specialists() -> list[SpecialistDefinition]:
    return list(_SPECIALISTS.values())


def get_specialist(name: str) -> SpecialistDefinition:
    try:
        return _SPECIALISTS[name]
    except KeyError as exc:
        raise UnknownSpecialistError(name) from exc
