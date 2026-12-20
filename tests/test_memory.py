"""ChromaDB memory read/write, user scope and task scope isolation."""

from __future__ import annotations

import hashlib
import math
import re

import chromadb
import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.memory import MemoryStore


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Offline bag-of-words embedding so the test does not download a model."""

    def __init__(self, dim: int = 96) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for text in input:
            vector = [0.0] * self.dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    @staticmethod
    def name() -> str:
        return "test-hashing"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(int(config.get("dim", 96)))

    def default_space(self) -> str:
        return "cosine"


@pytest.fixture
def store():
    client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    return MemoryStore(
        client,
        "test_memory",
        embedding_function=HashingEmbeddingFunction(128),
    )


def test_memory_write_read_and_user_scope(store):
    refund_id = store.remember(
        text="Task: refund policy\nFinal answer: Annual plans can be refunded within 14 days.",
        user_id="alice",
        scope="user",
        scope_id="alice",
        run_id="run-refund",
    )
    store.remember(
        text="Task: billing\nFinal answer: Monthly invoices are sent on the first day.",
        user_id="alice",
        scope="user",
        scope_id="alice",
        run_id="run-invoice",
    )
    store.remember(
        text="Task: refund policy\nFinal answer: Annual plans can be refunded within 30 days.",
        user_id="bob",
        scope="user",
        scope_id="bob",
        run_id="run-bob",
    )

    results = store.retrieve(
        query="What is the refund window for annual plans?",
        user_id="alice",
        scope="user",
        scope_id="alice",
        k=2,
    )
    assert results
    assert results[0].id == refund_id
    assert "within 14 days" in results[0].text
    assert results[0].metadata["run_id"] == "run-refund"
    assert all(item.metadata["user_id"] == "alice" for item in results)
    assert all(item.metadata["scope"] == "user" for item in results)

    # Re-writing the same run updates the deterministic memory id instead of duplicating it.
    store.remember(
        text="Task: refund policy\nFinal answer: Annual plans can be refunded within 14 days, no questions asked.",
        user_id="alice",
        scope="user",
        scope_id="alice",
        run_id="run-refund",
    )
    updated = store.retrieve(
        query="refund annual plans",
        user_id="alice",
        scope="user",
        scope_id="alice",
        k=3,
    )
    assert len(updated) == 2
    assert any("no questions asked" in item.text for item in updated)


def test_memory_task_scope_is_isolated(store):
    project_id = store.remember(
        text="Task: launch plan\nFinal answer: Project X launches on May 5.",
        user_id="alice",
        scope="task",
        scope_id="project-x",
        run_id="run-project-x",
    )
    store.remember(
        text="Task: launch plan\nFinal answer: Project Y launches on June 9.",
        user_id="alice",
        scope="task",
        scope_id="project-y",
        run_id="run-project-y",
    )
    store.remember(
        text="User preference: replies should be short.",
        user_id="alice",
        scope="user",
        scope_id="alice",
        run_id="run-preference",
    )

    project_x = store.retrieve(
        query="When does Project X launch?",
        user_id="alice",
        scope="task",
        scope_id="project-x",
        k=3,
    )
    assert [item.id for item in project_x] == [project_id]
    assert "May 5" in project_x[0].text

    project_y = store.retrieve(
        query="When does Project Y launch?",
        user_id="alice",
        scope="task",
        scope_id="project-y",
        k=3,
    )
    assert [item.metadata["run_id"] for item in project_y] == ["run-project-y"]

    empty = store.retrieve(
        query="When does Project Y launch?",
        user_id="alice",
        scope="task",
        scope_id="project-z",
        k=3,
    )
    assert empty == []


def test_memory_requires_scope_id(store):
    with pytest.raises(ValueError):
        store.remember(
            text="no scope",
            user_id="alice",
            scope="task",
            scope_id="",
            run_id="run-1",
        )
