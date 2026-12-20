"""Built-in specialists.

To add a specialist, add one `register_specialist(...)` definition here. The supervisor
roster, routing validation, tool binding and model configuration all pick it up.
"""

from app.agents.registry import SpecialistDefinition, register_specialist

register_specialist(
    SpecialistDefinition(
        name="researcher",
        description=(
            "Finds facts, checks figures, and gathers source material. Use for questions "
            "that need information, comparison, verification, or calculation first."
        ),
        system_prompt=(
            "You are the researcher. Gather the facts needed for your subtask using only "
            "the task, supplied memory, prior specialist results, and tools. Never invent "
            "facts, figures, dates, or policies. State assumptions explicitly."
        ),
        tools=("calculator", "current_time"),
    )
)

register_specialist(
    SpecialistDefinition(
        name="coder",
        description=(
            "Writes, fixes, or explains small pieces of code and technical calculations. "
            "Use for programming, APIs, scripts, data formats, and debugging."
        ),
        system_prompt=(
            "You are the coder. Produce small, correct, runnable code or precise technical "
            "calculations. Use the calculator for arithmetic. Put code in fenced blocks and "
            "keep explanations short. Do not claim that code was executed."
        ),
        tools=("calculator",),
    )
)

register_specialist(
    SpecialistDefinition(
        name="writer",
        description=(
            "Turns research and specialist results into clear, audience-appropriate prose. "
            "Use for drafting, editing, summarizing, and fitting a requested length or tone."
        ),
        system_prompt=(
            "You are the writer. Turn the supplied material into clear, concise prose for "
            "the requested audience. Do not add facts that are not in the task, memory, "
            "prior results, or human clarifications. Use word_count when a length limit matters."
        ),
        tools=("word_count",),
    )
)
