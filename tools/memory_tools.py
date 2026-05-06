from langchain.tools import tool
from memory.vector_memory import save_fact, get_history, get_all_active


@tool
def remember_fact(key: str, value: str) -> str:
    """
    Save or update a fact about the user in long-term memory.
    Use this whenever the user reveals something personal or expresses a
    preference: their name, language, communication style, timezone,
    reminder preferences, hobbies, role, etc.

    - key   : short snake_case label, e.g. "name", "communication_style",
              "preferred_language", "role", "reminder_offset_preference"
    - value : the fact in plain text

    If a fact with this key already exists it is automatically superseded
    (kept for history) and replaced with the new value.
    """
    save_fact(key, value)
    return f"Fact saved — {key}: {value}"


@tool
def recall_facts(query: str) -> str:
    """
    Retrieve active facts from long-term memory that are semantically
    relevant to *query*.  Use this to look up what you know about the user
    before answering preference-sensitive questions.
    Returns a formatted list or 'No relevant facts found.'
    """
    from memory.vector_memory import recall_relevant
    facts = recall_relevant(query)
    if not facts:
        return "No relevant facts found."
    lines = [f"- {f['key']}: {f['value']}" for f in facts]
    return "Relevant facts from memory:\n" + "\n".join(lines)


@tool
def get_fact_history(key: str) -> str:
    """
    Show the full history of changes for a given memory key.
    Useful when the user asks 'what did I tell you before about X?'
    or 'how has my preference changed?'
    """
    history = get_history(key)
    if not history:
        return f"No history found for key '{key}'."
    lines = []
    for entry in history:
        status = "SUPERSEDED" if entry["superseded"] == "true" else "ACTIVE"
        lines.append(f"[{status}] {entry['created_at'][:16]}  {entry['key']}: {entry['value']}")
    return "\n".join(lines)
