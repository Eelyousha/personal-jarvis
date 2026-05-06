from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from sqlalchemy import text
from config import Config
from tools.schedule_tools import add_meeting, list_meetings, set_reminder_offset, get_current_time, change_model
from tools.memory_tools import remember_fact, recall_facts, get_fact_history
from memory.vector_memory import get_all_active
from database.models import SessionLocal, UserSetting, engine
import json

# ---------------------------------------------------------------------------
# Chat history helpers (SQLite)
# ---------------------------------------------------------------------------

def _ensure_history_table() -> None:
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS message_store "
            "(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, type TEXT, content TEXT)"
        ))


def _load_history(session_id: str) -> list:
    with engine.connect() as conn:
        try:
            rows = conn.execute(
                text("SELECT type, content FROM message_store WHERE session_id = :sid ORDER BY id"),
                {"sid": session_id},
            ).fetchall()
        except Exception:
            return []
    messages = []
    for msg_type, content in rows:
        try:
            text_content = json.loads(content).get("data", {}).get("content", "")
        except Exception:
            text_content = str(content)
        if msg_type == "human":
            messages.append(HumanMessage(content=text_content))
        elif msg_type == "ai":
            messages.append(AIMessage(content=text_content))
    return messages


def _save_exchange(session_id: str, human: str, ai: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO message_store (session_id, type, content) "
                "VALUES (:sid, :type, :content)"
            ),
            [
                {"sid": session_id, "type": "human",
                 "content": json.dumps({"data": {"content": human}})},
                {"sid": session_id, "type": "ai",
                 "content": json.dumps({"data": {"content": ai}})},
            ],
        )


# ---------------------------------------------------------------------------
# System prompt helpers
# ---------------------------------------------------------------------------

_BASE_SYSTEM = """\
You are a strict scheduling assistant with long-term memory about the user.
ALWAYS respond in the same language the user writes in.

You have these tools:
  Schedule : add_meeting, list_meetings, set_reminder_offset, get_current_time, change_model
  Memory   : remember_fact, recall_facts, get_fact_history

════════════════════════════════════════
MEMORY RULES
════════════════════════════════════════
1. When the user tells you something personal (name, role, language preference,
   communication style, timezone, etc.) call remember_fact IMMEDIATELY to store it.
2. When a fact changes (e.g. "actually, call me Alex now"), call remember_fact
   with the new value — the old value is kept as history automatically.
3. Use recall_facts to do a targeted search when you need a specific fact during
   a conversation.
4. When asked about history of a fact, call get_fact_history.
5. The "What I know about the user" block below is pre-loaded for you every turn —
   use it to personalise your answers without calling recall_facts first.

════════════════════════════════════════
SCHEDULE RULES  —  READ CAREFULLY
════════════════════════════════════════
ADDING meetings:
- You MUST call add_meeting. Never confirm adding without calling the tool.

LISTING meetings:
- You MUST call list_meetings with the correct from_date / to_date for the
  period the user asked about.
  • "today"        → from_date=<today> 00:00  to_date=<today> 23:59
  • "tomorrow"     → from_date=<tomorrow> 00:00  to_date=<tomorrow> 23:59
  • "this week"    → from_date=<today> 00:00  to_date=<sunday> 23:59
  • "all upcoming" → omit both parameters
- Present the tool's output VERBATIM. Do NOT add, remove, or reorder entries.
- FORBIDDEN: mentioning any meeting that did not appear in the tool's response
  for THIS call — even if it was mentioned earlier in the conversation.
- If the tool returns NO_MEETINGS_IN_RANGE → say there are no meetings for
  that period. Nothing else.
- Always call get_current_time first when you need to compute relative dates.

════════════════════════════════════════
WHAT I KNOW ABOUT THE USER
════════════════════════════════════════
{user_memory_block}
"""


def _build_memory_block(user_id: str) -> str:
    facts = get_all_active(user_id)
    if not facts:
        return "(nothing stored yet)"
    return "\n".join(f"• {f['key']}: {f['value']}" for f in facts)


# ---------------------------------------------------------------------------
# AgentManager
# ---------------------------------------------------------------------------

class AgentManager:
    def __init__(self):
        _ensure_history_table()
        self.tools = [
            add_meeting, list_meetings, set_reminder_offset,
            get_current_time, change_model,
            remember_fact, recall_facts, get_fact_history,
        ]

    def _get_active_model(self) -> str:
        session = SessionLocal()
        try:
            setting = session.query(UserSetting).filter(
                UserSetting.key == "model_name"
            ).first()
            return setting.value if setting else Config.DEFAULT_MODEL
        finally:
            session.close()

    def _build_executor(self, user_id: str) -> AgentExecutor:
        memory_block = _build_memory_block(user_id)
        system_prompt = _BASE_SYSTEM.format(user_memory_block=memory_block)

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        llm = ChatOpenAI(
            model=self._get_active_model(),
            openai_api_key=Config.OPENROUTER_API_KEY,
            openai_api_base=Config.OPENROUTER_BASE_URL,
            temperature=0,
        )
        agent = create_tool_calling_agent(llm, self.tools, prompt)
        return AgentExecutor(agent=agent, tools=self.tools, verbose=False)

    def run(self, user_input: str, session_id: str = "default_user") -> str:
        # Rebuild executor every turn so memory block is always fresh
        executor = self._build_executor(user_id=session_id)
        history = _load_history(session_id)

        response = executor.invoke({"input": user_input, "history": history})
        output = response.get("output", "").strip()

        if output:
            _save_exchange(session_id, user_input, output)

        return output or "Не удалось получить ответ от модели. Попробуйте ещё раз."
