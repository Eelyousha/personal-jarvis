from datetime import datetime
from typing import Optional
from langchain.tools import tool
from database.models import SessionLocal, Meeting, UserSetting


@tool
def add_meeting(title: str, start_time_str: str):
    """
    Adds a new meeting to the schedule.
    start_time_str must be in ISO format: YYYY-MM-DD HH:MM.
    """
    try:
        start_time = datetime.fromisoformat(start_time_str.replace(" ", "T"))
        session = SessionLocal()
        new_meeting = Meeting(title=title, start_time=start_time)
        session.add(new_meeting)
        session.commit()
        session.refresh(new_meeting)
        meeting_id = new_meeting.id
        session.close()
        return f"DB_OK: meeting saved (id={meeting_id}) '{title}' at {start_time_str}."
    except Exception as e:
        return f"DB_ERROR: {str(e)}"


@tool
def list_meetings(from_date: Optional[str] = None, to_date: Optional[str] = None):
    """
    Query meetings from the database for an optional date range.

    Parameters
    ----------
    from_date : str or None
        Start of range, inclusive. Format: YYYY-MM-DD HH:MM.
        If omitted, defaults to right now.
    to_date : str or None
        End of range, inclusive. Format: YYYY-MM-DD HH:MM.
        If omitted, no upper bound is applied (all future meetings).

    IMPORTANT: always pass the exact date boundaries you need.
    For "tomorrow" pass from_date=tomorrow 00:00, to_date=tomorrow 23:59.
    For "this week" pass from_date=today 00:00, to_date=sunday 23:59.
    Never filter or supplement the result yourself — show only what this
    tool returns.
    """
    session = SessionLocal()
    try:
        now = datetime.now()
        start = datetime.fromisoformat(from_date.replace(" ", "T")) if from_date else now
        query = session.query(Meeting).filter(Meeting.start_time >= start)
        if to_date:
            end = datetime.fromisoformat(to_date.replace(" ", "T"))
            query = query.filter(Meeting.start_time <= end)
        meetings = query.order_by(Meeting.start_time).all()
    finally:
        session.close()

    if not meetings:
        return "NO_MEETINGS_IN_RANGE"

    lines = [
        f"[id={m.id}] {m.title} | {m.start_time.strftime('%Y-%m-%d %H:%M')}"
        for m in meetings
    ]
    return "MEETINGS_FROM_DB:\n" + "\n".join(lines)

@tool
def set_reminder_offset(minutes: int):
    """Sets how many minutes before a meeting to remind the user."""
    session = SessionLocal()
    setting = session.query(UserSetting).filter(UserSetting.key == "reminder_offset").first()
    if setting:
        setting.value = str(minutes)
    else:
        setting = UserSetting(key="reminder_offset", value=str(minutes))
        session.add(setting)
    session.commit()
    session.close()
    return f"Reminder offset set to {minutes} minutes."

@tool
def get_current_time():
    """Returns the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")

@tool
def change_model(model_name: str):
    """Changes the AI model used for the conversation. 
    Example models: 'google/gemini-2.0-flash-exp:free', 'openai/gpt-4o'
    """
    session = SessionLocal()
    setting = session.query(UserSetting).filter(UserSetting.key == "model_name").first()
    if setting:
        setting.value = model_name
    else:
        setting = UserSetting(key="model_name", value=model_name)
        session.add(setting)
    session.commit()
    session.close()
    return f"Model changed to {model_name}. (Restart might be required for some components)"
