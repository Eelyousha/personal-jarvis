from pathlib import Path
from sqlalchemy import Column, Integer, String, DateTime, Boolean
from sqlalchemy.orm import declarative_base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

Base = declarative_base()

# Absolute path so the DB is always created next to this file's package root
_DB_PATH = Path(__file__).parent.parent / "schedule_agent.db"
DB_URL = f"sqlite:///{_DB_PATH}"


class Meeting(Base):
    __tablename__ = "meetings"
    id = Column(Integer, primary_key=True)
    title = Column(String, nullable=False)
    start_time = Column(DateTime, nullable=False)
    reminder_sent = Column(Boolean, default=False)


class UserSetting(Base):
    __tablename__ = "user_settings"
    key = Column(String, primary_key=True)
    value = Column(String)


engine = create_engine(DB_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    Base.metadata.create_all(bind=engine)
