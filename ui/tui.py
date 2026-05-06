import time
import threading
from datetime import datetime, timedelta
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.live import Live
from rich.table import Table
from database.models import SessionLocal, Meeting, UserSetting
from agent.agent_manager import AgentManager

console = Console()

class ScheduleTUI:
    def __init__(self):
        self.agent = AgentManager()
        self.stop_reminders = False

    def reminder_thread(self):
        while not self.stop_reminders:
            try:
                session = SessionLocal()
                # Get reminder offset
                offset_setting = session.query(UserSetting).filter(UserSetting.key == "reminder_offset").first()
                offset_minutes = int(offset_setting.value) if offset_setting else 15
                
                now = datetime.now()
                remind_at = now + timedelta(minutes=offset_minutes)
                
                # Find meetings starting soon that haven't been notified
                meetings = session.query(Meeting).filter(
                    Meeting.start_time <= remind_at,
                    Meeting.start_time > now,
                    Meeting.reminder_sent == False
                ).all()
                
                for m in meetings:
                    console.print(Panel(f"[bold red]REMINDER:[/bold red] '{m.title}' is starting at {m.start_time.strftime('%H:%M')}!", border_style="red"))
                    m.reminder_sent = True
                
                session.commit()
                session.close()
            except Exception as e:
                # Silently fail or log in thread
                pass
            time.sleep(30) # Check every 30 seconds

    def run(self):
        console.print(Panel("[bold blue]Schedule Agent CLI[/bold blue]\nType 'exit' to quit. Use natural language to manage your schedule.", title="Welcome"))
        
        # Start reminder background thread
        t = threading.Thread(target=self.reminder_thread, daemon=True)
        t.start()
        
        while True:
            try:
                user_input = Prompt.ask("[bold green]You[/bold green]")
                if user_input.lower() in ["exit", "quit"]:
                    self.stop_reminders = True
                    break
                
                with console.status("[bold yellow]Agent is thinking...[/bold yellow]"):
                    response = self.agent.run(user_input)
                
                console.print(Panel(response, title="[bold blue]Agent[/bold blue]", border_style="blue"))
            except KeyboardInterrupt:
                self.stop_reminders = True
                break
            except Exception as e:
                console.print(f"[bold red]Error:[/bold red] {str(e)}")

def start_tui():
    tui = ScheduleTUI()
    tui.run()
