import os
import re
import shlex
import sys
from typing import Optional
from rich.console import Console
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.table import Table
from src.agent import MindlyAgent
from src.logger import logger

try:
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

# Transliteration table: Cyrillic → Latin
_CYR_TO_LAT = str.maketrans({
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e',
    'ж': 'zh', 'з': 'z', 'и': 'i', 'й': 'i', 'к': 'k', 'л': 'l', 'м': 'm',
    'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u',
    'ф': 'f', 'х': 'kh', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'shch',
    'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya',
    'А': 'A', 'Б': 'B', 'В': 'V', 'Г': 'G', 'Д': 'D', 'Е': 'E', 'Ё': 'E',
    'Ж': 'Zh', 'З': 'Z', 'И': 'I', 'Й': 'I', 'К': 'K', 'Л': 'L', 'М': 'M',
    'Н': 'N', 'О': 'O', 'П': 'P', 'Р': 'R', 'С': 'S', 'Т': 'T', 'У': 'U',
    'Ф': 'F', 'Х': 'Kh', 'Ц': 'Ts', 'Ч': 'Ch', 'Ш': 'Sh', 'Щ': 'Shch',
    'Ъ': '', 'Ы': 'Y', 'Ь': '', 'Э': 'E', 'Ю': 'Yu', 'Я': 'Ya',
})

def normalize_user_id(s: str) -> str:
    s = s.strip().lower()
    s = s.translate(_CYR_TO_LAT)
    s = re.sub(r"[^a-z0-9_-]", "", s)
    return s if s else "user"

console = Console()


def print_welcome():
    console.print("[bold cyan]🧠 Mindly — Conversation Agent with Memory[/bold cyan]")
    console.print("Type [green]/help[/green] for commands, [red]/quit[/red] to exit.\n")


def print_help():
    table = Table(title="Commands")
    table.add_column("Command", style="cyan")
    table.add_column("Description", style="white")
    table.add_row("/help", "Show this help")
    table.add_row("/persona", "Switch persona")
    table.add_row("/personas", "List available personas")
    table.add_row("/forget <query>", "Forget memories matching query")
    table.add_row("/forget_all", "Delete all your memories")
    table.add_row("/whoami", "Show current user and persona")
    table.add_row("/quit", "Exit")
    console.print(table)


def _flush_stdin():
    """Discard any leftover bytes in stdin buffer."""
    import select
    try:
        while select.select([sys.stdin], [], [], 0.1)[0]:
            sys.stdin.buffer.read(1)
    except (OSError, ValueError, TypeError, ImportError):
        pass


def run_cli():
    print_welcome()
    _flush_stdin()
    # Clean stale Qdrant locks from previous runs
    for lock_path in ["data/mem0/.lock", os.path.expanduser("~/.mem0/migrations_qdrant/.lock")]:
        try:
            if os.path.exists(lock_path):
                os.remove(lock_path)
        except OSError:
            pass
    try:
        user_id = Prompt.ask("[green]Enter your user ID (username)[/green]")
    except (EOFError, KeyboardInterrupt):
        console.print("\n[red]Goodbye![/red]")
        return
    except Exception:
        try:
            user_id = input("Enter your user ID (username): ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[red]Goodbye![/red]")
            return
    user_id = normalize_user_id(user_id)
    logger.debug(f"Normalized user_id: '{user_id}'")
    agent = MindlyAgent()
    personas = agent.list_available_personas()
    persona_id = personas[0]["id"]
    console.print(f"\nWelcome, [bold]{user_id}[/bold]!")
    console.print(f"Current persona: [yellow]{personas[0]['name']}[/yellow]")
    persona_list = ", ".join(f"[cyan]{p['id']}[/cyan]" for p in personas)
    console.print(f"Available personas: {persona_list}")
    console.print("Type [green]/persona <name>[/green] to switch.\n")
    # Show memory status at startup
    mem_count = len(agent.store.retrieve_memories(user_id, "__init__", top_k=50))
    if mem_count > 0:
        console.print(f"[dim]Found {mem_count} stored memories for this user.[/dim]")
    else:
        console.print("[dim]No stored memories yet. Start chatting![/dim]")

    while True:
        _flush_stdin()
        try:
            user_input = Prompt.ask(f"[bold]{user_id}[/bold]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[red]Goodbye![/red]")
            break
        except UnicodeDecodeError:
            try:
                user_input = input(f"{user_id}> ")
            except (EOFError, KeyboardInterrupt):
                console.print("\n[red]Goodbye![/red]")
                break

        if not user_input.strip():
            continue

        if user_input.strip().startswith("/"):
            cmd_parts = shlex.split(user_input.strip())
            cmd = cmd_parts[0].lower()
            args = cmd_parts[1:]

            if cmd == "/quit":
                console.print("[red]Goodbye![/red]")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/personas":
                for p in personas:
                    console.print(f"  [cyan]{p['id']}[/cyan] — {p['name']}: {p['description']}")
            elif cmd == "/persona":
                if args:
                    new_persona = args[0]
                    try:
                        agent.list_available_personas()
                        persona_id = new_persona
                        persona_name = next(p["name"] for p in personas if p["id"] == new_persona)
                        console.print(f"Switched to persona: [yellow]{persona_name}[/yellow]")
                    except StopIteration:
                        console.print(f"[red]Unknown persona '{new_persona}'. Use /personas to list.[/red]")
                else:
                    console.print("[red]Usage: /persona <persona_id>[/red]")
            elif cmd == "/forget":
                if args:
                    query = " ".join(args)
                    agent.forget(user_id, query)
                    console.print(f"[green]Forgot memories matching:[/green] {query}")
                else:
                    console.print("[red]Usage: /forget <query> or /forget_all[/red]")
            elif cmd == "/forget_all":
                confirm = Prompt.ask("[red]Delete ALL your memories? (yes/no)[/red]")
                if confirm.lower() in ("yes", "y"):
                    agent.forget(user_id, "all")
                    console.print("[red]All memories deleted.[/red]")
                else:
                    console.print("[yellow]Cancelled.[/yellow]")
            elif cmd == "/whoami":
                persona_name = next((p["name"] for p in personas if p["id"] == persona_id), persona_id)
                console.print(f"User: [bold]{user_id}[/bold]")
                console.print(f"Persona: [yellow]{persona_name}[/yellow]")
            else:
                console.print(f"[red]Unknown command: {cmd}. Type /help[/red]")
            continue

        persona_name = next((p["name"] for p in personas if p["id"] == persona_id), persona_id)
        console.print(f"[dim]{persona_name} (ожидаю ответ...)[/dim]")
        response_stream = agent.chat(user_id, persona_id, user_input, stream=True)
        full_response = ""
        try:
            for chunk in response_stream:
                full_response += chunk
                console.print(chunk, end="")
        except Exception as e:
            if not full_response:
                full_response = f"Error: {e}"
                console.print(f"[red]{full_response}[/red]")
            logger.error(f"Stream error: {e}")
        console.print()

    agent.store.close()


if __name__ == "__main__":
    run_cli()
