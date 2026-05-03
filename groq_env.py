import os


def _read_dotenv_var(var_name: str, dotenv_path: str) -> str | None:
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() != var_name:
                    continue
                value = value.strip().strip("\"").strip("'")
                return value or None
    except FileNotFoundError:
        return None
    except OSError:
        return None
    return None


def _read_windows_env_from_registry(var_name: str) -> str | None:
    if os.name != "nt":
        return None

    try:
        import winreg
    except Exception:
        return None

    reg_paths = [
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment"),
    ]

    for hive, subkey in reg_paths:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, var_name)
                if isinstance(value, str) and value.strip():
                    return value.strip().strip("\"").strip("'")
        except FileNotFoundError:
            continue
        except OSError:
            continue

    return None


def get_groq_api_key(*, dotenv_path: str | None = None) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return api_key

    if dotenv_path:
        dotenv_key = _read_dotenv_var("GROQ_API_KEY", dotenv_path)
        if dotenv_key:
            os.environ["GROQ_API_KEY"] = dotenv_key
            return dotenv_key

    reg_key = _read_windows_env_from_registry("GROQ_API_KEY")
    if reg_key:
        os.environ["GROQ_API_KEY"] = reg_key
        return reg_key

    raise RuntimeError(
        "Missing GROQ_API_KEY. Set it for the current session (PowerShell: $env:GROQ_API_KEY='...') "
        "or create a .env file next to your script with GROQ_API_KEY=... (restart VS Code after `setx` if needed)."
    )


def get_groq_model(default: str = "llama-3.1-8b-instant") -> str:
    return os.getenv("GROQ_MODEL", default)
