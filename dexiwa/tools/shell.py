"""Persistent shell: one bash session for the whole dexiwa run.

TRANSPLANT of NOCA's terminal service pattern (controllers/
terminal_controller/services/terminal_service.py, NVIDIA, Apache-2.0):
one /bin/bash --noprofile --norc process, commands written to its stdin,
output delimited by a `___COMMAND_DONE_<uuid>___ $? "$PWD"` marker line.
The marker makes the exit code and the (possibly changed) working
directory reliable — the classic "how do I know the command finished"
problem NOCA solved.

Why a persistent session instead of bash -c per command:
- cwd, exports and functions survive between commands ("cd ~/Downloads"
- then "ls" works — the model can actually drive the console);
- no process spawn per command (latency);
- NOCA's env hygiene: BASH_ENV/ENV dropped so no user rc hijacks the agent.

NON-ROOT, always: the session runs as the current user; the registry
guardrail blocks sudo/su/dd/mkfs/shutdown/rm -rf patterns BEFORE any
dispatch, and this module adds its own belt-and-braces refusal of
privilege escalation inside the session (sudo, su, pkexec, doas).
Timeouts kill and rebuild the session rather than hanging the agent.
"""

from __future__ import annotations

import os
import subprocess
import threading
import uuid


class TerminalSession:
    """One persistent bash with marker-delimited command results (NOCA)."""

    def __init__(self, cwd: str | None = None, timeout: float = 25.0):
        self._cwd = cwd or os.path.expanduser("~")
        self.timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = {
            k: os.environ[k]
            for k in ("PATH", "LANG", "LC_ALL", "HOME", "TERM", "XDG_DATA_HOME")
            if k in os.environ
        }
        self._proc = subprocess.Popen(
            ["/bin/bash", "--noprofile", "--norc"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=0,
            cwd=self._cwd,
            shell=False,
            env=env,
        )
        return self._proc

    def _restart(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=1)
            except Exception:
                proc.kill()

    def run(self, command: str) -> dict:
        """Run one command in the session; return stdout + exit code + cwd."""
        with self._lock:
            for _attempt in range(2):
                proc = self._ensure()
                marker = f"___COMMAND_DONE_{uuid.uuid4().hex}___"
                # NOCA's exact marker contract: one line, marker + exit
                # code + the (possibly changed) $PWD, three %s slots for
                # three args (two slots would make printf reuse the format
                # and split the marker over two lines).
                marker_cmd = f"printf '%s%s %s\\n' '{marker}' $? \"$PWD\""
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(f"{command}\n{marker_cmd}\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    self._restart()
                    continue
                lines: list[str] = []
                found: str | None = None
                import time

                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    line = proc.stdout.readline()
                    if not line:  # session died
                        break
                    stripped = line.rstrip("\n")
                    if stripped.startswith(marker):
                        found = stripped
                        break
                    lines.append(stripped)
                if found is not None:
                    parts = found[len(marker):].strip().split(None, 1)
                    code = int(parts[0]) if parts and parts[0].lstrip("-").isdigit() else 0
                    new_cwd = ""
                    if len(parts) > 1:
                        new_cwd = parts[1].strip().strip('"')
                    if new_cwd and os.path.isdir(new_cwd):
                        self._cwd = new_cwd
                    return {"exit_code": code, "stdout": "\n".join(lines).strip(), "cwd": self._cwd}
                # no marker in time: the command hung — kill the session,
                # report honestly, rebuild on the next call
                self._restart()
                return {
                    "exit_code": 124,
                    "stdout": "\n".join(lines).strip(),
                    "cwd": self._cwd,
                    "error": f"command timed out after {self.timeout}s; session restarted",
                }
            return {"exit_code": 127, "stdout": "", "cwd": self._cwd,
                    "error": "shell session could not be started"}

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=2)
            except Exception:
                proc.kill()

    @property
    def cwd(self) -> str:
        return self._cwd


#: module-level session: one bash for the whole process
_SESSION: TerminalSession | None = None
_SESSION_LOCK = threading.Lock()

#: privilege-escalation refusal — belt and braces on top of the registry
#: guardrail (the user's rule: everything EXCEPT root commands).
_PRIVILEGE = ("sudo", "su ", "pkexec", "doas", "sudoedit")


def _session() -> TerminalSession:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = TerminalSession()
        return _SESSION


def shell_exec(ctx, args: dict) -> dict:
    """Model-facing tool: drive the persistent bash console (non-root)."""
    command = str(args.get("command", "")).strip()
    if not command:
        return {"ok": False, "error": "invalid_args: empty command"}
    lowered = " ".join(str(command).split()).lower()
    for token in _PRIVILEGE:
        if token in lowered:
            return {
                "ok": False,
                "error": "refused: root/privilege commands are disabled "
                         "(dexiwa runs as your user, never as root)",
            }
    result = _session().run(command)
    ok = result.get("exit_code") == 0
    out = {
        "ok": ok,
        "exit_code": result.get("exit_code", -1),
        "stdout": (result.get("stdout") or "")[:2000],
        "cwd": result.get("cwd", "~"),
    }
    if result.get("error"):
        out["error"] = result["error"][:200]
    return out


def register_shell_tools(registry) -> None:
    registry.register(
        "shell_exec",
        "Run a shell command in dexiwa's persistent bash session (cwd and "
        "exports persist between calls; pipes/&& allowed). Non-root only: "
        "sudo/su are refused. Faster than run_command for repeated calls.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1, "maxLength": 500}
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        shell_exec,
        dangerous=True,
    )
