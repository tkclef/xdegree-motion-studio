"""User-facing error types. Each carries an IPC error code and a process exit code."""

from __future__ import annotations


class XdmsError(Exception):
    code = "INTERNAL"
    exit_code = 1
    recoverable = False

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class SourceUnavailableError(XdmsError):
    code = "SOURCE_UNAVAILABLE"
    exit_code = 3
    recoverable = True


class DecodeError(XdmsError):
    code = "DECODE_ERROR"
    exit_code = 5
    recoverable = True


class ModelLoadError(XdmsError):
    code = "MODEL_LOAD_FAILED"
    exit_code = 4


class SessionFormatError(XdmsError):
    """Malformed or inconsistent session data. Message names file, line and rule."""

    code = "BAD_REQUEST"
    exit_code = 6

    def __init__(self, message: str, *, file: str | None = None, line: int | None = None,
                 rule: str | None = None) -> None:
        where = file if file else ""
        if line is not None:
            where += f":{line}"
        full = f"{where}: {message}" if where else message
        if rule:
            full += f" [rule: {rule}]"
        super().__init__(full)
        self.file, self.line, self.rule = file, line, rule
