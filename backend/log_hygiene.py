"""Logging filters that keep server.log readable. Installed by api.main.

- Windows: when a browser drops a keep-alive connection, asyncio's proactor
  logs "Exception in callback _ProactorBasePipeTransport._call_connection_lost"
  with a ConnectionResetError [WinError 10054] traceback. The connection is
  already gone and nothing is lost; only that exact error is dropped.
- uvicorn's access log line for every successful /enroll/monitor heartbeat
  (one per second per enrolling user) is dropped. Failed heartbeats (4xx,
  5xx) are still logged, and each heartbeat writes its own ENROLL_MONITOR
  timing line on the deepshield.enrollment logger instead.

uvicorn applies its logging config before importing the app, so filters
added at import time survive it (dictConfig replaces handlers, not filters).
"""
import logging

WSAECONNRESET = 10054
QUIET_ACCESS_PATHS = frozenset({"/enroll/monitor"})


class IgnoreWindowsConnectionReset(logging.Filter):
    def filter(self, record):
        error = record.exc_info[1] if record.exc_info else None
        return not (
            isinstance(error, ConnectionResetError)
            and getattr(error, "winerror", None) == WSAECONNRESET
        )


class QuietSuccessfulAccess(logging.Filter):
    """uvicorn access records carry args (client, method, path, http_version,
    status_code)."""

    def filter(self, record):
        args = record.args
        if not isinstance(args, tuple) or len(args) < 5:
            return True
        path = str(args[2]).split("?", 1)[0]
        try:
            status = int(args[4])
        except (TypeError, ValueError):
            return True
        return not (path in QUIET_ACCESS_PATHS and status < 400)


def _add_once(logger_name, filter_type):
    logger = logging.getLogger(logger_name)
    if not any(isinstance(existing, filter_type) for existing in logger.filters):
        logger.addFilter(filter_type())


def install():
    _add_once("asyncio", IgnoreWindowsConnectionReset)
    _add_once("uvicorn.access", QuietSuccessfulAccess)
