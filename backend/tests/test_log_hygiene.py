import asyncio
import logging
import logging.config
import sys

import pytest

import api.main  # noqa: F401  (installs the filters, as at server start)
import log_hygiene


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def capture():
    handlers = []

    def attach(name):
        handler = _Capture()
        logging.getLogger(name).addHandler(handler)
        handlers.append((name, handler))
        return handler

    yield attach
    for name, handler in handlers:
        logging.getLogger(name).removeHandler(handler)


def _access(path, status):
    # The exact call uvicorn's protocols make.
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:50000", "POST", path, "1.1", status,
    )


def test_successful_monitor_heartbeats_are_not_access_logged(capture):
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    access = capture("uvicorn.access")
    _access("/enroll/monitor", 200)
    _access("/enroll/monitor?x=1", 200)
    _access("/enroll/monitor", 429)
    _access("/enroll/monitor", 500)
    _access("/enroll/verify-prompt", 200)

    logged = [record.getMessage() for record in access.records]
    assert logged == [
        '127.0.0.1:50000 - "POST /enroll/monitor HTTP/1.1" 429',
        '127.0.0.1:50000 - "POST /enroll/monitor HTTP/1.1" 500',
        '127.0.0.1:50000 - "POST /enroll/verify-prompt HTTP/1.1" 200',
    ]


def test_the_filters_survive_uvicorns_logging_config(capture):
    from uvicorn.config import LOGGING_CONFIG

    logging.config.dictConfig(LOGGING_CONFIG)
    # Still there after uvicorn reconfigures logging...
    assert any(isinstance(f, log_hygiene.QuietSuccessfulAccess)
               for f in logging.getLogger("uvicorn.access").filters)
    # ...and installing again does not add a second copy.
    log_hygiene.install()
    assert sum(isinstance(f, log_hygiene.QuietSuccessfulAccess)
               for f in logging.getLogger("uvicorn.access").filters) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="WinError 10054 is Windows-only")
def test_the_windows_connection_reset_callback_traceback_is_dropped(capture):
    records = capture("asyncio")

    def lost_connection():
        # What _ProactorBasePipeTransport._call_connection_lost raises.
        raise ConnectionResetError(None, "An existing connection was forcibly closed", None, 10054)

    def other_failure():
        raise ConnectionResetError("a POSIX-style reset is still logged")

    async def run():
        loop = asyncio.get_running_loop()
        loop.call_soon(lost_connection)
        loop.call_soon(other_failure)
        await asyncio.sleep(0.05)

    asyncio.run(run())
    messages = [record.getMessage() for record in records.records]
    errors = [record.exc_info[1] for record in records.records if record.exc_info]
    assert len(errors) == 1
    assert getattr(errors[0], "winerror", None) != 10054
    assert all("Exception in callback" in message for message in messages)


def test_the_filter_keeps_every_other_asyncio_error():
    keep = log_hygiene.IgnoreWindowsConnectionReset()
    for error in (RuntimeError("boom"), ConnectionAbortedError("aborted")):
        record = logging.LogRecord("asyncio", logging.ERROR, __file__, 1, "x", None,
                                   (type(error), error, None))
        assert keep.filter(record) is True
