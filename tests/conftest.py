"""Fixtures that several test files share."""
import signal

import pytest


@pytest.fixture
def unhandled_signals_fail_the_test():
    """Without this, a signal that the command does not handle would end pytest.

    It also makes a signal arrive when pytest runs as a background job of a shell,
    which starts with Ctrl-C ignored.
    """
    def unhandled(number, _frame):
        pytest.fail(f"signal {number} was not handled")

    previous = {number: signal.signal(number, unhandled)
                for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    yield
    for number, handler in previous.items():
        signal.signal(number, handler)
