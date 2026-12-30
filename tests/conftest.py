"""Fixtures that several test files share."""
import signal
import zlib

import pytest


def _part(text):
    part, parts = map(int, text.split("/"))
    if not 1 <= part <= parts:
        raise ValueError(text)
    return part, parts


def pytest_addoption(parser):
    parser.addoption("--part", type=_part, default=(1, 1), metavar="K/N",
                     help="run part K of N. Together the N parts run each test once")


def pytest_collection_modifyitems(config, items):
    """The name of a test alone decides its part, so a new test needs no entry in a list.

    pytest names some parameters by their position. Give them a fixed order, so that
    each name means the same test on every machine.
    """
    part, parts = config.getoption("--part")
    here, elsewhere = [], []
    for item in items:
        mine = zlib.crc32(item.nodeid.encode()) % parts == part - 1
        (here if mine else elsewhere).append(item)
    config.hook.pytest_deselected(items=elsewhere)
    items[:] = here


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
