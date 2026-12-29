import socket

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Сеть в тестах запрещена")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


@pytest.fixture(autouse=True)
def isolated_arena_budget(tmp_path, monkeypatch):
    from babla_bot import arena_budget

    monkeypatch.setattr(arena_budget, "journal_path", lambda: tmp_path / "budget.sqlite3")
