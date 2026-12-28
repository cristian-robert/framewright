"""Keys of online services: kept in the Keychain, named in files, shown nowhere."""

from __future__ import annotations

import io
import json
import sys

import pytest

from framewright import cli
from framewright.ai import _speech_eleven as el
from framewright.capture import secrets
from framewright.core import keys
from framewright.core.errors import UserError
from standin_eleven import KEY


def command(monkeypatch, capsys, *args: str, typed: str = "") -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["framewright", "key", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO(typed))
    with pytest.raises(SystemExit) as e:
        cli.main()
    out = capsys.readouterr()
    assert KEY not in out.out + out.err
    return int(e.value.code or 0), out.out, out.err


def test_a_key_is_added_listed_used_and_removed(eleven, keychain, monkeypatch, capsys):
    keys.remove("elevenlabs", "main")
    code, out, _ = command(monkeypatch, capsys, "add", "elevenlabs", typed=KEY + "\n")
    assert code == 0 and "'main' (default)" in out and "29,000 of 30,000 characters left" in out
    assert command(monkeypatch, capsys, "add", "elevenlabs", "--account", "client", typed=KEY)[0] == 0
    assert command(monkeypatch, capsys, "list")[1] == "elevenlabs: main (default), client\n"
    assert "client (default)" in command(monkeypatch, capsys, "use", "elevenlabs", "client")[1]
    assert el.account().name == "client" and el.account("main").name == "main"
    command(monkeypatch, capsys, "remove", "elevenlabs", "client")
    assert command(monkeypatch, capsys, "list")[1] == "elevenlabs: main (default)\n"
    assert json.loads((keychain / "items.json").read_text()) == {"framewright.elevenlabs/main": KEY}
    # programs on this Mac can read command lines, so the key was never on one
    assert KEY not in (keychain / "calls.log").read_text()
    assert KEY not in (keys.home() / "keys.json").read_text()


def test_a_key_from_an_env_file(eleven, tmp_path, monkeypatch, capsys):
    f = tmp_path / ".env"
    f.write_text(f'OTHER=nothing\nexport ELEVENLABS_API_KEY="wrong key"\nMY_VOICE_KEY=\'{KEY}\' # the good one\n')
    code, _, err = command(monkeypatch, capsys, "add", "elevenlabs", "--env-file", str(f))
    assert code == 1 and "does not look like a key" in err and "wrong key" not in err
    assert command(monkeypatch, capsys, "add", "elevenlabs", "--account", "two", "--env-file", str(f), "--var", "MY_VOICE_KEY")[0] == 0
    assert keys.get("elevenlabs", "two").value == KEY
    assert "no variable NOPE" in command(monkeypatch, capsys, "add", "elevenlabs", "--env-file", str(f), "--var", "NOPE")[2]


def test_a_wrong_key_is_not_stored(eleven, monkeypatch, capsys):
    code, _, err = command(monkeypatch, capsys, "add", "elevenlabs", "--account", "bad", typed="sk_this_is_not_the_right_one")
    assert code == 1 and "does not accept the key" in err and "sk_this" not in err
    assert keys.accounts("elevenlabs")[0] == ["main"]


def test_a_key_that_may_not_read_the_balance_is_stored_with_a_warning(eleven, monkeypatch, capsys):
    eleven.no_balance = True
    code, out, _ = command(monkeypatch, capsys, "add", "elevenlabs", "--account", "narrow", typed=KEY)
    assert code == 0 and "may not read the balance" in out and "User (read)" in out


def test_without_internet_the_key_is_stored_untested(eleven, monkeypatch, capsys):
    monkeypatch.setenv("ELEVENLABS_BASE_URL", "http://127.0.0.1:9")
    code, out, _ = command(monkeypatch, capsys, "add", "elevenlabs", "--account", "later", typed=KEY)
    assert code == 0 and "not tested yet" in out


def test_no_key_says_how_to_add_one(keychain):
    with pytest.raises(UserError) as e:
        el.account()
    assert e.value.message == "Framewright has no ElevenLabs key yet" and "framewright key add elevenlabs`" in str(e.value.hint)
    with pytest.raises(UserError, match="No ElevenLabs account called 'nobody'"):
        el.account("nobody")


def test_the_environment_is_used_when_nothing_is_stored(eleven, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", KEY + "x")
    assert el.account().name == "main"  # a stored key wins: which account pays must not depend on the shell
    keys.remove("elevenlabs", "main")
    assert el.account().name == "environment"
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    # the engine may run in another shell: the caller's value counts for this call, and is asked for by name
    asked: set[str] = set()
    secrets.ASKED.set(asked)
    try:
        with pytest.raises(UserError):
            el.account()
        assert asked == {"ELEVENLABS_API_KEY"}
        secrets.GIVEN.set({"ELEVENLABS_API_KEY": KEY})
        assert el.account().name == "environment"
    finally:
        secrets.ASKED.set(None)
        secrets.GIVEN.set(None)


def test_a_locked_keychain_and_a_lost_key(eleven, keychain):
    (keychain / "locked").touch()
    with pytest.raises(UserError, match="could not be read"):
        el.account()
    (keychain / "locked").unlink()
    (keychain / "items.json").write_text("{}")
    with pytest.raises(UserError, match="not in the Keychain any more"):
        el.account()


def test_the_key_only_goes_to_elevenlabs(eleven, monkeypatch):
    for bad in ("https://evil.example", "http://api.elevenlabs.io", "https://api.elevenlabs.io.evil.example", "https://api.evil.elevenlabs.io"):
        monkeypatch.setenv("ELEVENLABS_BASE_URL", bad)
        with pytest.raises(UserError, match="not an address of ElevenLabs"):
            el.account().balance()
    assert "0123456789" not in repr(keys.get("elevenlabs"))
