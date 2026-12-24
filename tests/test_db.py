import traceback

import psycopg
import pytest

import db

SECRET = "s3cretpw"


@pytest.mark.parametrize("url", [
    f"postgres.ref:{SECRET}@pooler.example.com:6543/postgres",  # no scheme
    f"postgresql://user:pa@{SECRET}@pooler.invalid:6543/postgres",  # unencoded @
    f"postgresql://user:{SECRET}@host:notaport/postgres",
])
def test_connect_error_never_contains_the_password(monkeypatch, url):
    monkeypatch.setenv("DATABASE_URL", url)
    with pytest.raises(psycopg.OperationalError) as info:
        db._connect()
    shown = "".join(traceback.format_exception(info.value))
    assert SECRET not in shown
