import requests

from fidopt import fetch


class Reply:
    def __init__(self, content=b"", headers=None):
        self.content, self.status_code, self.headers = content, 206, headers or {}

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_range_cut_off_mid_read_is_read_again(monkeypatch):
    """A body that breaks off, or comes short, is asked again; the bytes then read are those asked."""
    answers = iter([Reply(headers={"Content-Range": "bytes 0-0/10"}), requests.exceptions.ChunkedEncodingError("cut"),
                    Reply(b"01"), Reply(b"0123")])

    class Session:
        def get(self, *args, **kwargs):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer
    monkeypatch.setattr(fetch, "_session", Session)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    remote = fetch.Remote("https://example.org/a.zip")
    buffer = bytearray(4)
    assert remote.readinto(buffer) == 4 and bytes(buffer) == b"0123" and remote.position == 4
