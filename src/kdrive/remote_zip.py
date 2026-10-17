"""Read members of a remote zip over HTTP range requests.

comma2k19 ships each chunk as one ~9 GB zip. Python's `zipfile` only needs a seekable file
object, so wrapping HTTP `Range` reads lets us list the central directory and pull single
segments (video + logs) without downloading the whole archive. Used on the laptop to get a
handful of real videos; the server reads its local copy of the same zip with no network.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

CHUNK_1_URL = ("https://huggingface.co/datasets/commaai/comma2k19/resolve/main/"
               "raw_data/Chunk_1.zip")


class HttpRangeFile(io.RawIOBase):
    """Seekable, read-only file over HTTP with a small read-ahead buffer."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block, self.pos = url, block, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            self.url = r.geturl()  # follow the CDN redirect once
            self.size = int(r.headers["Content-Length"])
        self._buf_start, self._buf = -1, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        lo, hi = self._buf_start, self._buf_start + len(self._buf)
        if not (lo <= self.pos and self.pos + n <= hi):
            self._buf_start = self.pos
            self._buf = self._fetch(self.pos, min(self.size, self.pos + max(n, self.block)))
            lo = self._buf_start
        out = self._buf[self.pos - lo:self.pos - lo + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_zip(path_or_url: str) -> zipfile.ZipFile:
    """Open a local zip path or an http(s) URL as a `ZipFile`."""
    if path_or_url.startswith(("http://", "https://")):
        return zipfile.ZipFile(HttpRangeFile(path_or_url))
    return zipfile.ZipFile(path_or_url)
