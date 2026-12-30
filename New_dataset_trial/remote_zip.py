"""Read parts of the 25 GB raw_data.zip on Figshare without downloading all of it."""
import io
import json
import time
import urllib.request
import zipfile

ARTICLE = "https://api.figshare.com/v2/articles/28589216"


def find():
    files = json.loads(urllib.request.urlopen(ARTICLE, timeout=40).read())["files"]
    [item] = [f for f in files if f["name"] == "raw_data.zip"]
    return item["download_url"], item["size"]


class Remote(io.RawIOBase):
    """A file on the web that only fetches the bytes asked for."""

    def __init__(self, url, size, block=1 << 20):
        self.url, self.size, self.block, self.at, self.start, self.data, self.fetched = url, size, block, 0, 0, b"", 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        if n <= 0:
            return b""
        if not (self.start <= self.at and self.at + n <= self.start + len(self.data)):
            end = min(self.size, self.at + max(n, self.block))
            for attempt in range(5):
                try:
                    request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end - 1}", "User-Agent": "python"})
                    with urllib.request.urlopen(request, timeout=60) as reply:
                        if reply.status != 206:
                            raise ValueError("The server does not send parts of the file")
                        self.data = reply.read()
                    if len(self.data) != end - self.at:
                        raise OSError("Short read")
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
            self.start, self.fetched = self.at, self.fetched + len(self.data)
        part = self.data[self.at - self.start:self.at - self.start + n]
        self.at += n
        return part

    def readinto(self, buffer):
        part = self.read(len(buffer))
        buffer[:len(part)] = part
        return len(part)


def open_zip(block=1 << 20):
    url, size = find()
    remote = Remote(url, size, block)
    return zipfile.ZipFile(remote), remote
