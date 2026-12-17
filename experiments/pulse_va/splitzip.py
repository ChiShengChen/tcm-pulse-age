"""Read members of a byte-split zip (name.zip.001, .002, ...) without joining the parts on disk."""
import bisect, glob, io, os, zipfile


class MultiPart(io.RawIOBase):
    def __init__(self, first_part):
        self.paths = sorted(glob.glob(first_part[:-4] + '.[0-9][0-9][0-9]'))
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.total = sum(self.sizes)
        self.pos = 0
        self.fh = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.total + off}[whence]
        return self.pos

    def readinto(self, b):
        n, done = len(b), 0
        while done < n and self.pos < self.total:
            i = bisect.bisect_right(self.starts, self.pos) - 1
            f = self.fh.get(i) or self.fh.setdefault(i, open(self.paths[i], 'rb'))
            f.seek(self.pos - self.starts[i])
            chunk = f.read(min(n - done, self.sizes[i] - (self.pos - self.starts[i])))
            b[done:done + len(chunk)] = chunk
            done += len(chunk); self.pos += len(chunk)
        return done


def open_split_zip(first_part):
    return zipfile.ZipFile(io.BufferedReader(MultiPart(first_part), buffer_size=1 << 20))
