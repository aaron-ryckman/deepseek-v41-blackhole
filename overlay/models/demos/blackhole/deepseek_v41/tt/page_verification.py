"""Reusable local verification stamps and guarded reads from the verified file.

The caller must validate manifest identity and executable geometry first. Pass
that existing validated identity, including the manifest content digest, as an
opaque JSON contract. This helper does not define another page-store format.

Stamps trust the local cache and filesystem metadata; they are not protection
against an adversary able to forge both. Size/mtime are supplemented with inode,
ctime and device identity. Source mutation invalidates admitted descriptors too.
"""

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

_SCHEMA = 1
_CHUNK = 1024 * 1024


def _signature(value):
    return dict(
        device=value.st_dev,
        inode=value.st_ino,
        size=value.st_size,
        mtime_ns=value.st_mtime_ns,
        ctime_ns=value.st_ctime_ns,
    )


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class VerifiedSource:
    """Own one read-only descriptor; reads fail closed if its source changes."""

    def __init__(self, path, descriptor, signature):
        self.path, self._fd, self.signature = path, descriptor, signature
        self.cache_hit = self.stamp_written = self.closed = False
        self.bytes_hashed = 0

    def _check_current(self):
        if self.closed:
            raise ValueError("Verified source is closed")
        try:
            current = os.stat(self.path, follow_symlinks=False)
            descriptor = os.fstat(self._fd)
        except OSError as error:
            raise ValueError("Verified source changed") from error
        if (
            not stat.S_ISREG(current.st_mode)
            or _signature(current) != self.signature
            or _signature(descriptor) != self.signature
        ):
            raise ValueError("Verified source changed")

    def read_at(self, offset, length):
        """Read immutable bytes only after checking bounds and source identity."""
        if (
            type(offset) is not int
            or type(length) is not int
            or min(offset, length) < 0
            or offset + length > self.signature["size"]
        ):
            raise ValueError("Verified source read bounds differ")
        self._check_current()
        chunks, remaining = [], length
        while remaining:
            chunk = os.pread(self._fd, min(remaining, _CHUNK), offset)
            if not chunk:
                raise ValueError("Verified source changed during read")
            chunks.append(chunk)
            offset += len(chunk)
            remaining -= len(chunk)
        self._check_current()
        return b"".join(chunks)

    def read_snapshot(self, offset, length, *, max_read_bytes=2**31 - 4096):
        """Read retained immutable bytes without joining a normal complete read.

        Keep file-backed read_at chunking unchanged. A short syscall result is
        valid and accumulates until complete; identity checks bracket all reads.
        """
        if type(max_read_bytes) is not int or max_read_bytes <= 0:
            raise ValueError("Snapshot maximum read size must be a positive integer")
        if (
            type(offset) is not int
            or type(length) is not int
            or min(offset, length) < 0
            or offset + length > self.signature["size"]
        ):
            raise ValueError("Verified source read bounds differ")
        limit = min(max_read_bytes, 2**31 - 4096)
        self._check_current()
        chunks, remaining = [], length
        while remaining:
            chunk = os.pread(self._fd, min(remaining, limit), offset)
            if not chunk:
                raise ValueError("Verified source changed during snapshot read")
            chunks.append(chunk)
            offset += len(chunk)
            remaining -= len(chunk)
        self._check_current()
        if len(chunks) == 1:
            return chunks[0]
        return b"".join(chunks)

    def close(self):
        if not self.closed:
            self.closed = True
            os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _read_stamp(path):
    descriptor = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            # A stamp is tiny. Refuse unbounded reads from a corrupt cache.
            content = handle.read(16385)
        return json.loads(content) if len(content) <= 16384 else None
    except (OSError, ValueError, TypeError):
        return None
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _publish_stamp(path, record):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".verify-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_json(record))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return True
    except OSError:
        # Failure to cache may cost another SHA, never omit verification.
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def verify_source(path, *, expected_size, expected_sha256, identity, stamp_directory=None):
    """Verify an already manifest-validated payload, optionally reusing a stamp.

    Return a context-managed VerifiedSource, which the pager must retain and use
    for page reads. Reopening the path elsewhere bypasses post-admission checks.
    A disabled/unavailable/corrupt stamp always takes the full SHA path.
    """
    if type(expected_size) is not int or expected_size < 0:
        raise ValueError("Expected source length must be a nonnegative integer")
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(c not in "0123456789abcdef" for c in expected_sha256)
    ):
        raise ValueError("Expected source digest must be lowercase SHA256")
    identity_hash = hashlib.sha256(_json(identity)).hexdigest()
    path = Path(os.path.abspath(path))
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    opened = None
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("Verified source must be a regular file")
        signature = _signature(metadata)
        if signature["size"] != expected_size:
            raise ValueError("Expert source length mismatch")
        opened = VerifiedSource(path, descriptor, signature)
        opened._check_current()
        record = dict(
            schema=_SCHEMA,
            identity_sha256=identity_hash,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            stat=signature,
        )
        stamp = None
        if stamp_directory is not None:
            key = hashlib.sha256(
                _json(
                    dict(
                        path=str(path),
                        identity_sha256=identity_hash,
                        expected_size=expected_size,
                        expected_sha256=expected_sha256,
                    )
                )
            ).hexdigest()
            stamp = Path(stamp_directory) / (key + ".json")
            if _read_stamp(stamp) == record:
                opened._check_current()
                opened.cache_hit = True
                return opened
        digest = hashlib.sha256()
        offset = 0
        while offset < expected_size:
            chunk = os.pread(descriptor, min(_CHUNK, expected_size - offset), offset)
            if not chunk:
                raise ValueError("Expert source changed during verification")
            digest.update(chunk)
            offset += len(chunk)
        opened.bytes_hashed = offset
        opened._check_current()
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Expert source digest mismatch")
        if stamp is not None:
            opened.stamp_written = _publish_stamp(stamp, record)
        opened._check_current()
        return opened
    except BaseException:
        if opened is None:
            os.close(descriptor)
        else:
            opened.close()
        raise
