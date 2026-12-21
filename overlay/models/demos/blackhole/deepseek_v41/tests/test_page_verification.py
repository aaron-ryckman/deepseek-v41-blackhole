"""Pure-CPU verification stamps; caller retains manifest/geometry validation."""

import hashlib
import json
import os

import pytest

from models.demos.blackhole.deepseek_v41.tt.page_verification import verify_source


def source(tmp_path, payload=b"validated expert bytes"):
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)
    return path, dict(
        expected_size=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        identity={"format": 1, "checkpoint": "fixture", "manifest_sha256": "manifest-a"},
        stamp_directory=tmp_path / "stamps",
    )


def test_unchanged_reopen_skips_payload_hash_and_reads_verified_descriptor(tmp_path):
    path, options = source(tmp_path)
    with verify_source(path, **options) as first:
        assert not first.cache_hit
        assert first.read_at(2, 5) == path.read_bytes()[2:7]
    with verify_source(path, **options) as second:
        assert second.cache_hit and second.bytes_hashed == 0
        assert second.read_at(0, options["expected_size"]) == path.read_bytes()
    assert second.closed


def test_changed_content_same_size_and_restored_mtime_refuses(tmp_path):
    path, options = source(tmp_path)
    with verify_source(path, **options):
        pass
    before = path.stat()
    path.write_bytes(b"!" * options["expected_size"])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="digest"):
        verify_source(path, **options)


def test_identity_or_manifest_changes_force_full_verification(tmp_path):
    path, options = source(tmp_path)
    with verify_source(path, **options):
        pass
    changed = dict(options, identity=dict(options["identity"], manifest_sha256="manifest-b"))
    with verify_source(path, **changed) as opened:
        assert not opened.cache_hit and opened.bytes_hashed == options["expected_size"]


def test_post_admission_mutation_and_atomic_replacement_fail_before_read(tmp_path):
    path, options = source(tmp_path)
    with verify_source(path, **options) as opened:
        replacement = tmp_path / "replacement.bin"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        with pytest.raises(ValueError, match="changed"):
            opened.read_at(0, 1)
    with verify_source(path, **options) as reopened:
        assert not reopened.cache_hit
        path.write_bytes(b"x" * options["expected_size"])
        with pytest.raises(ValueError, match="changed"):
            reopened.read_at(0, 1)


def test_bad_digest_never_publishes_stamp_and_length_fails(tmp_path):
    path, options = source(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        verify_source(path, **dict(options, expected_sha256="0" * 64))
    assert not list(options["stamp_directory"].glob("*.json"))
    with pytest.raises(ValueError, match="length"):
        verify_source(path, **dict(options, expected_size=options["expected_size"] + 1))


def test_corrupt_stamp_and_unwritable_cache_fall_back_to_full_hash(tmp_path):
    path, options = source(tmp_path)
    with verify_source(path, **options):
        pass
    for stamp in options["stamp_directory"].glob("*.json"):
        stamp.write_text("{unfinished")
    with verify_source(path, **options) as opened:
        assert not opened.cache_hit and opened.bytes_hashed == options["expected_size"]
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("block")
    with verify_source(path, **dict(options, stamp_directory=blocked)) as opened:
        assert not opened.cache_hit and not opened.stamp_written
        assert opened.read_at(0, 2) == b"va"


def test_bounds_closed_descriptor_and_symlinks_refuse(tmp_path):
    path, options = source(tmp_path)
    with verify_source(path, **options) as opened:
        for offset, length in ((-1, 1), (0, -1), (options["expected_size"], 1), (True, 1)):
            with pytest.raises(ValueError):
                opened.read_at(offset, length)
    with pytest.raises(ValueError, match="closed"):
        opened.read_at(0, 1)
    link = tmp_path / "link.bin"
    link.symlink_to(path)
    with pytest.raises((ValueError, OSError)):
        verify_source(link, **options)


def test_stamp_hit_does_not_read_payload_bytes_and_schema_change_rehashes(tmp_path, monkeypatch):
    path, options = source(tmp_path)
    with verify_source(path, **options):
        pass
    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", lambda *args: pytest.fail("stamp hit read payload"))
        with verify_source(path, **options) as opened:
            assert opened.cache_hit
    for stamp in options["stamp_directory"].glob("*.json"):
        record = json.loads(stamp.read_text())
        record["schema"] += 1
        stamp.write_text(json.dumps(record))
    with verify_source(path, **options) as opened:
        assert not opened.cache_hit and opened.bytes_hashed == options["expected_size"]


def test_mutation_during_hash_or_read_is_detected_and_descriptor_closed(tmp_path, monkeypatch):
    path, options = source(tmp_path)
    real_pread = os.pread
    descriptors = []

    def mutate(descriptor, count, offset):
        descriptors.append(descriptor)
        result = real_pread(descriptor, count, offset)
        path.write_bytes(b"!" * options["expected_size"])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", mutate)
        with pytest.raises(ValueError, match="changed"):
            verify_source(path, **options)
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
    assert not list(options["stamp_directory"].glob("*.json"))
    path.write_bytes(b"validated expert bytes")
    with verify_source(path, **options) as opened:
        with monkeypatch.context() as patch:
            patch.setattr(os, "pread", mutate)
            with pytest.raises(ValueError, match="changed"):
                opened.read_at(0, 3)


def test_failed_publication_is_safe_and_leaves_no_temporary_files(tmp_path, monkeypatch):
    path, options = source(tmp_path)

    def fail(*args):
        raise OSError("injected publication failure")

    monkeypatch.setattr(os, "replace", fail)
    with verify_source(path, **options) as opened:
        assert not opened.cache_hit and not opened.stamp_written
        assert opened.read_at(0, 2) == b"va"
    assert list(options["stamp_directory"].iterdir()) == []


def test_concurrent_atomic_stamps_remain_readable(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path, options = source(tmp_path)

    def opened_once(_):
        with verify_source(path, **options) as opened:
            return opened.read_at(0, options["expected_size"])

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert all(value == path.read_bytes() for value in workers.map(opened_once, range(12)))
    with verify_source(path, **options) as opened:
        assert opened.cache_hit
    assert len(list(options["stamp_directory"].glob("*.json"))) == 1
    assert not list(options["stamp_directory"].glob(".verify-*"))


@pytest.mark.parametrize("size,digest", [(True, "0" * 64), (-1, "0" * 64), (1, "oops"), (1, "A" * 64)])
def test_invalid_expected_metadata_refuses_before_open(tmp_path, monkeypatch, size, digest):
    monkeypatch.setattr(os, "open", lambda *args: pytest.fail("invalid contract opened source"))
    with pytest.raises(ValueError):
        verify_source(tmp_path / "unused.bin", expected_size=size, expected_sha256=digest, identity={})


def test_nonregular_source_and_stamp_cannot_block_on_open(tmp_path, monkeypatch):
    path, options = source(tmp_path)
    real_open = os.open

    def require_nonblocking(name, flags, *args, **kwargs):
        if str(name).endswith((".bin", ".json")):
            assert flags & os.O_NONBLOCK
        return real_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", require_nonblocking)
    with verify_source(path, **options):
        pass
    stamp = next(options["stamp_directory"].glob("*.json"))
    stamp.unlink()
    os.mkfifo(stamp)
    with verify_source(path, **options) as opened:
        assert not opened.cache_hit
    pipe = tmp_path / "pipe.bin"
    os.mkfifo(pipe)
    with pytest.raises(ValueError, match="regular"):
        verify_source(pipe, **options)


def test_snapshot_full_read_returns_exact_immutable_syscall_object(tmp_path, monkeypatch):
    path, options = source(tmp_path)
    with verify_source(path, **options) as opened:
        original = os.pread
        received = []

        def read(fd, length, offset):
            assert fd == opened._fd
            result = original(fd, length, offset)
            received.append(result)
            return result

        monkeypatch.setattr(os, "pread", read)
        actual = opened.read_snapshot(0, options["expected_size"])
        assert type(actual) is bytes and actual is received[0] and len(received) == 1


@pytest.mark.parametrize("maximum", [1, 3, 4096, 10**100])
def test_snapshot_short_reads_reconstruct_and_bound_requests(tmp_path, monkeypatch, maximum):
    path, options = source(tmp_path)
    with verify_source(path, **options) as opened:
        original = os.pread

        def short(fd, length, offset):
            assert 0 < length <= min(maximum, 2**31 - 4096)
            return original(fd, min(length, 3), offset)

        monkeypatch.setattr(os, "pread", short)
        assert opened.read_snapshot(0, options["expected_size"], max_read_bytes=maximum) == path.read_bytes()
        for invalid in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="positive integer"):
                opened.read_snapshot(0, 1, max_read_bytes=invalid)


@pytest.mark.parametrize("replacement", [False, True])
def test_snapshot_postread_source_change_refuses(tmp_path, monkeypatch, replacement):
    path, options = source(tmp_path)
    with verify_source(path, **options) as opened:
        original = os.pread

        def mutate(fd, length, offset):
            result = original(fd, length, offset)
            if replacement:
                other = tmp_path / "replacement"
                other.write_bytes(result)
                other.replace(path)
            else:
                path.write_bytes(b"!" * options["expected_size"])
            return result

        monkeypatch.setattr(os, "pread", mutate)
        with pytest.raises(ValueError, match="changed"):
            opened.read_snapshot(0, options["expected_size"])


def test_snapshot_refuses_preexisting_mutation_before_syscall_and_rejects_eof(tmp_path, monkeypatch):
    path, options = source(tmp_path)
    with verify_source(path, **options) as opened:
        with monkeypatch.context() as patch:
            patch.setattr(os, "pread", lambda *args: b"")
            with pytest.raises(ValueError, match="snapshot read"):
                opened.read_snapshot(0, options["expected_size"])
        path.write_bytes(b"!" * options["expected_size"])
        with monkeypatch.context() as patch:
            patch.setattr(os, "pread", lambda *args: pytest.fail("read before source validation"))
            with pytest.raises(ValueError, match="changed"):
                opened.read_snapshot(0, options["expected_size"])
