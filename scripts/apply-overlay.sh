#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Purpose: Copy the model and native changes into the matching tt-metal source tree.
# Usage:   scripts/apply-overlay.sh [--dry-run] [CHECKOUT]. Defaults to TT_METAL_HOME
#          or ~/tt-metal. Reports file counts and exits nonzero on a mismatch.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
exec python3 - "$root" "$@" <<'PY'
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

BASE = "cf6ec3d1285cc385c02eec04be3879134770f9ff"
package = Path(sys.argv.pop(1))
parser = argparse.ArgumentParser(prog="scripts/apply-overlay.sh")
parser.add_argument("checkout", nargs="?", type=Path, default=Path(os.environ.get("TT_METAL_HOME") or Path.home() / "tt-metal"))
parser.add_argument("--dry-run", action="store_true", help="check the base and all files without writing")
args = parser.parse_args()
tree = args.checkout.expanduser().resolve()
if not (tree / "cmake/version.cmake").is_file() or not (tree / "ttnn/CMakeLists.txt").is_file():
    sys.exit(f"Expected a tt-metal source tree at {tree}")

# git archive substitutes the full commit ID in version.cmake. Never fall back
# to the archive marker for a checkout with missing or inconsistent Git metadata.
if (tree / ".git").exists() or (tree / ".git").is_symlink():
    revision = subprocess.check_output(
        ["git", "-C", str(tree), "rev-parse", "--verify", "HEAD^{commit}"], text=True
    ).strip()
else:
    version = (tree / "cmake/version.cmake").read_text()
    match = re.search(r'^\s*set\(fallbackSha "([0-9a-f]{40})"\)', version, re.M)
    revision = match[1] if match else "unknown"
if revision != BASE:
    sys.exit(f"Expected tt-metal {BASE}, found {revision}. No files copied.")


def blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


# The full-index Git diff doubles as the file list. This excludes local build
# products and lets us reject a dirty destination before replacing any files.
patch = package / "patches/0001-deepseek-v41-blackhole.patch"
if not patch.is_file():
    sys.exit(f"Missing {patch.name}. Keep the patches directory beside the overlay.")
diff = patch.read_bytes()
headers = re.findall(
    rb"^diff --git a/([^\s]+) b/\1\n(?:new file mode 100644\n)?"
    rb"index ([0-9a-f]{40})\.\.([0-9a-f]{40})(?: 100644)?$",
    diff, re.M,
)
if not headers or not diff.startswith(b"diff --git ") or len(headers) != diff.count(b"\ndiff --git ") + 1:
    sys.exit("Missing or invalid overlay file list")
pending = []
for name, before, after in headers:
    rel = Path(name.decode())
    if rel.is_absolute() or ".." in rel.parts or rel.parts[0] not in {"models", "ttnn", "tt_metal"}:
        sys.exit(f"Unexpected overlay path {rel}")
    source = package / "overlay" / rel
    target = tree / rel
    if source.resolve() != source or not source.is_file() or blob(source) != after.decode():
        sys.exit(f"Overlay and patch differ for {rel}. No files copied.")
    if target.resolve() != target or (target.exists() and not target.is_file()):
        sys.exit(f"Refusing to replace a link or non-file at {rel}")
    current = blob(target) if target.exists() else "0" * 40
    if current == after.decode():
        continue
    if current != before.decode():
        sys.exit(f"Local changes or missing base file at {rel}. No files copied.")
    pending.append((source, target))

if not args.dry_run:
    for source, target in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            temp = Path(stage) / target.name
            temp.write_bytes(source.read_bytes())
            temp.chmod(0o644)
            temp.replace(target)
action = "would copy" if args.dry_run else "copied"
print(f"tt-metal {BASE} at {tree}")
print(f"{len(headers)} files checked, {action} {len(pending)}, {len(headers) - len(pending)} already present")
PY
