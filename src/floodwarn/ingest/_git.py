"""Shallow sparse clones of public GitHub archives.

`git clone --depth 1 --filter=blob:none --sparse` + `sparse-checkout set <path>`
fetches only the files under <path>, in one batched request (seconds). Avoid
`git checkout <rev> -- <path>` on a blob-filtered clone: it fetches files one
by one and can take hours for the 60k-file gauge archive.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def sparse_clone(repo: str, branch: str, subpath: str, dest: Path) -> Path:
    env = {"GIT_LFS_SKIP_SMUDGE": "1"}
    import os
    env = {**os.environ, **env}
    if (dest / ".git").exists():
        import shutil, stat
        def _force(func, path, _):            # Windows marks git objects read-only
            os.chmod(path, stat.S_IWRITE); func(path)
        shutil.rmtree(dest, onerror=_force)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                    "--branch", branch, repo, str(dest)], check=True, env=env)
    rev = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True,
                         capture_output=True, text=True).stdout.strip()
    (dest / ".floodwarn_rev").write_text(rev + "\n")   # records the exact snapshot used
    return dest / subpath
