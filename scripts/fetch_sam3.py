#!/usr/bin/env python
"""Resolve $(SAM3_CKPT) to a file on disk, downloading it from the gated HF repo if absent.

The weights are not redistributed, but they are fetchable: `facebook/sam3.1` and `facebook/sam3`
are gated repos that a licence acceptance plus a cached HF token opens. So `make ckpt` downloads
rather than printing instructions and failing.

The repo is derived from the checkpoint's basename, using the same mapping as
`sam3.download_ckpt_from_hf` — `sam3.1_multiplex.pt` -> `facebook/sam3.1`, `sam3.pt` ->
`facebook/sam3`. An unrecognised basename fails rather than guessing at a repo.

The bytes land in the HuggingFace cache and $(SAM3_CKPT) is symlinked at them, which keeps the
cache the single source of truth (as with scripts/resolve_llm.py) instead of a second ~3 GB copy.

Run standalone: scripts/fetch_sam3.py --ckpt checkpoints/sam3.1_multiplex.pt [--no-download]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

GIB = 1024**3
DISK_HEADROOM = 1.15

# Mirrors sam3/model_builder.py `download_ckpt_from_hf`. Keep in sync with the pinned submodule.
REPOS = {
    "sam3.1_multiplex.pt": "facebook/sam3.1",
    "sam3.pt": "facebook/sam3",
}


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def gated_hint(repo: str) -> str:
    return (
        f"{repo} is gated. Accept the SAM License at https://huggingface.co/{repo}, then "
        "authenticate with `hf auth login` (or export HF_TOKEN) and retry."
    )


def remote_size(repo: str, filename: str) -> int:
    """One metadata call, no weights."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        meta = get_hf_file_metadata(hf_hub_url(repo_id=repo, filename=filename))
    except GatedRepoError:
        die(gated_hint(repo))
    except RepositoryNotFoundError:
        die(f"{repo} does not exist on the Hub (or needs a token to be visible).")
    return meta.size or 0


def check_disk(size: int, cache_dir: str) -> None:
    need = int(size * DISK_HEADROOM)
    free = shutil.disk_usage(cache_dir).free
    print(f"  disk      need {need / GIB:.1f} GiB (1.15x), free {free / GIB:.1f} GiB on {cache_dir}")
    if need > free:
        die(f"not enough space: need {need / GIB:.1f} GiB, have {free / GIB:.1f} GiB.")


def link(cached: str, dest: str) -> None:
    """Point dest at the cached blob. A stale link or file at dest is replaced, not appended to."""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.islink(dest) or os.path.exists(dest):
        os.remove(dest)
    os.symlink(os.path.realpath(cached), dest)


def resolve_ckpt(dest: str, *, allow_download: bool = True) -> str:
    """Return a path to the SAM3 checkpoint, downloading it if `dest` is absent."""
    dest = os.path.expanduser(dest)
    if os.path.isfile(dest):  # follows symlinks: a dangling one is False and refetches
        print(f"found     {dest} ({os.path.getsize(dest) / GIB:.1f} GiB)")
        return dest

    name = os.path.basename(dest)
    repo = REPOS.get(name)
    if repo is None:
        die(
            f"cannot infer a HuggingFace repo for {name}. Known checkpoints: "
            f"{', '.join(REPOS)}. Place the file at {dest} by hand, or set SAM3_CKPT to one of "
            "those names."
        )

    if not allow_download:
        die(
            f"{dest} is missing and downloads are disabled (SAM3_ALLOW_DOWNLOAD=0). Run "
            "`make ckpt` with downloads enabled, or place the file there by hand."
        )

    print(f"missing   {dest} — fetching {name} from {repo}")
    print("  licence   SAM License (not Apache-2.0) — see thirdparty_lib/MANIFEST.md")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.errors import GatedRepoError

    size = remote_size(repo, name)
    print(f"  weights   {size / GIB:.1f} GiB")
    os.makedirs(HF_HUB_CACHE, exist_ok=True)
    check_disk(size, HF_HUB_CACHE)
    print(f"downloading {repo}/{name} -> {HF_HUB_CACHE}")
    try:
        cached = hf_hub_download(repo_id=repo, filename=name)
    except GatedRepoError:
        die(gated_hint(repo))
    link(cached, dest)
    print(f"linked    {dest} -> {os.path.realpath(cached)}")
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", required=True, help="path the checkpoint must exist at")
    p.add_argument(
        "--no-download",
        action="store_true",
        help="require the checkpoint to be present already (air-gapped / CI)",
    )
    a = p.parse_args()
    resolve_ckpt(a.ckpt, allow_download=not a.no_download)


if __name__ == "__main__":
    main()
