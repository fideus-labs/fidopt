"""Upload verified corpus splits to the private Hugging Face layout.

FIDOPT_DATA=/path/to/test FIDOPT_DEV=/path/to/development \
    python datasets/upload_hf.py Dataset [Dataset ...]
"""
import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationDelete, HfApi
from huggingface_hub.hf_api import RepoFile, RepoFolder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fidopt.build import verify
from fidopt.corpus import descriptor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--repo", default="fideus-labs/fidopt")
    parser.add_argument("--split", choices=("test", "development", "both"), default="both")
    args = parser.parse_args()
    api = HfApi()
    test_root = Path(os.environ["FIDOPT_DATA"])
    dev_root = Path(os.environ["FIDOPT_DEV"])
    if not api.repo_info(args.repo, repo_type="dataset").private:
        raise SystemExit("The corpus destination must be a private dataset repository")
    for name in args.datasets:
        info = descriptor(name)
        if "from" in info or info.get("use") not in {"open", "non-commercial"} or "-ND" in info.get("spdx", ""):
            print(f"{name}: derived or not permitted for private upload", flush=True)
            continue
        test = test_root / name
        if not test.exists():
            print(f"{name}: test data not built", flush=True)
            continue
        if sum(p.stat().st_size for p in test.rglob("*") if p.is_file()) > 20_000_000_000:
            print(f"{name}: test data above 20 GB, kept on the reference machine", flush=True)
            continue
        for split, root, key, dev in (
            ("test", test_root, "cases", False),
            ("development", dev_root, "development", True),
        ):
            if args.split not in ("both", split):
                continue
            folder = root / name
            names = info[key]
            if not names or not all((folder / case).is_dir() for case in names):
                print(f"{name}/{split}: pending local build", flush=True)
                continue
            os.environ["FIDOPT_DATA"] = str(root)
            if not verify(name, dev):
                raise SystemExit(f"{name}/{split}: checksum verification failed")
            prefix = f"{name}/{split}"
            commit = api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=folder,
                                       path_in_repo=prefix, allow_patterns=[f"{case}/**" for case in names],
                                       commit_message=f"{name}: verified {split} cases")
            entries = list(api.list_repo_tree(args.repo, repo_type="dataset", path_in_repo=prefix,
                                              revision=commit.oid))
            remote = {e.path.removeprefix(prefix + "/") for e in entries if isinstance(e, RepoFolder)}
            if not set(names) <= remote:
                raise SystemExit(f"{name}/{split}: uploaded case inventory incomplete")
            stale = remote - set(names)
            deletes = [CommitOperationDelete(path_in_repo=f"{prefix}/{case}", is_folder=True)
                       for case in sorted(stale)]
            deletes += [CommitOperationDelete(path_in_repo=e.path) for e in entries
                        if isinstance(e, RepoFile) and e.path == f"{prefix}/PENDING.md"]
            if deletes:
                api.create_commit(repo_id=args.repo, repo_type="dataset", operations=deletes,
                                  commit_message=f"{name}: remove superseded {split} cases")
            print(f"{name}/{split}: {len(names)} verified cases uploaded", flush=True)


if __name__ == "__main__":
    main()
