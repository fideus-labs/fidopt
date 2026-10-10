"""imbench: build and verify the corpus, run or score a method, check its convention, print or publish the boards."""
import argparse
import os
import socket
import sys
from pathlib import Path

from . import __version__
from .corpus import datasets


def main() -> None:
    parser = argparse.ArgumentParser(prog="imbench", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    machine = os.environ.get("IMBENCH_MACHINE", socket.gethostname())

    p = commands.add_parser("build", help="Build a dataset's cases of the corpus from a prepared folder.")
    p.add_argument("dataset", choices=datasets())
    p.add_argument("--from", dest="source", type=Path, required=True, help="the folder that holds one folder per case")
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--record", action="store_true", help="write the dataset's checksums into the repository")
    p.add_argument("--dev", action="store_true", help="the dataset's development pairs instead, into $IMBENCH_DEV")

    p = commands.add_parser("draw", help="Draw a dataset's test cases with its descriptor's seed, and write them into it.")
    p.add_argument("dataset", choices=datasets())
    p.add_argument("--from", dest="source", type=Path, required=True, help="the folder that holds one folder per case")

    p = commands.add_parser("verify", help="Check the corpus against the repository's checksums.")
    p.add_argument("dataset", nargs="*", help="default: every dataset")

    p = commands.add_parser("run", help="Run a method on a dataset's cases and score it.")
    p.add_argument("method", help="methods/<name>, <name>@<variant>, or identity")
    p.add_argument("dataset", choices=datasets())
    p.add_argument("--case", action="append", help="these cases instead of the dataset's test cases (repeatable)")
    p.add_argument("--gpu", default="0", help="the GPU the method may use, or 'cpu' (default: 0)")
    p.add_argument("--machine", default=machine, help=f"results/<machine>/ (default: $IMBENCH_MACHINE or {machine})")
    p.add_argument("--timeout", type=float, default=3600, help="seconds a case may take (default: 3600)")
    p.add_argument("--images", action="store_true",
                   help="also run again the cases whose preview image is missing in $IMBENCH_PREVIEWS, and replace their row")

    p = commands.add_parser("score", help="Score fields computed elsewhere: accuracy only, results/submitted/.")
    p.add_argument("name", help="the name of the method on the boards")
    p.add_argument("dataset", choices=datasets())
    p.add_argument("--fields", type=Path, required=True, help="the folder that holds one <case>.nii.gz per test case")
    p.add_argument("--voxels", action="store_true",
                   help="the files are Learn2Reg displacements, in voxels along the index axes")

    commands.add_parser("mcp", help="Serve the benchmark to agents over MCP (stdio).")

    p = commands.add_parser("check", help="Check a method's field convention on a synthetic pair, or on a case.")
    p.add_argument("method")
    p.add_argument("--on", nargs=2, metavar=("DATASET", "CASE"),
                   help="on this case of the corpus instead: the real scorer under wrong readings of the field")
    p.add_argument("--gpu", default="", help="the GPU the method may use (default: none)")

    p = commands.add_parser("tune", help="Compare settings of a method on a family's development pairs.")
    p.add_argument("method")
    p.add_argument("--family", required=True, help="a family of datasets/families.json")
    p.add_argument("--try", dest="tries", action="append", required=True, metavar="LABEL=SETTINGS",
                   help="a setting to compare, given to the adapter as IMBENCH_SETTINGS (repeatable)")
    p.add_argument("--gpu", default="0", help="the GPU the method may use, or 'cpu' (default: 0)")
    p.add_argument("--timeout", type=float, default=1800, help="seconds a pair may take (default: 1800)")

    p = commands.add_parser("table", help="Print the boards of these datasets from the results.")
    p.add_argument("dataset", nargs="*", help="default: every dataset that has results")
    p.add_argument("--track", help="the board of this track of datasets/tracks.json instead")
    p.add_argument("--parity", action="store_true",
                   help="Learn2Reg tasks: check the zero field against the organisers' zero-displacement submission")

    p = commands.add_parser("site", help="Write the boards as a static site.")
    p.add_argument("out", type=Path, help="the folder to write index.html into")
    p.add_argument("--serve", type=int, metavar="PORT", help="then serve it on http://127.0.0.1:PORT until interrupted")

    a = parser.parse_args()
    if a.command == "build":
        from .build import build
        from .corpus import descriptor
        if a.dev:
            if a.record:
                raise SystemExit("--record writes the test pairs' checksums: not with --dev")
            from .tune import development
            os.environ["IMBENCH_DATA"] = str(development())
        info = descriptor(a.dataset)
        layout = info.get("development_source", {}).get("layout") if a.dev else None
        build(a.dataset, a.source, info["development"] if a.dev else a.case, a.record, layout)
    elif a.command == "tune":
        from .tune import tune
        tune(a.method, a.family, dict(t.split("=", 1) for t in a.tries), a.gpu, a.timeout)
    elif a.command == "draw":
        import json
        from .corpus import REPOSITORY, descriptor, draw
        info = descriptor(a.dataset)
        info["cases"] = draw(a.dataset, [p.name for p in a.source.iterdir() if p.is_dir()])
        (REPOSITORY / "datasets" / a.dataset / "dataset.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
        print(*info["cases"], sep="\n")
    elif a.command == "verify":
        from .build import verify
        sys.exit(0 if all([verify(d) for d in a.dataset or datasets()]) else 1)
    elif a.command == "run":
        from .run import run
        run(a.method, a.dataset, a.case, a.gpu, "none" if a.method == "identity" else a.machine, a.timeout, images=a.images)
    elif a.command == "score":
        from .run import run
        run(a.name, a.dataset, None, "cpu", "submitted", 0, a.fields, a.voxels)
    elif a.command == "table":
        from . import tables
        from .corpus import REPOSITORY, descriptor
        names = a.dataset or [d for d in datasets() if any((REPOSITORY / "results").glob(f"*/*/{d}.json"))]
        if a.parity:
            sys.exit(0 if all([tables.parity(d) for d in names if "official" in descriptor(d)]) else 1)
        if a.track:
            tables.show_track(a.track)
        for name in [] if a.track else names:
            tables.show(name)
    elif a.command == "site":
        from .site import build
        print(build(a.out), flush=True)
        if a.serve:
            import functools
            import http.server
            handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(a.out))
            with http.server.ThreadingHTTPServer(("127.0.0.1", a.serve), handler) as server:
                print(f"http://127.0.0.1:{a.serve}", flush=True)
                server.serve_forever()
    elif a.command == "mcp":
        from .mcp import serve
        serve()
    elif a.command == "check":
        from .check import check, check_on
        sys.exit(0 if (check_on(a.method, *a.on, a.gpu) if a.on else check(a.method, a.gpu)) else 1)


if __name__ == "__main__":
    main()
