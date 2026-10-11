"""The baseline campaign on one machine, with nobody watching it.

    campaign.py start MACHINE   lay out the work and start the workers in the background
    campaign.py status          where it stands
    campaign.py stop            the workers stop after their current dataset
    campaign.py methods         the baselines the campaign runs (setup.sh installs these)

The work is every baseline, and each of its variants, on every dataset it applies to. One worker per GPU and CPU
workers of 8 threads take the next line they can run from one shared list, so a fast worker never waits for a slow one.
Starting again after a stop or a reboot is safe: imbench skips the cases that have their row and their image.
Rows go to results/MACHINE/, previews and logs under the work folder (IMBENCH_HOME, default ../imbench-work)."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("IMBENCH_HOME", REPOSITORY.parent / "imbench-work"))
QUEUE = WORK / "queue"
for k, v in {"IMBENCH_DATA": "data", "IMBENCH_WORK": "tmp", "TMPDIR": "tmp", "IMBENCH_PREVIEWS": "previews"}.items():
    os.environ.setdefault(k, str(WORK / v))
sys.path.insert(0, str(REPOSITORY))
from imbench.corpus import datasets, results  # noqa: E402
from imbench.run import METHODS, applies  # noqa: E402

THREADS, TIMEOUT = 8, {"gpu": 1800, "cpu": 3600}
IMBENCH = str(REPOSITORY / ".venv" / "bin" / "imbench")


def plan() -> list[str]:
    present = {p.name for p in Path(os.environ["IMBENCH_DATA"]).iterdir()}  # a dataset the copy does not hold is not run
    lines = []
    for name in sorted(p.parent.name for p in METHODS.glob("*/method.json")):
        info = json.loads((METHODS / name / "method.json").read_text())
        if info.get("board") is False:  # IMPACT-Reg's presets are tuned and run apart
            continue
        for method in [name, *(f"{name}@{v}" for v in info.get("variants", {}))]:
            lines += [f"{info['device']} {method} {d}" for d in datasets() if d in present and applies(method, d)]
    return lines


def take(device: str) -> list[str] | None:
    with open(QUEUE / "todo", "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if line.split()[0] == device:
                f.seek(0), f.truncate(), f.write("".join(x + "\n" for x in lines[:i] + lines[i + 1:]))
                return line.split()[1:]
    return None


def work(name: str, gpu: str) -> None:
    device = "cpu" if gpu == "cpu" else "gpu"
    if device == "cpu":
        os.nice(5)
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS)}
    machine = (QUEUE / "machine").read_text().strip()
    with open(QUEUE / f"{name}.log", "a") as log:
        say = lambda text: print(time.strftime("%F %T"), text, file=log, flush=True)
        while not (QUEUE / "STOP").exists() and (job := take(device)):
            method, dataset = job
            try:  # once a method: its field follows the benchmark's convention on this machine
                os.close(os.open(QUEUE / f"checked_{method.split('@')[0]}", os.O_CREAT | os.O_EXCL))
                with open(QUEUE / f"check_{method.split('@')[0]}.log", "w") as out:
                    code = subprocess.run([IMBENCH, "check", method, *(["--gpu", gpu] if device == "gpu" else [])],
                                          env=env, stdout=out, stderr=out).returncode
                say(f"check {method} exit {code}")
            except FileExistsError:
                pass
            start = time.time()
            with open(QUEUE / f"{name}.last", "w") as out:
                code = subprocess.run([IMBENCH, "run", method, dataset, "--gpu", gpu, "--machine", machine, "--timeout",
                                       str(TIMEOUT[device]), "--images"], env=env, stdout=out, stderr=out).returncode
            rows = json.loads((results() / machine / method / f"{dataset}.json").read_text()) \
                if (results() / machine / method / f"{dataset}.json").exists() else []
            say(f"{method} {dataset} exit {code}, {time.time() - start:.0f} s, {len(rows)} rows, "
                f"{sum('error' in r for r in rows)} failed")
        say("done")


def alive(name: str) -> bool:
    try:
        os.kill(int((QUEUE / f"{name}.pid").read_text()), 0)
        return True
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False


def workers() -> list[str]:
    return sorted(p.stem for p in QUEUE.glob("*.pid"))


def start(machine: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if running := [w for w in workers() if alive(w)]:
        raise SystemExit(f"already running: {' '.join(running)} (campaign.py stop, then start again once they are done)")
    for p in [*QUEUE.glob("*.pid"), QUEUE / "STOP"]:
        p.unlink(missing_ok=True)
    (QUEUE / "machine").write_text(machine + "\n")
    (QUEUE / "todo").write_text("".join(line + "\n" for line in plan()))
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
    cpus = max(1, ((os.cpu_count() or THREADS) - 4 * gpus) // THREADS)  # each GPU worker keeps 4 cores for itself
    for name, gpu in [*((f"gpu{i}", str(i)) for i in range(gpus)), *((f"cpu{i}", "cpu") for i in range(cpus))]:
        p = subprocess.Popen([sys.executable, __file__, "work", name, gpu], start_new_session=True, cwd=REPOSITORY,
                             stdout=subprocess.DEVNULL, stderr=open(QUEUE / f"{name}.err", "a"))
        (QUEUE / f"{name}.pid").write_text(str(p.pid))
    print(f"{gpus} GPU and {cpus} CPU workers on {sum(1 for _ in open(QUEUE / 'todo'))} lines; campaign.py status")


def status() -> None:
    todo = (QUEUE / "todo").read_text().splitlines() if (QUEUE / "todo").exists() else []
    print(f"left: {sum(x.startswith('gpu') for x in todo)} GPU lines, {sum(x.startswith('cpu') for x in todo)} CPU lines")
    for w in workers():
        last = (QUEUE / f"{w}.log").read_text().splitlines()[-1:] if (QUEUE / f"{w}.log").exists() else ["started"]
        print(f"{w:6s} {'running' if alive(w) else 'stopped':8s} {last[0] if last else ''}")
    print(subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout, end="")


if __name__ == "__main__":
    command, *rest = sys.argv[1:] or ["status"]
    if command == "methods":
        print(*sorted({line.split()[1].split("@")[0] for line in plan()}), sep="\n")
    elif command == "stop":
        (QUEUE / "STOP").touch()
    else:
        {"start": start, "status": status, "work": work}[command](*rest)
