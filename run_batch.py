"""Run each CSV row in a separate process. See python run_batch.py --help."""
import argparse
import ast
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from batch_settings import PROJECT, SCRIPT, assignments, generate, prepare, read_cases, write_csv

# ---------------------- BATCH SETTING ------------------------------------
case_csv = PROJECT / "cases.csv"
config_path = PROJECT / "config.yml"
parallel = 2                  # Concurrent cases. Use 1 if memory is limited.
threads = 4                   # Threads per case. A CSV threads value takes precedence.
skip_completed = True
continue_on_error = True
random_count = 0              # Use 0 for CSV input or a positive number to generate random cases.
random_seed = 42
random_shape = "rectangle"    # rectangle / circle
random_prefix = "RAND"


def options(source):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=case_csv)
    p.add_argument("--config", type=Path, default=config_path)
    p.add_argument("--output-root", type=Path,
                   default=Path(ast.literal_eval(assignments(source)["output_root"])))
    p.add_argument("--parallel", type=int, default=parallel)
    p.add_argument("--threads", type=int, default=threads)
    p.add_argument("--only", nargs="+", help="Space-separated case directory names to run")
    p.add_argument("--check", action="store_true", help="Initialize selected cases and exit")
    p.add_argument("--skip-completed", action=argparse.BooleanOptionalAction, default=skip_completed)
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=continue_on_error)
    p.add_argument("--random", type=int, default=random_count, metavar="N")
    p.add_argument("--shape", choices=("rectangle", "circle"), default=random_shape)
    p.add_argument("--seed", type=int, default=random_seed)
    p.add_argument("--prefix", default=random_prefix)
    p.add_argument("--generate-only", type=Path, help="Write random cases to a new CSV file and exit")
    a = p.parse_args()
    if min(a.parallel, a.threads) < 1 or a.random < 0 or (a.generate_only and not a.random):
        p.error("parallel, threads and generation count must be positive")
    if not re.fullmatch(r"[\w-]+", a.prefix):
        p.error("Invalid prefix")
    return a


def stamp():
    return datetime.now().isoformat(timespec="seconds")


def progress(path):
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        times = re.findall(rb"Time ([\d.eE+-]+) s output", stream.read())
    return times[-1].decode() if times else "0"


def execute(args, root, log, statuses, signatures, check):
    queue = [name for name, row in statuses.items() if row["status"] == "waiting"]
    active = {}
    failed = False
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(PROJECT), os.getenv("PYTHONPATH")))))
    status_file = log / "calculation_status.csv"

    def report():
        temp = status_file.with_suffix(".tmp")
        write_csv(temp, list(statuses.values()))
        temp.replace(status_file)

    report()
    try:
        while active or queue:
            while queue and len(active) < args.parallel:
                name = queue.pop(0)
                work = log / name
                cmd = [sys.executable, "-u", str(work / SCRIPT.name),
                       "--config", str(work / "config.yml"), "--output-root", str(work)]
                if check:
                    cmd.append("--check-case")
                with (work / ("check.log" if check else "run.log")).open("w") as stream:
                    proc = subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                active[name] = (proc, time.monotonic())
                state = "checking" if check else "running"
                statuses[name].update(status=state, started=stamp(), finished="", elapsed_s=0)
                print(name, state, flush=True)
            for name, (proc, start) in list(active.items()):
                work = log / name
                folder = work / name
                row = statuses[name]
                row.update(elapsed_s=round(time.monotonic() - start, 2),
                           time_s=progress(folder / "simulation.log"))
                code = proc.poll()
                if code is None:
                    continue
                del active[name]
                row.update(finished=stamp(), exit_code=code)
                if code:
                    row["status"] = "invalid" if check else "failed"
                    failed = True
                    if not check and not args.continue_on_error:
                        queue.clear()
                elif check:
                    row["status"] = "checked"
                else:
                    shutil.copy2(work / "case_parameters.csv", folder)
                    (folder / ".batch_completed").write_text(signatures[name], encoding="ascii")
                    if (root / name).exists():
                        raise FileExistsError(root / name)
                    folder.rename(root / name)
                    row["status"] = "completed"
                print(name, row["status"], flush=True)
            report()
            if active:
                time.sleep(1)
    finally:
        for name, (proc, _) in active.items():
            proc.terminate()
            statuses[name]["status"] = "interrupted"
        for proc, _ in active.values():
            proc.wait()
        for row in statuses.values():
            if row["status"] == "waiting":
                row["status"] = "not_started"
        report()
    return not failed


def main():
    source = SCRIPT.read_text(encoding="utf-8-sig")
    a = options(source)
    if a.random:
        grains = len(ast.literal_eval(assignments(source)["Ds"]))
        generated = generate(a.random, a.seed, a.shape, a.prefix, grains)
        if a.generate_only:
            a.generate_only.parent.mkdir(parents=True, exist_ok=True)
            a.generate_only.touch(exist_ok=False)
            write_csv(a.generate_only, generated)
            print(a.generate_only)
            return 0
    root = a.output_root.resolve()
    log = root / "batch_log" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log.mkdir(parents=True)
    print("Batch log:", log, flush=True)
    csv_path = log / "cases.csv"
    if a.random:
        write_csv(csv_path, generated)
    else:
        shutil.copyfile(a.csv, csv_path)
    rows = read_cases(csv_path)
    if a.only:
        missing = set(a.only) - rows.keys()
        if missing:
            raise ValueError(f"Unknown case(s): {missing}")
        rows = {k: v for k, v in rows.items() if k in a.only}
    config = a.config.read_text(encoding="utf-8-sig")
    signatures, statuses, errors = {}, {}, []
    for name, row in rows.items():
        state = "waiting"
        try:
            signatures[name] = prepare(row, log / name, source, config, a.threads, root)
            target = root / name
            if not a.check and target.exists():
                marker = target / ".batch_completed"
                if a.skip_completed and marker.is_file() and marker.read_text() == signatures[name]:
                    state = "skipped"
                    print(name, state, flush=True)
                else:
                    raise ValueError("Output exists. Use a new dirname or --output-root.")
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            errors.append(f"{name}: {exc}")
            state = "invalid"
        statuses[name] = dict(dirname=name, status=state, started="", finished="",
                              elapsed_s="", time_s="", exit_code="")
    if errors:
        write_csv(log / "calculation_status.csv", list(statuses.values()))
        raise ValueError("\n".join(errors))
    if not execute(a, root, log, statuses, signatures, True):
        print("Preflight failed. See <dirname>/check.log in", log, file=sys.stderr)
        return 1
    if a.check:
        return 0
    for row in statuses.values():
        if row["status"] == "checked":
            row.update(status="waiting", started="", finished="", elapsed_s="", exit_code="")
    return 0 if execute(a, root, log, statuses, signatures, False) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        sys.exit(str(error))
