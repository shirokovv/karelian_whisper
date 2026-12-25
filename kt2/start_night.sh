#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
test -x .venv-kt3/bin/python && test -d data/vepkar/audio && test -f data/vepkar/metadata.csv
test "$(df -k . | awk 'END {print $4}')" -gt 10485760
test -x /usr/bin/caffeinate
exec .venv-kt3/bin/python - "$@" <<'PY'
import fcntl
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

py = str(Path(".venv-kt3/bin/python").absolute())
args = sys.argv[1:]
if args and len(args)!=1:
    raise SystemExit("Использование: bash start_night.sh [run-id для resume]")
run_id = args[0] if args else time.strftime("night-%Y%m%d-%H%M%S")+f"-{os.getpid()}"
if Path(run_id).name!=run_id or run_id in (".",".."):
    raise SystemExit("Invalid run ID")
run = Path("runs")/run_id
if args and not (run/"resolved_config.json").is_file():
    raise SystemExit("Run для возобновления не найден")
run.mkdir(parents=True,exist_ok=True)
log_dir = run/"logs"
log_dir.mkdir(exist_ok=True)
with (Path("runs")/".night.lock").open("a+") as lock:
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Уже есть активный ночной процесс")
    fcntl.flock(lock,fcntl.LOCK_UN)
command = [py,"-u","-m","kt2.run_experiment","--resume" if args else "--from-scratch","--run-id",run_id]
log = log_dir/"night.log"
with log.open("a",buffering=1) as stream:
    p = subprocess.Popen(["/usr/bin/caffeinate","-i",*command],start_new_session=True,
                         stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,close_fds=True)
(log_dir/"python.pid").write_text(f"{p.pid}\n")
print(f"Run {run_id}, Python PID {p.pid}\nLog: {log}\nCommand: {shlex.join(command)}")
print(f"Resume: bash start_night.sh {shlex.quote(run_id)}")
PY
