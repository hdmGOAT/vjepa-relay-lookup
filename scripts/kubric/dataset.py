"""Build the occlusion dataset in the background; stop and resume whenever you like.

  python scripts/kubric/dataset.py start   [--workers 2] [--root out/occlusion_v1]   # detached; resumes if a plan exists
  python scripts/kubric/dataset.py status  [--root ...]                                # progress, ETA, rebuilds index.jsonl
  python scripts/kubric/dataset.py stop    [--root ...]          # graceful: finish scenes in progress, then exit
  python scripts/kubric/dataset.py stop --now                    # immediate: kill renders (partial scenes redone on resume)
  python scripts/kubric/dataset.py run     [...]                 # same as start, in the foreground

Layout under --root:
  plan.json                      fixed job list + render config (written once; resume always follows it)
  scenes/0007_D12/{reappear,vanish,empty}/rgba_*.png, meta.json
  scenes/0007_D12/DONE           rendered and leak-checked -> part of the dataset
               .../REJECTED      parameters failed the visibility/duration check after all attempts
               .../LEAK          rendered but variants not pixel-matched (kept for inspection, not used)
  index.jsonl                    one line per DONE scene (rebuilt by `status` and at the end of a run)
  log.txt, driver.pid, STOP

A scene directory without a marker is partial and is deleted and re-rendered on resume.
"""
import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
IMAGE = "kubricdockerhub/kubruntu"
PREFIX = "kubric-occ-"
MARKERS = ("DONE", "REJECTED", "LEAK")
ATTEMPTS = 3  # parameter draws per scene before giving up (seed + 100000 * attempt)


def log(root, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(root / "log.txt", "a") as f:
        f.write(line + "\n")


def make_plan(a):
    durations = [int(d) for d in a.durations.split(",")]
    # round-robin over durations so a partial dataset stays balanced
    jobs = [dict(id=i * len(durations) + j, duration=d, seed=a.seed + i * len(durations) + j)
            for i in range(a.per_duration) for j, d in enumerate(durations)]
    cfg = dict(durations=durations, per_duration=a.per_duration, n_frames=a.n_frames, res=a.res, spp=a.spp,
               min_visible=a.min_visible, max_offset=a.max_offset, seed=a.seed, image=IMAGE,
               scene_args=a.scene_args)
    return dict(config=cfg, jobs=jobs, created=time.strftime("%Y-%m-%d %H:%M:%S"))


def load_plan(a, root):
    f = root / "plan.json"
    if f.exists():
        plan = json.loads(f.read_text())
        return plan
    plan = make_plan(a)
    root.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan, indent=1))
    return plan


def scene_dir(root, job):
    return root / "scenes" / f"{job['id']:04d}_D{job['duration']:02d}"


def marker(d):
    for m in MARKERS:
        if (d / m).exists():
            return m
    return None


def render_one(root, cfg, job, stop_evt):
    d = scene_dir(root, job)
    if marker(d):
        return marker(d)
    for attempt in range(ATTEMPTS):
        if stop_evt.is_set():
            return None
        shutil.rmtree(d, ignore_errors=True)  # partial leftovers from an interrupted run
        d.mkdir(parents=True)
        seed = job["seed"] + 100000 * attempt
        rel = d.relative_to(root)
        cmd = ["docker", "run", "--rm", "--name", f"{PREFIX}{job['id']}", "-u", f"{os.getuid()}:{os.getgid()}",
               "-e", "HOME=/tmp", "-v", f"{REPO}:/kubric:ro", "-v", f"{root.resolve()}:/data", "-w", "/kubric",
               cfg.get("image", IMAGE), "python3", "scripts/kubric/occlusion_scene.py",
               "--out", f"/data/{rel}", "--seed", str(seed), "--duration", str(job["duration"]),
               "--n_frames", str(cfg["n_frames"]), "--res", str(cfg["res"]), "--spp", str(cfg["spp"]),
               "--min_visible", str(cfg["min_visible"]), "--max_offset", str(cfg["max_offset"])] \
            + cfg.get("scene_args", "").split()  # factor options of occlusion_scene.py (generalisation sets)
        t0 = time.time()
        with open(d / "render.log", "w") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                if not line.startswith("Fra:"):  # Blender's per-tile progress spam
                    lf.write(line)
            rc = proc.wait()
        dt = time.time() - t0
        if stop_evt.is_set() and rc != 0:
            return None  # killed by `stop --now`: leave unmarked, redone on resume
        if rc == 2:
            log(root, f"scene {job['id']} D={job['duration']} seed={seed}: rejected (attempt {attempt + 1})")
            continue
        if rc != 0:
            log(root, f"scene {job['id']}: render failed rc={rc}, see {d / 'render.log'}; will retry on resume")
            return "FAILED"
        py = REPO / ".venv" / "bin" / "python"  # needs numpy + Pillow
        chk = subprocess.run([str(py if py.exists() else sys.executable), str(REPO / "scripts/kubric/check_leaks.py"), str(d)],
                             capture_output=True, text=True)
        (d / "check.txt").write_text(chk.stdout + chk.stderr)
        info = dict(seed=seed, attempt=attempt, seconds=round(dt, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        m = "DONE" if chk.returncode == 0 else "LEAK"
        (d / m).write_text(json.dumps(info))
        log(root, f"scene {job['id']} D={job['duration']}: {m} in {dt:.0f}s")
        return m
    (d / "REJECTED").write_text(json.dumps(dict(attempts=ATTEMPTS)))
    return "REJECTED"


def run(a, root):
    plan = load_plan(a, root)
    cfg = plan["config"]
    (root / "STOP").unlink(missing_ok=True)
    (root / "driver.pid").write_text(str(os.getpid()))
    stop_evt = threading.Event()

    def watch_stop():
        while not stop_evt.is_set():
            if (root / "STOP").exists():
                log(root, "STOP file seen: finishing scenes in progress, starting no new ones")
                stop_evt.set()
            time.sleep(2)

    def on_term(*_):
        stop_evt.set()
        subprocess.run(f"docker ps -q --filter name={PREFIX} | xargs -r docker kill", shell=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    threading.Thread(target=watch_stop, daemon=True).start()

    todo = [j for j in plan["jobs"] if not marker(scene_dir(root, j))]
    log(root, f"run: {len(plan['jobs']) - len(todo)} scenes already finished, {len(todo)} to go, {a.workers} workers")
    with cf.ThreadPoolExecutor(a.workers) as ex:
        it = iter(todo)
        running = set()
        while True:
            while not stop_evt.is_set() and len(running) < a.workers:
                job = next(it, None)
                if job is None:
                    break
                running.add(ex.submit(render_one, root, cfg, job, stop_evt))
            if not running:
                break
            done, running = cf.wait(running, return_when=cf.FIRST_COMPLETED)
    write_index(root, plan)
    (root / "driver.pid").unlink(missing_ok=True)
    log(root, "stopped" if stop_evt.is_set() else "all scenes finished")


def driver_alive(root):
    f = root / "driver.pid"
    if not f.exists():
        return None
    pid = int(f.read_text())
    try:
        os.kill(pid, 0)
        return pid
    except ProcessLookupError:
        return None


def write_index(root, plan):
    rows = []
    for j in plan["jobs"]:
        d = scene_dir(root, j)
        if marker(d) != "DONE":
            continue
        m = json.loads((d / "reappear" / "meta.json").read_text())
        p = m["params"]
        rows.append(dict(id=j["id"], dir=str(d.relative_to(root)), seed=m["seed"], duration=m["duration_rendered"],
                         hidden=m["hidden_frames"], switch_frame=m["switch_frame"], n_frames=m["n_frames"],
                         speed=p["speed"], occ_width=p["occ_width"], direction=p["direction"],
                         t_offset=p["t_offset"], visible_before=m["visible_before"],
                         visible_after=m["visible_after"]))
    with open(root / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def status(a, root):
    f = root / "plan.json"
    if not f.exists():
        print(f"no dataset at {root} yet")
        return
    plan = json.loads(f.read_text())
    counts = {}
    secs = []
    for j in plan["jobs"]:
        d = scene_dir(root, j)
        m = marker(d) or ("partial" if d.exists() else "pending")
        counts.setdefault(j["duration"], {}).setdefault(m, 0)
        counts[j["duration"]][m] += 1
        if m == "DONE":
            secs.append(json.loads((d / "DONE").read_text())["seconds"])
    rows = write_index(root, plan)
    pid = driver_alive(root)
    total = len(plan["jobs"])
    finished = sum(v for c in counts.values() for k, v in c.items() if k in MARKERS)
    print(f"{root}: {finished}/{total} scenes finished ({len(rows)} usable), driver {'running, pid ' + str(pid) if pid else 'not running'}")
    for dur in sorted(counts):
        print(f"  D={dur:2d}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts[dur].items())))
    if secs:
        w = a.workers if not pid else max(1, len(subprocess.run(
            f"docker ps -q --filter name={PREFIX}", shell=True, capture_output=True, text=True).stdout.split()))
        per = sum(secs[-20:]) / len(secs[-20:]) / w
        left = total - finished
        print(f"  ~{per:.0f}s per scene with {w} worker(s); ~{left * per / 3600:.1f} h left for {left} scenes")
    print(f"  log: {root / 'log.txt'}")


def stop(a, root):
    pid = driver_alive(root)
    if not pid:
        print("driver not running")
        return
    if a.now:
        os.kill(pid, signal.SIGTERM)
        print(f"killed driver {pid} and its renders; partial scenes are redone on resume")
    else:
        (root / "STOP").write_text("")
        print("graceful stop requested: scenes in progress will finish (a few minutes), then the driver exits")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["start", "run", "status", "stop"])
    ap.add_argument("--root", default=str(REPO / "out" / "occlusion_v1"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--now", action="store_true", help="stop: kill immediately")
    g = ap.add_argument_group("plan (only used when creating a new dataset)")
    g.add_argument("--durations", default="2,4,8,12,16,24")
    g.add_argument("--per_duration", type=int, default=40)
    g.add_argument("--n_frames", type=int, default=64)
    g.add_argument("--res", type=int, default=256)
    g.add_argument("--spp", type=int, default=32)
    g.add_argument("--min_visible", type=int, default=10)
    g.add_argument("--max_offset", type=int, default=6)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--scene_args", default="", help='extra occlusion_scene.py flags, e.g. "--shape cube"')
    a = ap.parse_args()
    root = pathlib.Path(a.root).expanduser()

    if a.cmd == "status":
        return status(a, root)
    if a.cmd == "stop":
        return stop(a, root)
    if driver_alive(root):
        print(f"already running (pid {driver_alive(root)}); use status / stop")
        return
    if a.cmd == "run":
        return run(a, root)
    # start: re-exec ourselves as a detached `run`
    root.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, __file__, "run"] + sys.argv[2:]
    with open(root / "driver.out", "a") as out:
        subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(1.5)
    print(f"started in the background ({a.workers} workers) -> {root}")
    print(f"  status: python {pathlib.Path(__file__).relative_to(REPO)} status")
    print(f"  stop:   python {pathlib.Path(__file__).relative_to(REPO)} stop   (add --now to kill immediately)")


if __name__ == "__main__":
    main()
