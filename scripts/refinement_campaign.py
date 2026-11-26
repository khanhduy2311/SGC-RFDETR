"""Finite, deadline-bounded NAS campaign. No Docker, host-disk cache, or test-driven selection."""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from nas_storage import job_environment, runtime_lock


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from sgc_rfdetr.io import write_json
    write_json(path, value)


def digest(path):
    from sgc_rfdetr.io import sha256
    return sha256(path)


def gpu_rows(server):
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True, timeout=20)
    rows = []
    for line in text.splitlines():
        index, uuid, free, total, utilization = [s.strip() for s in line.split(",")]
        if server == "161" and int(index) not in (5, 7):
            continue
        rows.append(dict(index=int(index), uuid=uuid, free=int(free)*1024**2,
                         total=int(total)*1024**2, utilization=int(utilization)))
    return sorted(rows, key=lambda row: row["free"], reverse=True)


def select_candidate(rows, baseline):
    """Predeclared validation gate; no access to test summaries in this function."""
    eligible = [row for row in rows if row["AP_small"] >= baseline["AP_small"] + 0.05
                and row["AP"] >= baseline["AP"] - 0.1]
    return max(eligible, key=lambda r: (r["AP_small"], r["AP"])) if eligible else None


class Campaign:
    def __init__(self, folder, server):
        self.root = Path.cwd().resolve()
        self.folder = folder.resolve()
        self.server = server
        self.plan = read(folder / "plan.json")
        self.stop = False

    def check_source(self):
        for filename, expected in self.plan["sources"].items():
            if digest(self.root / filename) != expected:
                raise RuntimeError("Source changed during frozen campaign: " + filename)

    def task(self, name, spec, deadline=None):
        task = self.folder / "tasks" / name
        task.mkdir(parents=True, exist_ok=True)
        deadline = deadline or self.plan["evaluation_deadline"]
        if (task / "spec.json").exists():
            if read(task / "spec.json") != spec:
                raise ValueError("Task specs are immutable: " + name)
        else:
            write(task / "spec.json", spec)
        state_path = task / "status.json"
        previous = read(state_path) if state_path.exists() else {}
        if previous.get("status") in {"completed", "failed", "deadline_reached"}:
            return previous["status"] == "completed"
        attempts = previous.get("attempts", 0)
        # Original same-shape G3 peaked at 2.29 GB allocated; include context/workspace margin.
        estimate = (5 if spec["kind"] == "train" else 3) * 1024**3
        reserve = max(2 * 1024**3, estimate // 4)
        while time.time() < deadline and not self.stop:
            self.check_source()
            write(state_path, {"status": "waiting_for_gpu", "attempts": attempts, "updated": time.time(),
                               "server": self.server, "estimated_peak_bytes": estimate, "reserve_bytes": reserve})
            acquired = False
            for gpu in gpu_rows(self.server):
                if gpu["free"] < estimate + reserve:
                    continue
                with contextlib.ExitStack() as stack:
                    try:
                        stack.enter_context(runtime_lock("gpu:" + gpu["uuid"]))
                    except BlockingIOError:
                        continue
                    samples = [gpu["free"]]
                    for _ in range(2):
                        time.sleep(2)
                        samples.append(next(r["free"] for r in gpu_rows(self.server) if r["uuid"] == gpu["uuid"]))
                    free = min(samples)
                    if free < estimate + reserve:
                        continue
                    cap = {"161": 24_000_000_000, "152": 16_000_000_000, "150": 16_000_000_000}[self.server]
                    budget = min(cap, free - reserve)
                    acquired = True
                    attempts += 1
                    if spec["kind"] == "train":
                        run = self.root / spec["run"]
                        if run.exists() and any(run.iterdir()) and not (run / "last.ckpt").exists():
                            # Preserve a failed pre-checkpoint attempt, then restart the identical seed/config.
                            run.rename(run.with_name(run.name + f"_incomplete_{time.time_ns()}"))
                    env = {**os.environ, **job_environment(self.root, task, gpu["uuid"]),
                           "CS431_ALLOCATOR_BYTES": str(budget - 1024**3)}
                    env["SERVER_PATH_PREFIX"] = os.environ.get("SERVER_PATH_PREFIX", "")
                    command = ["env/bin/python", "scripts/refinement_task.py", "--task", str(task.relative_to(self.root))]
                    state = {"status": "running", "attempts": attempts, "server": self.server, "gpu": gpu,
                             "process_budget_bytes": budget, "command": command, "started": time.time(),
                             "source_manifest_sha256": digest(self.folder / "plan.json")}
                    child = None
                    failure = None
                    try:
                        with (task / f"attempt_{attempts}.log").open("w") as log:
                            child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            state["pid"] = child.pid
                            write(state_path, state)
                            while child.poll() is None:
                                if self.stop or time.time() >= deadline:
                                    failure = "deadline_or_shutdown"
                                    break
                                query = subprocess.run(["nvidia-smi", "-i", gpu["uuid"],
                                    "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                                    text=True, capture_output=True, timeout=20, check=True)
                                own = 0
                                for row in query.stdout.splitlines():
                                    pid, memory = [v.strip() for v in row.split(",")]
                                    if int(pid) == child.pid and memory.isdigit():
                                        own = int(memory)*1024**2
                                state.update(updated=time.time(), process_vram_bytes=own)
                                write(state_path, state)
                                if own > budget:
                                    failure = "own_process_exceeded_memory_budget"
                                    break
                                try:
                                    child.wait(timeout=10)
                                except subprocess.TimeoutExpired:
                                    pass
                    finally:
                        if child is not None and child.poll() is None:
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait()
                    code = child.returncode if child is not None else -1
                    state.update(exit_code=code, finished=time.time(), failure=failure)
                    if code == 0 and failure is None:
                        state["status"] = "completed"
                        write(state_path, state)
                        return True
                    logfile = task / f"attempt_{attempts}.log"
                    tail = logfile.read_text(errors="replace")[-20000:] if logfile.exists() else ""
                    transient = failure == "own_process_exceeded_memory_budget" or any(x in tail for x in (
                        "CUDA out of memory", "CUDA error: out of memory", "Input/output error", "Stale file handle"))
                    if "out of memory" in tail or failure == "own_process_exceeded_memory_budget":
                        estimate = min(estimate + 2 * 1024**3, cap - 2 * 1024**3)
                        reserve = max(2 * 1024**3, estimate // 4)
                    state["status"] = "retry_wait" if transient and attempts < 3 else "failed"
                    write(task / f"attempt_{attempts}_status.json", state)
                    write(state_path, state)
                    if not transient or attempts >= 3 or failure == "deadline_or_shutdown":
                        return False
                break
            time.sleep(30 if not acquired else 60)
        write(state_path, {"status": "deadline_reached", "attempts": attempts, "updated": time.time()})
        return False

    def parallel(self, tasks, deadline=None):
        # Two independent UUID locks, never two own jobs on one GPU.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.task, name, spec, deadline) for name, spec in tasks]
            results = []
            for (name, _), future in zip(tasks, futures):
                try:
                    results.append(future.result())
                except Exception as error:
                    write(self.folder / "tasks" / name / "status.json",
                          {"status": "failed", "error": repr(error), "time": time.time()})
                    results.append(False)
            return results

    def train_spec(self, candidate, seed, pilot=False):
        run = self.folder / "runs" / (candidate["name"] + f"_seed{seed}" + ("_pilot" if pilot else ""))
        return dict(kind="train", candidate=candidate["name"], method=candidate["method"],
                    coefficient=candidate["coefficient"], seed=seed, pilot=pilot,
                    baseline=self.plan["baselines"][str(seed)], run=str(run.relative_to(self.root)))

    def infer_spec(self, run, split, tile, precision="fp32", full_nms=False, freeze=None, pilot=False):
        return dict(kind="infer", run=run, split=split, tile=tile, precision=precision, full_nms=full_nms,
                    checkpoint_sha256=digest(self.root / run / "best.pt"),
                    selection_freeze=freeze, pilot=pilot)

    def training(self):
        status = self.folder / "training_status.json"
        write(status, {"status": "active_loss_pilot", "started": time.time()})
        candidates = self.plan["candidates"]
        pilot = self.train_spec(candidates[2], 42, pilot=True)
        if not self.task("active_loss_pilot", pilot, self.plan["training_deadline"]):
            write(status, {"status": "pilot_failed", "finished": time.time()})
            return
        # A zero extension is not a meaningful active-loss pilot.
        import csv
        with (self.root / pilot["run"] / "logs/metrics.csv").open() as f:
            active = any(float(r.get("sgc/eligible_pairs_step") or 0) > 0 for r in csv.DictReader(f))
        if not active:
            write(status, {"status": "pilot_no_active_pairs", "finished": time.time()})
            return
        write(status, {"status": "candidate_search", "started": time.time()})
        tasks = [(c["name"] + "_42", self.train_spec(c, 42)) for c in candidates]
        completed = self.parallel(tasks, self.plan["training_deadline"])
        rows = []
        for (name, spec), ok in zip(tasks, completed):
            metrics = self.root / spec["run"] / "best_metrics.json"
            if ok and metrics.exists():
                rows.append({"name": spec["candidate"], "run": spec["run"], **read(metrics)["metrics"]})
        baseline = read(self.root / self.plan["baselines"]["42"] / "best_metrics.json")["metrics"]
        selected = select_candidate(rows, baseline)
        selection = {"candidates": rows, "selected": selected, "baseline": baseline,
                     "all_candidates_completed": all(completed), "selected_using": "validation seed42 only",
                     "post_test_exploratory": True, "time": time.time()}
        write(self.folder / "training_selection.json", selection)
        new_runs = []
        if selected:
            candidate = next(c for c in candidates if c["name"] == selected["name"])
            new_runs.append(selected["run"])
            write(status, {"status": "paired_seed_repeats", "candidate": candidate["name"]})
            repeats = [(candidate["name"] + f"_{seed}", self.train_spec(candidate, seed)) for seed in (123, 2026)]
            for (_, spec), ok in zip(repeats, self.parallel(repeats, self.plan["training_deadline"])):
                if ok and (self.root / spec["run"] / "best.pt").exists():
                    new_runs.append(spec["run"])
            freeze = {"runs": [{"run": r, "sha256": digest(self.root / r / "best.pt")} for r in new_runs],
                      "selection": selection, "post_test_exploratory": True, "time": time.time()}
            write(self.folder / "training_freeze.json", freeze)
            freeze_hash = digest(self.folder / "training_freeze.json")
            evaluations = []
            for run in new_runs:
                seed = read(self.root / run / "config.json")["seed"]
                for label, path in (("B0", self.plan["baselines"][str(seed)]), (candidate["name"], run)):
                    evaluations.append((f"train_test_{label}_{seed}",
                        self.infer_spec(path, "test", 0, "bf16", freeze=freeze_hash)))
            evaluated = self.parallel(evaluations)
        else:
            evaluated = []
        write(status, {"status": "finished", "search_completed": all(completed), "selected": selected,
                       "new_runs": new_runs, "evaluation_completed": all(evaluated), "finished": time.time()})

    def slicing(self):
        status = self.folder / "slicing_status.json"
        write(status, {"status": "pilot", "started": time.time()})
        run = self.plan["baselines"]["42"]
        if not self.task("slice_pilot", self.infer_spec(run, "valid", 512, pilot=True)):
            write(status, {"status": "pilot_failed", "finished": time.time()})
            return
        write(status, {"status": "validation_search"})
        tasks = [("slice_search_" + str(tile), self.infer_spec(run, "valid", tile)) for tile in (0, 512, 768, 1024)]
        tasks.append(("slice_search_nms_only", self.infer_spec(run, "valid", 0, full_nms=True)))
        completed = self.parallel(tasks)
        rows = []
        for (name, spec), ok in zip(tasks, completed):
            if ok:
                result = read(self.folder / "tasks" / name / "result/summary.json")
                rows.append({"task": name, "tile": spec["tile"], "full_nms": spec["full_nms"],
                             "seconds": result["median_end_to_end_seconds"], **result["coco"]["metrics"]})
        baseline = next((r for r in rows if r["tile"] == 0 and not r["full_nms"]), None)
        eligible = [r for r in rows if r["tile"] > 0 and baseline and
                    r["AP"] >= baseline["AP"] and r["AP_small"] >= baseline["AP_small"] + 0.1]
        selected = max(eligible, key=lambda r: (r["AP_small"], r["AP"], -r["seconds"])) if eligible else None
        selection = {"candidates": rows, "selected": selected, "baseline": baseline,
                     "all_candidates_completed": all(completed), "selected_using": "B0 seed42 validation only",
                     "post_test_exploratory": True, "time": time.time()}
        write(self.folder / "slicing_selection.json", selection)
        if not selected:
            write(status, {"status": "finished", "selected": None, "search_completed": all(completed), "finished": time.time()})
            return
        # Freeze all existing model identities before any follow-up test evaluation.
        runs = [(label, seed, paths[str(seed)]) for label, paths in
                (("B0", self.plan["baselines"]), ("G3", self.plan["original_g3"])) for seed in (42, 123, 2026)]
        write(self.folder / "slicing_freeze.json", {"selection": selection,
            "runs": [{"run": r, "sha256": digest(self.root / r / "best.pt")} for _, _, r in runs],
            "post_test_exploratory": True})
        freeze_hash = digest(self.folder / "slicing_freeze.json")
        write(status, {"status": "paired_validation_and_test", "tile": selected["tile"]})
        tasks = []
        for label, seed, run in runs:
            for split in ("valid", "test"):
                for tile in (0, selected["tile"]):
                    if label == "B0" and seed == 42 and split == "valid":
                        continue  # Already present in search, same precision and exact settings.
                    tasks.append((f"slice_{label}_{seed}_{split}_{tile}",
                                  self.infer_spec(run, split, tile, freeze=freeze_hash)))
        evaluated = self.parallel(tasks)
        write(status, {"status": "finished", "selected": selected, "search_completed": all(completed),
                       "evaluation_completed": all(evaluated), "finished": time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--server", choices=["161", "150", "152"], required=True)
    parser.add_argument("--role", choices=["training", "slicing"], required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    folder = root / args.campaign
    os.umask(0o002)
    runtime = folder / ("controller_" + args.role)
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ.update(job_environment(root, runtime))
    sys.path.insert(0, str(root / "src"))
    if Path(sys.executable).resolve() != (root / "env/bin/python").resolve():
        raise RuntimeError("Use project native env/bin/python")
    campaign = Campaign(folder, args.server)
    def stop(signum, frame):
        campaign.stop = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with runtime_lock("refinement:" + str(folder) + ":" + args.role):
        try:
            getattr(campaign, args.role)()
        except BaseException as error:
            write(folder / (args.role + "_status.json"), {"status": "controller_failed",
                "error": repr(error), "time": time.time()})
            raise


if __name__ == "__main__":
    main()
