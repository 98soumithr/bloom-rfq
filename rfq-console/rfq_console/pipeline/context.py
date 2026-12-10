"""Shared state handed to every stage."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings
from ..db import Database
from ..failures import WaitForDisk

STAGES = ["receive", "unpack", "preflight", "classify", "analyze_body", "decide",
          "redact", "extract", "combine", "deliver", "verify", "cleanup", "notify"]
# Stages that only run in full mode, and only when the decision is "process".
FULL_STAGES = ("redact", "extract", "combine", "deliver", "verify", "cleanup")

STAGE_TITLES = {
    "receive": "Receive",
    "unpack": "Unpack",
    "preflight": "Preflight",
    "classify": "Classify",
    "analyze_body": "Analyze body",
    "decide": "Decide",
    "redact": "Redact",
    "extract": "Extract",
    "combine": "Combine",
    "deliver": "Deliver",
    "verify": "Verify",
    "cleanup": "Clean up",
    "notify": "Notify",
}


@dataclass
class RunContext:
    settings: Settings
    db: Database
    run_id: str
    outputs: dict[str, Any] = field(default_factory=dict)
    safe_mode: bool = False
    budget_multiplier: float = 1.0
    # A comparison run. Its output goes to /DEMO/SHADOW and it touches
    # neither the master quote sheet nor the alert queue.
    shadow: bool = False

    @property
    def run_dir(self) -> Path:
        return self.settings.runs_dir / self.run_id

    @property
    def files_dir(self) -> Path:
        return self.run_dir / "files"

    @property
    def text_dir(self) -> Path:
        return self.run_dir / "text"

    @property
    def output_dir(self) -> Path:
        return self.run_dir / "output"

    @property
    def stages_dir(self) -> Path:
        return self.run_dir / "stages"

    @property
    def eml_path(self) -> Path:
        return self.run_dir / "email.eml"

    def log(self, message: str, *, stage: str | None = None, file_id: int | None = None,
            level: str = "info", duration_ms: int | None = None) -> None:
        self.db.add_event(self.run_id, message, stage=stage, file_id=file_id, level=level, duration_ms=duration_ms)

    # ----- stage outputs persisted as JSON so reruns resume at the failed stage -----
    def save_output(self, stage: str, data: Any) -> None:
        self.stages_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.stages_dir / f"{stage}.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.stages_dir / f"{stage}.json")
        self.outputs[stage] = data

    def load_output(self, stage: str) -> Any:
        if stage in self.outputs:
            return self.outputs[stage]
        path = self.stages_dir / f"{stage}.json"
        if path.exists():
            self.outputs[stage] = json.loads(path.read_text(encoding="utf-8"))
            return self.outputs[stage]
        return None

    def drop_output(self, stage: str) -> None:
        self.outputs.pop(stage, None)
        (self.stages_dir / f"{stage}.json").unlink(missing_ok=True)

    # ----- job-level progress inside a stage (kept across "rerun from failed stage") -----
    def progress_path(self, name: str) -> Path:
        return self.stages_dir / f"{name}.progress.json"

    def load_progress(self, name: str, default: Any = None) -> Any:
        p = self.progress_path(name)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return default

    def save_progress(self, name: str, data: Any) -> None:
        self.stages_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.stages_dir / f"{name}.progress.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.progress_path(name))

    def clear_progress(self, name: str) -> None:
        self.progress_path(name).unlink(missing_ok=True)

    def rel(self, path: Path) -> str:
        return str(Path(path).resolve().relative_to(self.run_dir.resolve()))

    def file_text(self, file_id: int) -> str:
        p = self.text_dir / f"{file_id}.txt"
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def check_disk(self, incoming_bytes: int) -> None:
        """Need `multiplier` x unpacked size + reserve free, else wait."""
        s = self.settings
        free = shutil.disk_usage(self.settings.data_dir).free
        needed = int(incoming_bytes * s.disk_multiplier) + s.disk_reserve_bytes
        if free < needed:
            raise WaitForDisk(needed, free)


def elapsed_ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)
