"""Optional model configuration and reproducible case directories."""
from datetime import datetime, timezone
from functools import wraps
from inspect import signature, Parameter
import logging
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

import numpy as np


def configured(init):
    """Explicit positional and keyword arguments take precedence over YAML."""
    sig = signature(init)
    defaults = {k: v.default for k, v in sig.parameters.items()
                if v.default is not Parameter.empty}
    defaults.update(limit_bedload=False, alpha_TKE=0.1)

    @wraps(init)
    def wrapper(self, grid, *args, config_path=None, **kwargs):
        supplied = sig.bind_partial(self, grid, *args, **kwargs).arguments
        explicit = {**supplied, **kwargs}
        if config_path is not None:
            import yaml
            data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or set(data) - {"flow", "grid", "sediment_entrainment"} or "flow" not in data or not isinstance(data["flow"], dict):
                raise ValueError("Expected a YAML mapping with a flow section")
            options = data["flow"].copy()
            if options.pop("no_erosion_Ds", None) not in (None, []):
                raise ValueError("Grain-specific erosion limits are unsupported. Set no_erosion_Ds: []")
            if options.pop("duration", 0) not in (None, 0):
                raise ValueError("Set duration: 0 and specify last in run_turb2d_script.py")
            func = explicit.get("sed_entrainment_func", options.get("sed_entrainment_func",
                                                                    defaults["sed_entrainment_func"]))
            params = {}
            for key in ("p_coef", "camax"):
                if key in options:
                    value = options.pop(key)
                    if (func in ("NRv2", "NRv4", "generalized_gp") or
                            key == "p_coef" and func in ("Traer2012", "Fukuda2023")):
                        params[key] = value
            detailed = data.get("sediment_entrainment", options.get("sediment_entrainment", {}))
            if not isinstance(detailed, dict):
                raise ValueError("Expected a sediment_entrainment mapping")
            if params or detailed:
                options["sediment_entrainment"] = {**params, **detailed}
            unknown = options.keys() - defaults.keys()
            if unknown:
                raise ValueError(f"Unknown flow options: {sorted(unknown)}")
            for key, value in options.items():
                if key not in explicit:
                    if isinstance(defaults[key], bool) and not isinstance(value, bool):
                        raise ValueError(f"{key} requires a boolean")
                    kwargs[key] = value
        init(self, grid, *args, **kwargs)
        self.resolved_config = {k: explicit.get(k, kwargs.get(k, v)) for k, v in defaults.items()}

        self.resolved_config["sediment_entrainment"] = self.sediment_entrainment.copy()

    return wrapper


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def case_folder(root, name, existing="ask"):
    """Reserve a directory atomically. Never delete an existing calculation."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected one case folder name")
    if existing not in ("ask", "increment", "error"):
        raise ValueError("Invalid existing folder policy")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    prefix, digits = re.fullmatch(r"(.*?)([0-9]*)", name).groups()
    number = int(digits or 0)
    candidate = root / name
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            if existing == "error":
                raise
            if existing == "ask":
                answer = input(
                    f"{candidate} exists. Back up and replace [y], increment [n], cancel [q]? "
                ).strip().lower()
                if answer in ("y", "yes"):
                    if candidate.is_symlink() or not candidate.is_dir():
                        raise ValueError("Expected an ordinary case directory")
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    backup = root / f"{name}.backup-{stamp}"
                    candidate.rename(backup)
                    print("Previous results preserved in", backup)
                    candidate.mkdir()
                    return candidate
                if answer not in ("n", "no"):
                    raise
                existing = "increment"
            number += 1
            candidate = root / f"{prefix}{number:0{len(digits) or 3}d}"


def archive(folder, model, script, config_path, case):
    import yaml
    from . import __version__, sediment_func
    script = Path(script).resolve()
    for path in (script, Path(sediment_func.__file__)):
        shutil.copy2(path, folder/path.name)
    if config_path is not None:
        shutil.copy2(config_path, folder/"config.yml")
    settings = _plain(dict(flow=model.resolved_config, case=case))
    (folder/"resolved_config.yml").write_text(
        yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8")
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=script.parent, text=True,
                                           stderr=subprocess.DEVNULL, timeout=5).strip()
        revision = git("rev-parse", "HEAD")
        status = git("status", "--short") or "clean"
    except (OSError, subprocess.SubprocessError):
        revision = status = "unavailable"
    info = (f"turb2d_NRv2 (base {__version__})\n{datetime.now(timezone.utc).isoformat()}\n"
            f"Python {platform.python_version()}\nGit {revision}\n{status}\n")
    (folder/"model_info.txt").write_text(info, encoding="utf-8")


class RunLog:
    """Capture Python warnings and progress for one calculation."""
    def __init__(self, folder):
        self.handler = logging.FileHandler(folder/"simulation.log", encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log = logging.Logger("turb2d", logging.INFO)
        self.log.addHandler(self.handler)

    def __enter__(self):
        self.start = time.monotonic()
        logging.captureWarnings(True)
        logging.getLogger("py.warnings").addHandler(self.handler)
        self.log.info("Started")
        return self.log

    def __exit__(self, exc, value, tb):
        if exc:
            self.log.error("Calculation failed", exc_info=(exc, value, tb))
        self.log.info("Elapsed %.3f s", time.monotonic()-self.start)
        logging.getLogger("py.warnings").removeHandler(self.handler)
        logging.captureWarnings(False)
        self.handler.close()
