"""Independent case preparation for run_batch.py. No numerical imports here."""
import ast
import csv
import hashlib
import math
import random
import re
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent
SCRIPT = PROJECT / "run_turb2d_script.py"
MAP = {"initial_filename", "bathymetry_filename", "distribution_filename", "grid_degree"}
BLOCKED = {"project", "config_path", "output_root", "random_sw", "random_count",
           "random_seed", "existing_folder"}
DETAIL = {"a", "alpha", "beta", "z_threshold", "piecewise_rp", "p_coef", "camax"}


def assignments(source):
    """Locate editable module settings, excluding the execution section."""
    settings = {}
    for stmt in ast.parse(source).body:
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.targets[0], ast.Name):
            continue
        key = stmt.targets[0].id
        if key == "parser":
            break
        settings[key] = stmt.value
    if "ini_type" not in settings or "threads" not in settings:
        raise ValueError("Cannot locate single-case settings")
    return settings


def render(source, settings, changes):
    # AST offsets count UTF-8 bytes. Replace values only, preserving NR comments.
    lines = source.encode().splitlines(keepends=True)
    for key, value in sorted(changes.items(), key=lambda kv: settings[kv[0]].lineno, reverse=True):
        expr = settings[key]
        i, j = expr.lineno - 1, expr.end_lineno - 1
        literal = repr(value)
        if key == "project":
            literal = f"Path({str(value)!r})"
        elif key == "config_path":
            literal = 'Path(__file__).resolve().with_name("config.yml")'
        lines[i:j+1] = [lines[i][:expr.col_offset] + literal.encode() + lines[j][expr.end_col_offset:]]
    result = b"".join(lines).decode()
    compile(result, SCRIPT.name, "exec")
    return result


def read_cases(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        keys = reader.fieldnames or []
        if not all(keys) or len(set(keys)) != len(keys) or "dirname" not in keys:
            raise ValueError("Expected unique CSV columns including dirname")
        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"CSV line {reader.line_num}: quote arrays containing commas")
            row = {k: v.strip() for k, v in row.items()}
            name = row["dirname"]
            if (not re.fullmatch(r"[\w-]+", name) or name.casefold() == "batch_log"
                    or name.casefold() in {n.casefold() for n in rows}):
                raise ValueError(f"Invalid or duplicate dirname: {name!r}")
            rows[name] = row
    if not rows:
        raise ValueError("Empty cases CSV")
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(count, seed, shape, prefix, grains):
    rng = random.Random(seed)
    rows = []
    for i in range(1, count + 1):
        row = dict(dirname=f"{prefix}{i:03d}", ini_type=shape,
                   initial_flow_thickness=rng.randrange(10, 500, 10))
        w = rng.randrange(10000, 500000, 100)
        if shape == "rectangle":
            row.update(width=w, height=rng.randrange(1000, 50000, 100))
        else:
            row.update(initial_region_radius=w)
        row["Ds"] = [round(2**(-rng.uniform(0, 5)), 5)/1000 for _ in range(grains)]
        row["initial_flow_concentration"] = [round(rng.uniform(.001, .100), 3) for _ in range(grains)]
        rows.append(row)
    return rows


def parse(value):
    if value.lower() in ("none", "null"):
        return None
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value
    if isinstance(parsed, (list, tuple)):
        if not all(type(v) in (int, float) and math.isfinite(v) for v in parsed):
            raise ValueError("Expected a finite numeric array")
        return list(parsed)
    if isinstance(parsed, str) or type(parsed) in (float, int) and math.isfinite(parsed):
        return parsed
    raise ValueError(f"Invalid value: {value}")


def prepare(row, work, source, config, threads, output_root):
    settings = assignments(source)
    changes = dict(dirname=row["dirname"], threads=threads, existing_folder="error",
                   output_root=str(output_root), project=Path(PROJECT),
                   config_path=Path("config.yml"))
    if "random_sw" in settings:
        changes["random_sw"] = False
    maps, seen = {}, set()
    cfg = yaml.safe_load(config)
    flow = cfg["flow"]
    for column, raw in row.items():
        if column == "dirname":
            continue
        key = column.removeprefix("flow.")
        indexed = re.fullmatch(r"(\w+)_(\d+)", key)
        group, _, part = key.partition(".")
        if column.startswith("flow.") and key not in flow:
            raise ValueError(f"Unknown column {column}")
        if key in flow:
            dest, field = flow, key
        elif group == "sediment_entrainment" and part in DETAIL:
            dest, field = cfg.setdefault(group, {}), part
        elif group in ("output_variables", "obs_variables") and part:
            defaults = {kw.arg: ast.literal_eval(kw.value) for kw in settings[group].keywords}
            if part not in defaults:
                raise ValueError(f"Unknown field {column}")
            dest, field = changes.setdefault(group, defaults), part
        elif key in MAP:
            dest, field = maps, key
        elif indexed and indexed[1] in settings and isinstance(settings[indexed[1]], ast.List):
            base, index = indexed[1], int(indexed[2])
            if not raw:
                continue
            if row.get(base):
                raise ValueError(f"Specify either {base} or individual elements")
            values = changes.setdefault(base, ast.literal_eval(settings[base]))
            if index >= len(values):
                raise ValueError(f"Index out of range: {column}")
            dest, field = values, index
        elif key in settings and key not in BLOCKED | {"obs_variables", "output_variables"}:
            dest, field = changes, key
        else:
            raise ValueError(f"Unknown or reserved column {column}")
        if not raw:
            continue
        if key in seen:
            raise ValueError(f"Duplicate setting: {key}")
        seen.add(key)
        value = parse(raw)
        original = dest[field] if isinstance(dest, list) or field in dest else None
        if dest is changes and isinstance(settings[key], ast.Constant):
            original = settings[key].value
        if type(original) in (int, float) and type(value) not in (int, float):
            if not (value is None and key in ("inlet_depth", "jameson_reference_dt", "kappa_scalar")):
                raise ValueError(f"{column} requires a number")
        if isinstance(original, bool) and type(value) is not bool:
            raise ValueError(f"{column} requires True or False")
        if isinstance(original, str) and value is not None:
            value = raw
        if key in ("p_coef", "camax") and raw:
            cfg.get("sediment_entrainment", {}).pop(key, None)
        if isinstance(dest, list) and type(value) not in (float, int):
            raise ValueError(f"{column} requires a number")
        dest[field] = value
    if "sediment_entrainment" in cfg and not cfg["sediment_entrainment"]:
        del cfg["sediment_entrainment"]
    if type(changes["threads"]) is not int or changes["threads"] < 1:
        raise ValueError("threads must be a positive integer")
    # The generated script lives outside the source tree. Keep its data root stable.
    text = render(source, settings, changes)
    if maps:
        spacing = changes.get("spacing", ast.literal_eval(settings["spacing"]))
        if spacing not in (500, 1000):
            raise ValueError("Unsupported map spacing")
        # Apply overrides only in the selected resolution branch.
        fn = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "map_files")
        branch = next(n for n in ast.walk(fn) if isinstance(n, ast.If)
                      and ast.literal_eval(n.test.comparators[0]) == spacing)
        nodes = {n.targets[0].id: n.value for n in branch.body if isinstance(n, ast.Assign)}
        text = render(text, nodes, maps)
    yml = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    work.mkdir()
    (work / SCRIPT.name).write_text(text, encoding="utf-8")
    (work / "config.yml").write_text(yml, encoding="utf-8")
    write_csv(work / "case_parameters.csv", [row])
    return hashlib.sha256((text + yml).encode()).hexdigest()
