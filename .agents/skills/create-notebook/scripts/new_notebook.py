from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def slugify(text: str) -> str:
    lowered = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered)
    collapsed = re.sub(r"-+", "-", cleaned).strip("-")
    return collapsed or "notebook"


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def load_template(skill_dir: Path) -> dict[str, Any]:
    template_path = skill_dir / "assets" / "run-analysis-template.ipynb"
    if not template_path.exists():
        raise SystemExit(f"Missing template: {template_path}")
    with template_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"Unexpected template shape: {template_path}")
    return data


def _replace_in_cells(notebook: dict[str, Any], old: str, new: str) -> int:
    hits = 0
    for cell in notebook.get("cells", []):
        source = cell.get("source", [])
        if any(old in line for line in source):
            cell["source"] = [line.replace(old, new) for line in source]
            hits += 1
    return hits


def set_title(notebook: dict[str, Any], title: str) -> None:
    cells = notebook.get("cells")
    if not isinstance(cells, list) or not cells:
        raise SystemExit("Template notebook has no cells")
    first = cells[0]
    if first.get("cell_type") != "markdown":
        raise SystemExit("Template notebook must start with a markdown title cell")
    heading = title if title.startswith("#") else f"# {title}"
    rest = first.get("source", [])[1:]
    first["source"] = [f"{heading}\n", *rest]


def set_run(notebook: dict[str, Any], run_name: str) -> None:
    if _replace_in_cells(notebook, "<run_name>", run_name) == 0:
        raise SystemExit("Template has no <run_name> placeholder")


def default_output(repo_root: Path, title: str) -> Path:
    filename = f"{slugify(title)}.ipynb"
    return repo_root / "notebooks" / filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scaffold a full-pipeline QuantAutoML run notebook.")
    parser.add_argument(
        "--run",
        default=None,
        help="Run folder name under runs/ (fills RUN_NAME; warns if it does not exist).",
    )
    parser.add_argument(
        "--title",
        required=True,
        help="Human-readable notebook title used in the first markdown cell.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for the notebook. Defaults to notebooks/<slug>.ipynb.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    script_path = Path(__file__).resolve()
    skill_dir = script_path.parents[1]
    repo_root = find_repo_root(skill_dir)

    notebook = load_template(skill_dir)
    set_title(notebook, args.title)
    if args.run:
        set_run(notebook, args.run)
        if not (repo_root / "runs" / args.run).is_dir():
            print(f"warning: runs/{args.run} not found under {repo_root}")

    out_path = args.out or default_output(repo_root, args.title)
    out_path = out_path.resolve()

    if out_path.exists() and not args.force:
        raise SystemExit(f"Refusing to overwrite existing file without --force: {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
        f.write("\n")

    print(f"Wrote {out_path} from the full-pipeline template.")


if __name__ == "__main__":
    main()
