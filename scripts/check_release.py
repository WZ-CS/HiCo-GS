#!/usr/bin/env python3
"""Run dependency-free checks on a HiCo-GS source release."""

import ast
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
IGNORED_ROOT_FILES = {"task_plan.md", "findings.md", "progress.md"}
FORBIDDEN_DIRS = {"__pycache__", ".pytest_cache", "build", "dist", "output", "outputs"}
FORBIDDEN_SUFFIXES = {".pyc", ".o", ".so", ".pth", ".pt", ".ckpt", ".ply"}
FORBIDDEN_TEXT = ("/data/gongshiqiang", "/mnt/afs", "CityGS-X-main-")
EXPECTED_CLCA_SHA256 = "8d83851d12187d320e8680955db171a275028d3b6f885dab1b4002c37e66fafe"
REQUIRED_FILES = (
    "README.md",
    "LICENSE.md",
    "THIRD_PARTY_NOTICES.md",
    "CITATION.cff",
    "environment.yml",
    "requirements.txt",
    "configs/paper/common.txt",
    "scripts/train.sh",
)


def release_files():
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:
            continue
        if len(relative.parts) == 1 and relative.name in IGNORED_ROOT_FILES:
            continue
        yield path, relative


def check_tree(errors):
    for required in REQUIRED_FILES:
        if not (ROOT / required).is_file():
            errors.append(f"missing required file: {required}")

    for path, relative in release_files():
        if path.is_dir() and path.name in FORBIDDEN_DIRS:
            errors.append(f"forbidden directory: {relative}")
        if not path.is_file():
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden generated/binary artifact: {relative}")
        if (
            relative != Path("scripts/check_release.py")
            and path.suffix.lower() in {".py", ".sh", ".md", ".txt", ".yml", ".yaml", ".cff"}
        ):
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"non-UTF-8 text file: {relative}")
                continue
            for forbidden in FORBIDDEN_TEXT:
                if forbidden in text:
                    errors.append(f"personal/source path in {relative}: {forbidden}")


def check_python(errors):
    for path, relative in release_files():
        if path.suffix != ".py":
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
        except SyntaxError as error:
            errors.append(f"Python syntax error in {relative}: {error}")


def read_tokens(path):
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def check_paper_config(errors):
    tokens = read_tokens(ROOT / "configs/paper/common.txt")
    pairs = {}
    index = 0
    while index < len(tokens):
        key = tokens[index]
        if not key.startswith("--") or index + 1 >= len(tokens):
            index += 1
            continue
        pairs[key] = tokens[index + 1]
        index += 2
    expected = {"--iterations": "30000", "--bsz": "4", "--n_offsets": "5", "--feat_dim": "32", "--fork": "2"}
    for key, value in expected.items():
        if pairs.get(key) != value:
            errors.append(f"paper config mismatch: expected {key} {value}")


def check_clca(errors):
    path = ROOT / "gaussian_renderer/__init__.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(
        (item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "_apply_cross_level_context"),
        None,
    )
    if node is None or not hasattr(node, "end_lineno"):
        errors.append("unable to locate the CLCA function")
        return
    function_source = "".join(source.splitlines(keepends=True)[node.lineno - 1 : node.end_lineno])
    digest = hashlib.sha256(function_source.encode("utf-8")).hexdigest()
    if digest != EXPECTED_CLCA_SHA256:
        errors.append("CLCA implementation changed from the user-supplied release baseline")


def main():
    errors = []
    check_tree(errors)
    check_python(errors)
    check_paper_config(errors)
    check_clca(errors)
    if errors:
        print("Release checks failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print("Release checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
