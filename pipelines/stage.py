from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def copy(src: str | Path, dst: str | Path) -> None:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copyfile(src, dst)


def run_stage(
    module: str,
    inputs: dict | None = None,
    outputs: dict | None = None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="kfp-stage-") as tmp:
        work = Path(tmp)

        # Copier le code source et les paramètres
        copy(ROOT / "src", work / "src")
        copy(ROOT / "params.yaml", work / "params.yaml")

        # Copier les données d'entrée
        for relative_path, source in (inputs or {}).items():
            copy(source, work / relative_path)

        # Exécuter le module
        command = [sys.executable, "-m", module]
        print("Exécution :", " ".join(command), flush=True)

        subprocess.run(command, cwd=work, check=True)

        # Récupérer les résultats
        for relative_path, destination in (outputs or {}).items():
            copy(work / relative_path, destination)


if __name__ == "__main__":
    print("Module pipelines.stage prêt.")
