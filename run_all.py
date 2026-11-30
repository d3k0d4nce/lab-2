"""Один запуск — весь путь от данных до оценки.

Последовательно выполняет:
  audit.py -> labels.py -> split.py -> baseline.py -> evaluate.py -> seasonality.py
"""

import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "audit.py",
    "labels.py",
    "split.py",
    "baseline.py",
    "evaluate.py",
    "seasonality.py",
]


def main():
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["NO_SHOW"] = "1"
    for script in SCRIPTS:
        print("\n" + "=" * 70, flush=True)
        print(f"ЗАПУСК: {script}", flush=True)
        print("=" * 70, flush=True)
        result = subprocess.run(
            [sys.executable, str(root / script)],
            cwd=root,
            env=env,
        )
        if result.returncode != 0:
            raise SystemExit(f"Скрипт {script} завершился с ошибкой.")


if __name__ == "__main__":
    main()
