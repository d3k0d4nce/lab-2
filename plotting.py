"""Общая функция показа графиков.

При запуске через run_all.py графики не блокируют выполнение:
там выставлена переменная NO_SHOW=1. При обычном запуске скрипта
график открывается на экране.
"""

import os

import matplotlib.pyplot as plt


def show_if_needed():
    if os.environ.get("NO_SHOW") == "1":
        return
    try:
        plt.show()
    except Exception:
        pass
