# Лабораторная работа № 4

## Анализ эффективности и масштабируемости параллельных программ

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Сильная и слабая масштабируемость программ из ЛР1–ЛР3 ($A x$, $A^T x$, две версии метода сопряжённых
градиентов и оптимизированная версия с одним `Allreduce` на итерацию), профиль операций MPI, скорость
памяти и закон Амдала. Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab4/`.

Проверка правильности всех ядер (сравнение с `numpy` на небольшой системе):

```bash
mpiexec -n 4 python scripts/check.py
mpiexec -n 8 python scripts/check.py 7 5
```

Эксперименты (всё вместе — около 15 минут; на время замеров лучше закрыть тяжёлые программы):

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` пишет сырые результаты в `report/raw/*.json`; можно запустить отдельные эксперименты:
`python scripts/benchmark.py strong weak comm bandwidth scatter`. `analyze.py` строит графики `report/*.png`
и таблицы `report/*.csv`. Если `mpiexec` нет в `PATH`, путь к нему задаётся переменной `MPIEXEC`.

| Эксперимент | Что измеряется |
|---|---|
| `strong` | наборы A, B, C (уменьшены в 40 раз по $M$) и малый S на 1, 2, 4, 6, 8, 12, 16 процессах |
| `weak` | 100 МБ матрицы на процесс, 1–16 процессов |
| `comm` | время отдельных операций MPI в зависимости от длины вектора и числа процессов |
| `bandwidth` | суммарная скорость чтения памяти в зависимости от числа процессов |
| `scatter` | рассылка матрицы с процесса 0 |

Размер наборов и список процессов задаются переменными `LAB4_SCALE` (по умолчанию 40) и `LAB4_PROCS`
(по умолчанию `1,2,4,6,8,12,16`). Полноразмерный запуск на кластере со Slurm: `sbatch slurm/run_cluster.sh`.

## Проверки кода

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
```
