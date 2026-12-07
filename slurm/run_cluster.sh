#!/bin/bash
# Полноразмерные наборы A, B, C на 1–64 процессах на кластере с Slurm.
# Запуск: sbatch slurm/run_cluster.sh   (из каталога lab4/)
#SBATCH --job-name=lab4-scaling
#SBATCH --nodes=4
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --exclusive
#SBATCH --output=report/slurm-%j.out

# Модули зависят от кластера; на «Ломоносове-2», например: module load openmpi python
module load openmpi python 2>/dev/null || true

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LAB4_SCALE=1
export LAB4_PROCS=1,2,4,8,16,32,64
# Внутри выделения Slurm процессы запускает srun (MPIEXEC подставляется вместо mpiexec).
export MPIEXEC=srun

python scripts/benchmark.py
python scripts/analyze.py
