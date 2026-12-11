# Вариант 8. Запуск MPI + CUDA

## Компьютер с Ubuntu

Нужны видеокарта NVIDIA, драйвер, CUDA Toolkit с nvcc и Open MPI с заголовками. В Windows используй Ubuntu в WSL 2 с драйвером NVIDIA на стороне Windows. Внутри WSL устанавливай Toolkit без драйвера Linux.

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev python3 python3-matplotlib unzip
nvidia-smi --query-gpu=name,compute_cap,memory.free --format=csv
nvcc --version
mpicc --showme
```

[Установка CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Параметр ARCH выбирай по вычислительной возможности карты. Для CC 8.6 это sm_86, для Tesla P100 — sm_60 (CUDA 12.x или штатная CUDA 9.1 на Полюсе), для CC 3.5 — sm_35 с совместимым старым Toolkit, например CUDA 11.8. После смены ARCH выполни make clean.

В распакованном каталоге variant8 выполни:

```bash
make -j4 all cuda ARCH=sm_86 HOST_COMP=mpicc
python3 bench_cuda.py 80 80 --check --out check80
```

На двух выделенных GPU добавь --gpus 2. Проверка сравнит решение по всем узлам и запишет max_abs_error. Для двух GPU на одном узле каждый процесс должен видеть общий список обеих выделенных карт. На одной GPU можно проверить однопроцессный вариант, а двухпроцессный запуск выполнить на Полюсе.

## Времена

```bash
python3 bench_cuda.py 800 1200 --cores 4 --threads 2 --steps 100 --repeats 1 --out probe --mpi-options='--bind-to none'
```

Это короткий пробный прогон. Для полного эксперимента подставь фактически доступное число физических ядер и аппаратных нитей на ядро. На Полюсе по заданию нужны 20 MPI-процессов, 20 × 8 для гибридного CPU-варианта и отдельные замеры на 1 и 2 GPU. Используй выделенный вычислительный узел. Времена домашнего ПК и Полюса относятся к разным сериям замеров.

Подбери сетку, на которой массивы займут большую часть свободной памяти одной GPU с запасом. Оценка для одного CUDA-процесса — 48 × M × N байт, для последовательного — около 56 × M × N байт RAM. Строка GPU показывает точные размеры рабочих массивов и свободную память. На той же сетке две GPU делят объём примерно пополам. Чтобы дополнительно проверить заполнение обеих GPU, увеличь сетку отдельной серией. Число шагов для итоговых замеров подбери по пробному запуску так, чтобы самый медленный вариант укладывался в 3–5 минут. Число шагов и сетка внутри одной серии должны совпадать. Для проверки решения по узлам используется отдельный запуск до сходимости.

Скрипт записывает каждый прогон в отдельный лог, времена в times.csv, ускорение и эффективность в speedup.csv. При установленном Matplotlib он строит два графика. Для следующего вызова выбери новую папку --out. Если сравниваемые версии выполнили разное число итераций, скрипт сохраняет времена и пропускает расчёт ускорений.

Поля профиля приведены в секундах. solve — итерационная часть, total — время до служебной итоговой редукции и MPI_Finalize, длительность MPI_Finalize отдельно указана для нулевого процесса. ap, wr и p — три вычислительных прохода итерации. init и start учитывают подготовку, finish — контроль решения и завершение, gpu_reduce — отдельное ядро сведения частичных сумм, d2h/h2d — копирования, halo/collective — обмены границами и коллективные операции. Показаны максимумы по рангам. Некоторые фазы входят в более крупные интервалы, поэтому суммирование столбцов профиля некорректно.

## Полюс

На узлах с P100 используется sm_60. Сборка и запуск MPI + CUDA выполняются с Open MPI. Подключи Open MPI командой source /polusfs/setenv/setup.OpenMPI. Утилита mpisubmit.pl в проверенном окружении подключает Spectrum MPI, поэтому задания CUDA отправляются напрямую через bsub с явной загрузкой Open MPI:

```bash
source /polusfs/setenv/setup.OpenMPI
make -j4 all cuda ARCH=sm_60 HOST_COMP=mpicc
mkdir -p logs
bsub -q short -n 1 -W 00:15 -gpu 'num=1:mode=exclusive_process' -o 'logs/gpu1.%J.out' -e 'logs/gpu1.%J.err' bash -c 'unset OPAL_PREFIX; source /polusfs/setenv/setup.OpenMPI && OMP_NUM_THREADS=1 mpiexec -n 1 ./cuda 80 80 -o logs/gpu1.bin'
bsub -q short -n 2 -R 'span[hosts=1]' -W 00:15 -gpu 'num=2:mode=exclusive_process' -o 'logs/gpu2.%J.out' -e 'logs/gpu2.%J.err' bash -c 'unset OPAL_PREFIX; source /polusfs/setenv/setup.OpenMPI && OMP_NUM_THREADS=1 mpiexec -n 2 ./cuda 80 80 -o logs/gpu2.bin'
```

В успешном двухпроцессном запуске вывод содержит две строки GPU с device=0 и device=1 и строку RESULT с procs=2 и converged=1. [Документация Полюса](https://hpc.cs.msu.ru/node/244).

## Репозиторий для сдачи

В архиве есть variant8-cuda.git.bundle с историей. Для клонирования: git clone variant8-cuda.git.bundle variant8-git. В ветке sequential сохранён последовательный исходник, в main — реализации и инструкция. Для сдачи опубликуй репозиторий, доступный проверяющему, и добавь его ссылку в отчёт. Пришли папку с результатами и ссылку на репозиторий, чтобы можно было заполнить экспериментальный раздел.
