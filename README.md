# Вариант 8: метод фиктивных областей, PCG, OpenMP / MPI / MPI+OpenMP

## Состав

- `src/common.h` - общая часть (параметры задачи, коэффициенты схемы, разбор аргументов, запись решения)
- `src/seq.cpp` - последовательная программа
- `src/omp.cpp` - OpenMP
- `src/mpi_omp.cpp` - MPI; со сборкой с `-fopenmp` - гибрид MPI+OpenMP
- `Makefile` - сборка `seq`, `omp`, `mpi`, `hybrid`
- `scripts/polus_submit.sh` - последовательная, OpenMP до 8 нитей и MPI через `mpisubmit.pl`
- `scripts/polus_affinity.sh` - OpenMP на 16 и 32 нитях через `bsub` с affinity
- `scripts/polus_hybrid.sh` - MPI+OpenMP через `bsub` с affinity
- `scripts/collect_results.py` - сбор логов в `out/results.json`
- `scripts/make_figures.py` - таблицы и графики
- `scripts/proto.py`, `scripts/validate.py` - проверка на Python (numpy, scipy)

## Запуск программ

    ./seq M N [-o файл] [-j]
    ./omp M N -t ПОТОКИ [-o файл]
    mpirun -np P ./mpi M N
    mpirun -np P ./hybrid M N -t ПОТОКИ

`M N` - число разбиений по x и y. `-o` записывает решение в файл, `-j` включает контроль монотонности J.
Программа печатает строку `RESULT ...` (время решения, число итераций, невязка, J), MPI-версии - еще и `DECOMP ...`.

## Полюс

1. Скопировать папку на Полюс: `scp -i ~/.ssh/КЛЮЧ -r variant8 ЛОГИН@polus.hpc.cs.msu.ru:~/`
2. Собрать: `make CPU_ARCH=-mcpu=native` (на Power с GCC). Если компилятор не принимает этот флаг, использовать `make`.
3. Последовательная, OpenMP до 8 нитей, MPI: `bash scripts/polus_submit.sh` (через `mpisubmit.pl`, логи в `logs/`).
4. OpenMP на 16 и 32 нитях: `bash scripts/polus_affinity.sh` (`bsub -R "affinity[core(N)]"` и
   `/polusfs/lsf/openmp/launchOpenMP.py`, по 8 нитей на ядро; логи в `logs_omp/`).
   `mpisubmit.pl` не запускает один процесс больше чем с 8 нитями.
5. MPI+OpenMP: `bash scripts/polus_hybrid.sh` (`bsub -n P -R "affinity[core(1)]"`, логи в `logs_hyb/`).
   Через `mpisubmit.pl` гибрид при 2 и более процессах работал в ~100 раз медленнее.
6. У всех скриптов: `DRY=1` печатает команды без отправки, `ONLY='регулярное выражение'` отбирает задачи по имени,
   `REPS_SMALL`, `REPS_BIG` задают число повторов. В очереди short одновременно идут до 4 задач пользователя.
7. Следить: `bjobs`, снять задачу: `bkill НОМЕР`. Готово, когда `bjobs` отвечает `No unfinished job found`.
8. Упаковать: `tar czf results.tgz logs logs_omp logs_hyb out`.

## Обработка

    python3 scripts/collect_results.py logs logs_omp logs_hyb out/results.json
    python3 scripts/make_figures.py out/results.json out/seq_80.bin out

Результат в `out/`: `tables.md`, `tables.json`, `fig_solution.png`, `fig_speedup.png`, `fig_speedup80.png`.
Если одна конфигурация есть в нескольких папках, берется последняя из перечисленных.
Ускорение считается как время последовательной программы на той же сетке, деленное на время запуска; в таблицы берется минимум из повторов.
