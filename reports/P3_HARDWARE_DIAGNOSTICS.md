# Phase 3 hardware diagnostics

**The slowdown came from a second project using the same GPU. High swap was not enough to cause it.** With the GPU to itself, training returned to full speed and stayed there for the remaining runs.
Scores are not affected: every run had the same data, settings and number of steps.

## Evidence

One run (BGE L4, seed 2) was under way when the other project stopped using the GPU, at about 07:30 on 2027-01-01:

| | Before, GPU shared | After, GPU alone |
|---|---|---|
| Seconds per training step | 3.5 to 3.9 | 1.6 to 1.8 |
| Swap in use | 13.8 GB | 13.6 to 13.8 GB |
| GPU memory in use, all processes | up to 18.7 GB | up to 15.6 GB |
| GPU utilisation | 99% | 99% |
| macOS memory pressure | normal | normal |

- **Speed changed within about a minute; swap did not.**
- **Last night's timing fits.** Steps took 1.5 to 1.6 seconds until about 19:20 on 2026-12-31, then 3.4 to 10.9 until the session ended. The other project's first processed files appear at 19:20, and its model outputs run through the evening.
- **GPU utilisation is not a useful alarm.** It reads 99% whether one job runs or two.
- Memory may have made the worst stretches worse: swap reached 16.7 GB that evening. We did not separate the two for that period.

## Other checks before restarting

| Check | Result |
|---|---|
| Chip and memory | Apple M4, 32 GB |
| Temperature or power limits | None recorded by macOS |
| Disk space | 1.7 TB free on the project disk, 21 GB on the system disk |
| Memory released after each run | Yes. GPU memory fell to 0.1 GB after the last run, and swap did not grow over 12 MiniLM runs (13.6 to 13.5 GB) |
| Growth within a run | None seen. Peak GPU memory was 15.2 GB for BGE and 9.8 to 10.9 GB for MiniLM |
| Idle processes | Eight worker processes of an older project hold about 6.7 GB, almost all compressed or swapped out. They were left alone |

No setting was changed to gain speed, no other program was stopped, and the machine was not restarted.

## Run times

| Runs | Training, min | Encoding, min |
|---|---|---|
| BGE, GPU alone (5 runs) | 9.5 to 10.4 | 3.1 to 3.3 |
| BGE, GPU shared for some or all of the run (7 runs) | 14.4 to 52.7 | 3.2 to 7.3 |
| MiniLM, GPU alone (12 runs) | 4.7 to 5.0 | 1.6 to 1.7 |

The 13 runs of 2027-01-01 took 97 minutes in total.

## Advice for the next phase

- Run one GPU job at a time on this machine. Sharing slowed BGE training by a factor of 2 to 7.
- Watch **seconds per step**, not GPU utilisation or swap.
- Before starting, look for other training or inference processes: `ps -axo pid,etime,command | grep python`.

Data: `experiments/p3/hardware_2027-01-01.csv` (one sample every 30 seconds) and the step logs in `experiments/training/p3_*.json`.
