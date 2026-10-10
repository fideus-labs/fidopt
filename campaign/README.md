# The baseline campaign

Every baseline on every dataset it applies to, on one machine that runs alone once started: about 600 runs of a method
on a dataset, one worker per GPU and CPU workers alongside.

**The machine.** An NVIDIA GPU of compute capability 7.5 or more with a driver >= 580 (the methods use CUDA 13), an
x86_64 CPU with AVX2, Ubuntu 26.04 as root (or the `ubuntu:26.04` image run with `--gpus all`), 200 GB of disk,
internet, and a Hugging Face token that can read the private corpus. From the times measured so far, the work is
about 55 GPU hours on an RTX 3090 and 90 to 140 hours of 8-thread CPU workers: one GPU of 48 GB or more (on 24 GB
some methods run out of memory on large volumes), 64 cores and 256 GB of RAM finish in about a day; fewer cores only
take longer.

```bash
git clone https://github.com/fideus-labs/ImagingBenchmarks && cd ImagingBenchmarks
HF_TOKEN=hf_... campaign/setup.sh        # packages, corpus (50 GB) and its checksums, every method; rerun to resume
.venv/bin/python campaign/campaign.py start <machine-name>   # e.g. inception-h100-epyc9654: rows go to results/<machine-name>/
.venv/bin/python campaign/campaign.py status                 # lines left, each worker's last run, GPU use
```

`setup.sh` logs to `../imbench-work/setup.log` and ends with `SETUP DONE`; a method whose setup failed is named there
with its log. After a stop or a reboot, `start` again: finished cases are skipped. `campaign.py stop` lets the workers
finish their current dataset.

**When it is done** (`status` shows no line left and every worker stopped), send back the rows, previews and logs:

```bash
tar czf campaign.tgz results/<machine-name> ../imbench-work/previews ../imbench-work/queue ../imbench-work/setup.log
```
