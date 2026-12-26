#!/bin/bash
# Records the machine and the software versions.
cd "$(dirname "$0")/.." || exit 1
{ echo "# $(date -u +%FT%TZ)"
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|L1d|L2|L3|Hypervisor|Virtualization type'
  grep MemTotal /proc/meminfo
  uname -sr; . /etc/os-release; echo "$PRETTY_NAME"
  gcc --version | head -1
  mpirun --version | head -1
  echo "flags: $(grep '^CFLAGS' Makefile)"; } | tee logs/cpu_hardware.log
