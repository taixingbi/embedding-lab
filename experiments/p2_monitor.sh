#!/bin/bash
# GPU utilisation (ioreg, no sudo), swap and memory-pressure level every 30 s.
while :; do
  u=$(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2)
  s=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/')
  echo "$(date +%s),$u,$s,$(sysctl -n kern.memorystatus_vm_pressure_level),$(memory_pressure | tail -1 | grep -o '[0-9]*')"; sleep 30
done
