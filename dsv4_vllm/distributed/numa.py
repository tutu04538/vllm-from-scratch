"""PCIe-topology-aware NUMA CPU affinity binding for multi-GPU RTX 5090 servers.

On dual-socket PCIe-only 8xRTX 5090 hosts (e.g. GPU 0-3 on NUMA 0, GPU 4-7 on NUMA 1,
cross-group `SYS` UPI), pinning each rank BEFORE `ncclCommInitRank` ensures:
- NCCL host proxy threads and SHM staging buffers stay 100% NUMA-local to their GPU.
- Python scheduler / CUDA Graph launch threads avoid cross-UPI cache-line bouncing.
- FastAPI/Uvicorn frontend stays pinned to NUMA 0 (co-located with Rank 0's ZMQ IPC).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def parse_cpulist(spec: str) -> list[int]:
    """Parse Linux sysfs cpulist strings such as '0-35,72-107' into sorted CPU IDs."""
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def gpu_pci_bdf(device_index: int) -> str | None:
    """Return canonical lowercase Linux sysfs PCI BDF ('0000:16:00.0') for CUDA device."""
    try:
        props = torch.cuda.get_device_properties(device_index)
        domain = getattr(props, "pci_domain_id", 0)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if bus is None or dev is None:
            return None
        return f"{domain:04x}:{bus:02x}:{dev:02x}.0"
    except Exception:
        return None


def gpu_numa_info(device_index: int) -> dict[str, Any]:
    """Read Linux sysfs NUMA node and local CPU list for the given CUDA device."""
    bdf = gpu_pci_bdf(device_index)
    if bdf is None:
        return {"bdf": None, "numa_node": -1, "cpus": []}
    dev_dir = Path("/sys/bus/pci/devices") / bdf
    numa_node = -1
    cpus: list[int] = []
    try:
        numa_file = dev_dir / "numa_node"
        if numa_file.exists():
            numa_node = int(numa_file.read_text().strip())
    except Exception:
        numa_node = -1
    try:
        cpulist_file = dev_dir / "local_cpulist"
        if cpulist_file.exists():
            cpus = parse_cpulist(cpulist_file.read_text())
    except Exception:
        cpus = []
    if not cpus and numa_node >= 0:
        node_cpulist = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
        try:
            if node_cpulist.exists():
                cpus = parse_cpulist(node_cpulist.read_text())
        except Exception:
            cpus = []
    return {"bdf": bdf, "numa_node": numa_node, "cpus": cpus}


def bind_rank_to_gpu_numa(
    local_rank: int,
    *,
    set_torch_threads: int = 2,
) -> dict[str, Any]:
    """Pin the current process to the NUMA CPUs local to `local_rank`'s GPU.

    Must be called BEFORE `torch.distributed.init_process_group(backend="nccl")`
    so NCCL proxy/helper threads inherit the local NUMA affinity mask.
    """
    info = gpu_numa_info(local_rank)
    cpus = info["cpus"]
    bound = False
    if cpus and hasattr(os, "sched_setaffinity"):
        try:
            allowed = os.sched_getaffinity(0)
            target = sorted(set(cpus) & allowed) or cpus
            os.sched_setaffinity(0, set(target))
            bound = True
            info["bound_cpus"] = len(target)
        except OSError:
            bound = False
    if set_torch_threads > 0:
        try:
            torch.set_num_threads(set_torch_threads)
        except Exception:
            pass
    info["bound"] = bound
    return info


def numa_node_cpulist(numa_node: int = 0) -> list[int]:
    """Return CPU IDs belonging to Linux NUMA node `numa_node` (used to pin Rank-0 API server)."""
    p = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
    if not p.exists():
        return []
    try:
        return parse_cpulist(p.read_text())
    except Exception:
        return []
