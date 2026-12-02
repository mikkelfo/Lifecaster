"""Self-check for UnpadSampler sharding. Run: python tests/test_sampler.py"""

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import WeightedRandomSampler

from lifecaster.sampler import UnpadSampler

WORLD = 3
LENGTHS = [(i * 7) % 50 + 1 for i in range(200)]


def make(weighted):
    inner = None
    if weighted:
        inner = WeightedRandomSampler([1.0] * len(LENGTHS), len(LENGTHS))
    return UnpadSampler(LENGTHS, n_tokens=100, max_seqlen=40, sampler=inner, shard=True)


def worker(rank, port, weighted, out):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    torch.manual_seed(
        rank
    )  # global RNG differs per rank; the sampler must not depend on it
    s = make(weighted)
    out[(rank, 0)] = list(s)
    s.set_epoch(1)
    out[(rank, 1)] = list(s)
    dist.destroy_process_group()


def check(weighted):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    out = mp.Manager().dict()
    mp.spawn(worker, args=(port, weighted, out), nprocs=WORLD)

    for epoch in (0, 1):
        s = make(weighted)
        s.set_epoch(epoch)
        full = list(s)  # no process group -> unsharded
        per_rank = [out[(r, epoch)] for r in range(WORLD)]
        assert len({len(b) for b in per_rank}) == 1, "ranks must get equal batch counts"
        flat = [tuple(b) for bs in per_rank for b in bs]
        if not weighted:
            assert len(flat) == len(set(flat)), "ranks must not share batches"
        assert len(flat) == len(full) // WORLD * WORLD
    assert out[(0, 0)] != out[(0, 1)], "order must change between epochs"


if __name__ == "__main__":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    check(weighted=False)
    check(weighted=True)
    print("sampler sharding ok")
