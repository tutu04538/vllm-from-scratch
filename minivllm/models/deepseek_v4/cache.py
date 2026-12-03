"""Request-local sparse MLA pages, including the SM120 scale footer."""

import math

import torch


class Pages:
    def __init__(self, capacity, page_size, device):
        self.page_size = page_size
        self.data = torch.zeros(
            max(1, math.ceil(capacity / page_size)),
            page_size,
            584,
            dtype=torch.uint8,
            device=device,
        )


class RequestCache:
    def __init__(self, capacity, ratio, device, layer):
        self.capacity, self.ratio, self.layer = capacity, ratio, layer
        self.length = 0
        self.swa = Pages(capacity, 64, device)
        self.compressed = (
            Pages(capacity // ratio, 256 // ratio, device) if ratio else None
        )
        self.pool_states = {}
        self.index_pages = (
            torch.zeros(
                math.ceil(capacity / 256), 64, 132, device=device, dtype=torch.uint8
            )
            if ratio == 4
            else None
        )

    def reset(self):
        self.length = 0
        self.pool_states.clear()
