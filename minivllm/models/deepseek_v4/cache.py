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
