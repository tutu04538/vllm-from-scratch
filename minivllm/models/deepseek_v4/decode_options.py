"""Execution options for the decode path."""

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeOptions:
    parallel_shared_experts: bool = True
    fuse_c4_page_indices: bool = True
    group_ep_all_gather: bool = True

    shared_max_rows: int = 1
    c4_max_rows: int = 1
    ep_gather_max_rows: int = 1

    def __post_init__(self):
        if min(self.shared_max_rows, self.c4_max_rows, self.ep_gather_max_rows) < 1:
            raise ValueError("decode row limits must be positive")

    @staticmethod
    def add_arguments(parser):
        for flag, help_text in (
            ("parallel-shared-experts", "overlap shared and routed experts"),
            ("fuse-c4-page-indices", "fuse C4 top-k physical address translation"),
            ("group-ep-all-gather", "group the three sequence-parallel EP input gathers"),
        ):
            parser.add_argument(
                f"--{flag}", action=argparse.BooleanOptionalAction, default=True,
                help=f"{help_text} during decode (default: %(default)s)",
            )

        defaults = DecodeOptions()
        for name in ("shared_max_rows", "c4_max_rows", "ep_gather_max_rows"):
            parser.add_argument(
                "--" + name.replace("_", "-"), type=int, default=getattr(defaults, name),
                help="largest per-replica decode bucket for this optimization (default: %(default)s)",
            )

    @classmethod
    def from_args(cls, args):
        return cls(
            args.parallel_shared_experts, args.fuse_c4_page_indices, args.group_ep_all_gather,
            args.shared_max_rows, args.c4_max_rows, args.ep_gather_max_rows,
        )
