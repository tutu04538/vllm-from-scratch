"""Execution options for the one-row decode path."""

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeOptions:
    parallel_shared_experts: bool = True
    fuse_c4_page_indices: bool = True
    group_ep_all_gather: bool = True

    @staticmethod
    def add_arguments(parser):
        for flag, help_text in (
            ("parallel-shared-experts", "overlap shared and routed experts"),
            ("fuse-c4-page-indices", "fuse C4 top-k physical address translation"),
            ("group-ep-all-gather", "group the three sequence-parallel EP input gathers"),
        ):
            parser.add_argument(
                f"--{flag}", action=argparse.BooleanOptionalAction, default=True,
                help=f"{help_text} for one-row decode (default: %(default)s)",
            )

    @classmethod
    def from_args(cls, args):
        return cls(args.parallel_shared_experts, args.fuse_c4_page_indices, args.group_ep_all_gather)
