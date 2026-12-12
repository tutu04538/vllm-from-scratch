"""FCFS chunked prefill, async decode, and DSpark speculative scheduling for one TP4 replica."""

from collections import deque
from dataclasses import dataclass, field
from math import ceil


@dataclass(eq=False)
class Request:
    request_id: str
    all_token_ids: list[int]
    num_prompt_tokens: int
    max_tokens: int
    stop_ids: frozenset[int]
    num_computed_tokens: int = 0
    num_output_placeholders: int = 0
    is_prefill_chunk: bool = False
    spec_token_ids: list[int] = field(default_factory=list)

    @property
    def num_tokens(self):
        return len(self.all_token_ids)

    @property
    def num_output_tokens(self):
        return self.num_tokens - self.num_prompt_tokens


class PagePool:
    """Physical page zero is reserved for padding during capture and replay."""

    def __init__(self, num_blocks, page_size):
        self.free = deque(range(1, num_blocks))
        self.pages = {}
        self.page_size = page_size

    def num_free_blocks(self):
        return len(self.free)

    def allocate(self, req, count, check_history=False):
        pages = self.pages.get(req.request_id, ())
        end = req.num_computed_tokens + count
        fit = max(end, req.num_tokens) if check_history else end
        if ceil(fit / self.page_size) > len(pages) + len(self.free):
            return False
        missing = ceil(end / self.page_size) - len(pages)
        if missing:
            new = self.pages.setdefault(req.request_id, [])
            new.extend(self.free.popleft() for _ in range(missing))
        return True

    def release(self, key):
        self.free.extendleft(self.pages.pop(key, ()))


@dataclass
class Plan:
    num_scheduled_tokens: dict[str, int]
    preempted_req_ids: list[str]
    scheduled_spec_decode_tokens: dict[str, list[int]] = field(default_factory=dict)


class Scheduler:
    def __init__(self, pool, max_len, max_requests, budget, reserve_history, asynchronous):
        self.pool = pool
        self.max_len = max_len
        self.max_requests = max_requests
        self.budget = budget
        self.reserve_history = reserve_history
        self.asynchronous = asynchronous
        self.num_spec_tokens = 0
        self.requests = {}
        self.running = []
        self.waiting = deque()
        self.num_preemptions = 0

    @property
    def overlap(self):
        return self.asynchronous

    @overlap.setter
    def overlap(self, value):
        self.asynchronous = bool(value)

    def add_request(self, req):
        self.requests[req.request_id] = req
        self.waiting.append(req)

    def remove(self, key):
        req = self.requests.pop(key, None)
        if req is None:
            return False
        if req in self.running:
            self.running.remove(req)
        else:
            self.waiting.remove(req)
        self.pool.release(key)
        return True

    def _count(self, req, remaining):
        start = req.num_computed_tokens
        return min(
            req.num_tokens + req.num_output_placeholders - start,
            remaining,
            self.max_len - 1 - start,
        )

    def schedule(self):
        remaining = self.budget
        counts, preempted, spec_tokens = {}, [], {}
        i = 0
        while remaining and i < len(self.running):
            req = self.running[i]
            base = self._count(req, remaining)
            if base <= 0:
                i += 1
                continue
            draft = ()
            if (
                self.num_spec_tokens > 0
                and req.spec_token_ids
                and not self.asynchronous
                and req.num_computed_tokens == req.num_tokens - 1
            ):
                room = min(
                    self.num_spec_tokens,
                    len(req.spec_token_ids),
                    remaining - base,
                    self.max_len - 1 - (req.num_computed_tokens + base),
                )
                if room > 0:
                    draft = tuple(req.spec_token_ids[:room])
            count = base + len(draft)
            while not self.pool.allocate(req, count):
                victim = self.running.pop()
                self.pool.release(victim.request_id)
                victim.num_computed_tokens = victim.num_output_placeholders = 0
                victim.spec_token_ids = []
                self.waiting.appendleft(victim)
                preempted.append(victim.request_id)
                self.num_preemptions += 1
                if victim is req:
                    break
            else:
                counts[req.request_id] = count
                if draft:
                    spec_tokens[req.request_id] = list(draft)
                req.spec_token_ids = []
                remaining -= count
                i += 1
                continue
            break

        while (
            self.waiting
            and remaining
            and len(self.running) < self.max_requests
            and not preempted
        ):
            req = self.waiting[0]
            count = self._count(req, remaining)
            if count <= 0 or not self.pool.allocate(req, count, self.reserve_history):
                break
            self.running.append(self.waiting.popleft())
            counts[req.request_id] = count
            remaining -= count

        for key, count in counts.items():
            req = self.requests[key]
            req.num_computed_tokens += count
            target = (
                req.num_tokens
                + req.num_output_placeholders
                + len(spec_tokens.get(key, ()))
            )
            req.is_prefill_chunk = req.num_computed_tokens < target
            if self.asynchronous and not req.is_prefill_chunk:
                req.num_output_placeholders += 1
        return Plan(counts, preempted, spec_tokens)

    def commit_token(self, req, token):
        _, reason = self.commit_tokens(req, [token], num_scheduled_spec=0)
        return reason

    def commit_tokens(self, req, tokens, num_scheduled_spec=0):
        committed = []
        reason = None
        for token in tokens:
            req.all_token_ids.append(token)
            committed.append(token)
            if token in req.stop_ids:
                reason = "stop"
                break
            if req.num_tokens >= self.max_len or req.num_output_tokens >= req.max_tokens:
                reason = "length"
                break
        if self.asynchronous:
            req.num_output_placeholders -= 1
        if num_scheduled_spec:
            rejected = num_scheduled_spec - max(0, len(committed) - 1)
            if rejected:
                req.num_computed_tokens -= rejected
        return committed, reason
