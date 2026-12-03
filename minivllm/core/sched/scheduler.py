"""Scheduler：把"谁这一轮算几个 token"算出来，并把进度记在自己这边。

对应 vLLM `v1/core/sched/scheduler.py`。本关是**同步单卡子集**：没有 encoder/connector/指标，
但块分配、前缀命中、抢占恢复、priority 这条主线是与本机对齐的。

### 它拥有什么

`requests` / `waiting` / `running` / `kv_cache_manager` / `finished_req_ids`。**请求的进度
（`num_computed_tokens`）由它自己维护**——执行侧只收到一份旧进度快照，不回头改 Scheduler
的对象。

### 一轮的顺序（196 §5）

1. 先排 running：算 token 数 → `allocate_slots`；失败就**抢占**一个 victim（撤销它本轮的
   计划、退回预算、释放块、放回 waiting）再重试，直到成功或者连自己都被抢占；
2. **本轮发生过抢占就不接纳 waiting**（`if not preempted_reqs`）：否则刚释放的块立刻被新请求
   吃掉，被抢占的请求永远回不来；
3. 接纳 waiting：先查**前缀命中**，再按"命中 + 已有 + 新增"核算容量；
4. 打包快照（进度是**旧值**）；5. `_update_after_schedule()` 才推进进度。

### 抢占不是"重新创建一个请求"（196 §6）

    free 块 → status = PREEMPTED → num_computed_tokens = 0 → spec 清空
    → num_preemptions += 1 → 原对象放回 waiting 队首

prompt、已提交输出、优先级、采样配置、**块 hash 链**都保留。恢复时 `get_computed_blocks()`
可能命中已经留在池子里的完整块，所以不必从物理位置 0 全部重算。

### 前缀缓存的发布时机（本关的显式教学差异）

发布（把完整块登记进索引）发生在**结果处理之后**（`update_from_output` 里调
`kv_cache_manager.cache_blocks`），而不是 vLLM 那样在 `allocate_slots` 里顺手发布。理由是
"发布的块必须已经写完 KV"这条安全性要求最直白：本轮的 KV 在 forward 之后才成立。
代价是放弃了一些更早的命中机会——是性能差异，不是正确性差异（197 §4 要求写进差异账本）。
"""

from ...request import Request, RequestStatus
from ...spec_decode.metrics import SpecDecodingStats
from ...spec_decode.utils import update_scheduler_for_invalid_drafts
from ..kv_cache_utils import BlockHasher
from .output import CachedRequestData, NewRequestData, SchedulerOutput
from .request_queue import create_request_queue
from .utils import check_stop

# 一轮最多采样出几个 token（普通解码就是 1；57E 投机时按验证结果变）。
_NUM_SAMPLED_TOKENS_PER_STEP = 1

# 连续多少轮排不出任何 token 就认定卡住（教学保护，见模块头）
_MAX_NO_PROGRESS_STEPS = 2

# 最近的 trace 保留多少轮（够了；trace 是给人看的，不是日志系统）
_MAX_TRACE_STEPS = 200


#: 每步每请求采样的 token 数（自回归模型恒为 1）。异步调度的占位宽度 =
#: `num_sampled_tokens_per_step + 本轮采用的草稿数`（上游同名字段）。
NUM_SAMPLED_TOKENS_PER_STEP = 1


class Scheduler:
    def __init__(self, scheduler_config, kv_cache_manager, max_model_len: int,
                 speculative_config=None, structured_output_manager=None,
                 use_v2_model_runner: bool = False) -> None:
        # 投机只影响两件事：预算里**算上草稿**（`num_tokens_with_spec` 已经含了）、
        # 以及把草稿发给执行侧。所以这里只需要"开没开"这一条信息。
        self.speculative_config = speculative_config
        # 68 关：结构化输出的管理器由引擎建（它持有 grammar 编译环境），Scheduler 只调它
        # 三件事：算掩码、判断要不要推进、收草稿时裁剪（上游同一条分工）。
        self.structured_output_manager = structured_output_manager
        self.num_spec_tokens = (speculative_config.num_speculative_tokens
                                if speculative_config is not None else 0)
        # 71 关：动态投机长度的**稠密查找表**（`dense_schedule[批大小] = K`），索引 0 不用。
        # 名字与上游一致（`Scheduler.dynamic_sd_lookup`，`scheduler.py:257-263`）。它是
        # **唯一权威**：本轮的 K 就是 `dynamic_sd_lookup[len(num_scheduled_tokens)]`，
        # 不在别处再算一遍。None = 关（固定用 `num_spec_tokens`）。
        self.dynamic_sd_lookup: list[int] | None = None
        if speculative_config is not None and \
                speculative_config.uses_dynamic_speculative_decoding():
            from ...spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

            self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                speculative_config.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=scheduler_config.max_num_seqs,
                vllm_num_speculative_tokens=self.num_spec_tokens)
        # 给提议者预留的 KV 槽位（vLLM `VllmConfig.num_lookahead_tokens` 的规则）：
        # draft 模型要往 target query 之外写 K 个位置，所以预留 K 个；ngram 不写 KV → 0。
        # 63 关：EAGLE 的 draft 也自己写 K 个位置的 KV（和 draft_model 一样要预留）；
        # ngram/suffix/custom 不写 KV → 0。
        # 71 关：预留按**最大** K（`num_spec_tokens`）——它是容量，逐轮 K 只会更小，
        # 所以动态表不需要改这里的口径（工作区/块表也不随 K 重开）。
        self.num_lookahead_tokens = (
            self.num_spec_tokens
            if speculative_config is not None
            and (speculative_config.method == "draft_model" or speculative_config.use_eagle())
            else 0)
        # 58：**第二份预算**。draft 第一遍要吃 target 本轮刚采出的 token，所以每条被调度的
        # 请求在输入工作区里多占 `draft_slots` 行（普通 draft=1，ngram=0）。
        # 与 `num_lookahead_tokens`（KV 位置）不是一回事，见 docs/step58_alignment.md。
        self.draft_slots = (speculative_config.max_num_new_slots_for_drafting
                            if speculative_config is not None else 0)
        self.max_num_seqs = scheduler_config.max_num_seqs
        self.scheduler_reserve_full_isl = scheduler_config.scheduler_reserve_full_isl
        # 两份预算的**起点**在本地数值相同（本关没有 encoder 预算），但含义不同：
        #   token budget：本轮 target 最多执行多少 query token（上游 max_num_scheduled_tokens）
        #   input budget：draft 第一遍工作区最多容纳多少行（上游 max_num_batched_tokens）
        self.max_num_scheduled_tokens = scheduler_config.max_num_batched_tokens
        self.max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        if self.max_num_batched_tokens < _NUM_SAMPLED_TOKENS_PER_STEP + self.draft_slots:
            raise ValueError(
                f"输入工作区容量 max_num_batched_tokens={self.max_num_batched_tokens} 装不下"
                f"「至少 {_NUM_SAMPLED_TOKENS_PER_STEP} 个 target token + "
                f"{self.draft_slots} 行 draft 额外输入」：开投机时把 "
                f"max_num_batched_tokens 调到至少 "
                f"{_NUM_SAMPLED_TOKENS_PER_STEP + self.draft_slots}，否则 draft 第一遍"
                f"永远放不下任何请求（不空转，直接拒绝这个配置）")

        self.policy = scheduler_config.policy
        self.max_model_len = max_model_len
        self.kv_cache_manager = kv_cache_manager
        # 59：接受率统计。上游把它放进 `SchedulerStats` 随 `EngineCoreOutputs` 送前端；
        # 本项目没有指标前端，所以留**最近一步**的这一份给测试/demo 读（每步重建）。
        self.spec_decoding_stats = None

        # 前缀缓存的 hash 计算器：**只在开了缓存时才有**。没有它 → `block_hashes` 为空 →
        # 命中查询与发布都是空操作（"关掉缓存就跑同一套代码的另一条分支"）。
        self.enable_prefix_caching = bool(kv_cache_manager.enable_caching)
        self.block_hasher = (BlockHasher(kv_cache_manager.block_size)
                             if self.enable_prefix_caching else None)

        self.requests: dict[str, Request] = {}
        self.waiting = create_request_queue(self.policy)
        self.running: list[Request] = []
        # 已经结束、但还没送到执行侧的请求 ID。**下一轮**的 SchedulerOutput 才带走它
        # （执行侧据此删掉缓存的请求状态），所以"最后一个请求结束"之后还需要一轮清理。
        self.finished_req_ids: set[str] = set()
        self.reset_preempted_req_ids: set[str] = set()
        # 上一轮被调度的请求：不在里面的请求要带上完整 token 历史（执行侧可能没有它的状态）
        self.prev_step_scheduled_req_ids: set[str] = set()
        # 73 关：执行路径是 V2 还是 V1。差别只有两处打包口径（上游 `scheduler.py` 同样只在
        # 这两处分支）：① 恢复（抢占后重排）的请求按 **NewRequestData** 发，并带上
        # `prefill_token_ids`（V2 的常驻状态要一次性建好）；② 续跑请求不再随包带
        # `all_token_ids`（V2 的状态在 runner 里按 slot 常驻，不需要重建）。
        self.use_v2_model_runner = use_v2_model_runner

        # 统计与 trace（测试与排查用；vLLM 放 metrics）
        self.num_steps = 0
        self.num_no_progress_steps = 0
        self.num_preemptions = 0
        self.trace: list[dict] = []
        # 最近一轮结束时两份预算的余额（只读账本，不参与决策；测试直接查它）
        self.last_token_budget: int | None = None
        self.last_input_budget: int | None = None

    # -------- 请求进入/离开 --------

    def add_request(self, request: Request) -> None:
        """只做入队与登记。ID 冲突立即报错，两种情况都算冲突：

        - 活动请求里已经有它；
        - **它刚结束、但"可以清理了"的消息还没送到执行侧**（还在 `finished_req_ids` 里）。

        第二条为什么必要：下一轮的包里会**同时**出现"要清理 `r1`"和"新来的 `r1`"，执行侧
        先处理哪个都会把状态搞乱。vLLM 用代际编号（generation）解决；本关的选择是**直接
        禁止复用**——等清理消息送出去（一轮之后）再复用就可以。"""
        if request.request_id in self.requests:
            raise ValueError(
                f"活动请求里已经有 {request.request_id!r}：同一时刻不允许两个活动对象用同一个 ID")
        if request.request_id in self.finished_req_ids:
            raise ValueError(
                f"{request.request_id!r} 刚结束，但它的清理消息还没送到执行侧；"
                f"此时复用同一个 ID 会让下一轮的包同时包含「清理 r1」与「新增 r1」，"
                f"执行侧的请求状态必然错乱。等下一轮（清理消息送出去）之后再复用。")
        # 没挂 hash 计算器的请求（如直接构造的 Request）在这里补上：hash 链必须从请求
        # 一出生就跟着 token 历史走，中途补算会漏掉已经确定的块
        if self.block_hasher is not None:
            request.attach_block_hasher(self.block_hasher)
        request.status = RequestStatus.WAITING
        self.waiting.add_request(request)
        self.requests[request.request_id] = request

    def has_unfinished_requests(self) -> bool:
        return bool(self.running) or bool(self.waiting)

    def has_finished_requests(self) -> bool:
        """有请求结束、但执行侧还没收到那条清理消息。"""
        return bool(self.finished_req_ids)

    def has_requests(self) -> bool:
        """引擎是否还该继续 step：还有活干，或者还有清理消息没送出去。"""
        return self.has_unfinished_requests() or self.has_finished_requests()

    def get_request_counts(self) -> tuple[int, int]:
        return len(self.running), len(self.waiting)

    # -------- 一轮调度 --------

    def _invalidate_stale_drafts(self) -> None:
        """作废"跨了轮次"的草稿：请求上一轮没被调度，它的草稿与 q 已经不同源。

        契约（205 §4.2 的建议，本关选"作废"这条简单路径）：**草稿只活一轮**。
        轮 t 提的草稿只允许在轮 t+1 被采用；如果 t+1 因为预算/抢占没排到这条请求，
        那么 t+1 的执行端只保留"t+1 提的那批"概率 q，t 的 q 已经丢了——token IDs 还在
        请求上，q 却没了，采用它就会在拒绝采样里拿错误的 q 去算接受率。

        所以这里在**计算采用数、打包 SchedulerOutput 之前**把旧草稿清掉：该请求本轮按
        K=0 正常算一次，之后执行端会重新提议一批同源的草稿。代价是少一轮投机机会，
        换来的是"草稿与 q 要么成对存在、要么成对消失"。

        只清 running：抢占走 `_preempt_request()`（那里已经清过），新请求本来就没有草稿。
        """
        for request in self.running:
            if request.spec_token_ids and request.request_id not in self.prev_step_scheduled_req_ids:
                request.spec_token_ids = []

    def schedule(self) -> SchedulerOutput:
        self.num_steps += 1
        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        req_to_new_blocks: dict[str, object] = {}
        num_scheduled_tokens: dict[str, int] = {}
        num_hit_tokens: dict[str, int] = {}
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        preempted_reqs: list[Request] = []
        # 两份预算：target 的 token 预算 + draft 第一遍的输入工作区预算（58）
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.max_num_batched_tokens
        draft_slots = self.draft_slots

        # ---- 0) 先作废"断代"的草稿（必须在算采用数之前）----
        self._invalidate_stale_drafts()

        # ---- 1) 先排 running（用下标遍历而不是 for：抢占要在循环里删元素）----
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            if input_budget <= draft_slots:
                # 输入工作区连"每请求必修的额外行"都放不下了：排在后面的这轮都别排
                # （上游 running/waiting 两条循环都有这条守卫）
                break
            request = self.running[req_index]
            num_new_tokens = self._num_new_tokens(request, token_budget, input_budget)
            if num_new_tokens == 0:
                # 没有新 token 可算（例如已到上下文上限，或工作区只够留额外行）。
                # **跳过它、继续看后面的**——vLLM 在这里也是 continue，允许后面的请求先跑。
                req_index += 1
                continue

            # 分配失败 → 抢占 victim → 重试（直到成功，或者连自己都被抢占）
            new_blocks = None
            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request, num_new_tokens,
                    num_lookahead_tokens=self.num_lookahead_tokens)
                if new_blocks is not None:
                    break
                victim = self._pick_victim()
                if victim is None:
                    break
                victim_index = self.running.index(victim)
                if victim_index < req_index:
                    req_index -= 1
                del self.running[victim_index]
                # victim 可能**已经在本轮计划里**：撤销它的记录并把**两份预算**都退回来，
                # 否则那些已经释放的块/工作区会被发到执行侧（196 §5 明确点名的坑；
                # 草稿计划也要一起删，否则会留下"请求不跑了、草稿还在计划里"的残余）
                if victim in scheduled_running_reqs:
                    scheduled_running_reqs.remove(victim)
                    restored = num_scheduled_tokens.pop(victim.request_id)
                    token_budget += restored
                    input_budget += restored + draft_slots
                    req_to_new_blocks.pop(victim.request_id, None)
                    scheduled_spec_decode_tokens.pop(victim.request_id, None)
                self._preempt_request(victim)
                preempted_reqs.append(victim)
                if victim is request:
                    # 能抢的都抢完了，连它自己都下去了：本轮这条排不了
                    new_blocks = None
                    break
            if new_blocks is None:
                # 排不下：**停止本轮的 running 排序**（后面的请求下一轮再说）。
                # 注意这里不 break 出整个 schedule()，仍然要走打包与进度更新。
                break

            scheduled_running_reqs.append(request)
            req_to_new_blocks[request.request_id] = new_blocks
            num_scheduled_tokens[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            req_index += 1

            # 投机：把本轮**实际采用**的草稿前缀发给执行侧。
            # `num_new_tokens + num_computed_tokens - num_tokens` 就是"本轮要算的 token 里
            # 超出已提交历史的那部分" = 采用的草稿数（预算不够时自动截短，多余的草稿丢掉——
            # 它们没被验证，留着下一轮就会拿旧草稿去对新的历史）
            if request.spec_token_ids:
                # 异步调度下 `num_tokens_with_spec` 里含**占位符**（还没兑现的输出位置），
                # 所以要减掉 `num_output_placeholders` 才是"本轮真正要验证的草稿数"
                # （上游同一行公式：`num_new_tokens + num_computed_tokens - num_tokens
                #  - num_output_placeholders`）。
                num_spec_tokens = (num_new_tokens + request.num_computed_tokens
                                   - request.num_tokens
                                   - request.num_output_placeholders)
                if num_spec_tokens > 0:
                    scheduled_spec_decode_tokens[request.request_id] = \
                        request.spec_token_ids[:num_spec_tokens]
                request.spec_token_ids = []

        # ---- 2) 再接纳 waiting：**本轮发生过抢占就不接纳**（196 §5.6）----
        while self.waiting and token_budget > 0 and not preempted_reqs:
            if input_budget <= draft_slots:
                break
            # 只数 running：本轮刚接纳的请求已经 append 进 running 了，
            # 再和 scheduled_new_reqs 相加会把同一条数两遍（那一版会让并发上限变成一半）
            if len(self.running) >= self.max_num_seqs:
                break
            request = self.waiting.peek_request()

            # 前缀命中：能白拿多少 token 的 KV（关缓存时恒为 0）
            computed_blocks, num_new_computed_tokens = self.kv_cache_manager.get_computed_blocks(request)
            start = request.num_computed_tokens + num_new_computed_tokens
            num_new_tokens = self._num_new_tokens(request, token_budget, input_budget,
                                                 start=start)
            if num_new_tokens == 0:
                break

            new_blocks = self.kv_cache_manager.allocate_slots(
                request, num_new_tokens, num_new_computed_tokens=num_new_computed_tokens,
                new_computed_blocks=computed_blocks,
                num_lookahead_tokens=self.num_lookahead_tokens,
                full_sequence_must_fit=self.scheduler_reserve_full_isl)
            if new_blocks is None:
                # 分配失败**什么都不改**：请求留在 waiting，下一轮再看（不许半个成功的块表）
                break

            was_preempted = request.status == RequestStatus.PREEMPTED
            self.waiting.pop_request()
            # 命中要在**打包快照之前**生效：本轮的起点就是"命中 + 已有进度"，
            # 执行侧据此跳过这段 token 的计算、直接读共享块的 KV
            request.num_computed_tokens = start
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            if was_preempted:
                scheduled_resumed_reqs.append(request)
            else:
                scheduled_new_reqs.append(request)
            if num_new_computed_tokens:
                num_hit_tokens[request.request_id] = num_new_computed_tokens
            # 首次接纳/恢复发的是**整张**块表（命中块 + 新块），之后每轮只发增量
            req_to_new_blocks[request.request_id] = self.kv_cache_manager.get_blocks(
                request.request_id)
            num_scheduled_tokens[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots

        # 打包之前把两份预算的约束**断言住**（上游在同一处断言）：
        #   Σ target 行数 ≤ token 预算；Σ(target 行数 + draft 额外行) ≤ 工作区容量
        # 把不变量写在这里，后面改调度时不会悄悄破坏它；测试也直接查这两个数。
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens, (
            f"本轮 target 排了 {total_num_scheduled_tokens} 行，超过 token 预算 "
            f"{self.max_num_scheduled_tokens}")
        assert total_num_scheduled_tokens + draft_slots * len(num_scheduled_tokens) \
            <= self.max_num_batched_tokens, (
            f"本轮 target {total_num_scheduled_tokens} 行 + draft 额外 "
            f"{draft_slots * len(num_scheduled_tokens)} 行，超过输入工作区容量 "
            f"{self.max_num_batched_tokens}")
        assert token_budget >= 0 and input_budget >= 0, (
            f"预算被扣成负数：token_budget={token_budget}、input_budget={input_budget}")
        self.last_token_budget = token_budget
        self.last_input_budget = input_budget

        # ---- 3) 打包快照（进度是**旧值**）----
        if self.use_v2_model_runner:
            # V2：恢复的请求按"新请求"发（带完整 token 历史），runner 侧先删旧状态再重建
            # （上游 `scheduler.py:1194-1204` 逐行同义）。
            scheduled_new_reqs.extend(scheduled_resumed_reqs)
            scheduled_resumed_reqs = []
            new_reqs_data = [
                NewRequestData.from_request(
                    request, req_to_new_blocks[request.request_id].get_block_ids(),
                    list(request.all_token_ids))
                for request in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                NewRequestData.from_request(request, req_to_new_blocks[request.request_id]
                                            .get_block_ids())
                for request in scheduled_new_reqs
            ]
        cached_reqs_data = self._make_cached_request_data(
            scheduled_running_reqs + scheduled_resumed_reqs, req_to_new_blocks,
            resumed_req_ids={request.request_id for request in scheduled_resumed_reqs})

        # 71 关（动态投机长度）：本轮该提几枚草稿——**按实际被调度的请求数**查表
        # （上游 `scheduler.py:1255-1258` 同款；需求 071 §3.2 明确：不是 waiting+running 的总数，
        # 没排上的请求这一轮既不产生草稿也不该影响 K）。
        # ⚠️ 时序：这个 K 控制的是**本轮采完之后要提的草稿**（下一轮才被验证）；本轮验证的是
        # 上一轮提的候选，它的宽度在 `scheduled_spec_decode_tokens` 里，**与这个 K 无关**。
        # 需求 071 §3.3 点名禁止"一改 K 就重新解释旧候选的长度/q"。
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[len(num_scheduled_tokens)]

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            # 注意是**引用**当前的集合，下面 `_update_after_schedule()` 会把它绑定到新对象上；
            # 清空（而不是重新绑定）会让这里已经发出去的快照跟着变空。
            finished_req_ids=self.finished_req_ids,
            preempted_req_ids=self.reset_preempted_req_ids,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
        )

        # ---- 4) 空转保护（教学扩展）----
        self._check_no_progress(scheduler_output)
        self._record_trace(scheduler_output, preempted_reqs, num_hit_tokens)

        # ---- 5) 计划成功之后，才推进自己的进度 ----
        self._update_after_schedule(scheduler_output)
        return scheduler_output

    def _num_new_tokens(self, request: Request, token_budget: int, input_budget: int,
                        start: int | None = None) -> int:
        """统一预算公式：差多少、两份预算各剩多少、上下文还装得下多少，取小。

        `start` 是本轮的起点（= 已算进度 + 前缀命中），默认就是 `num_computed_tokens`。

        `input_budget - draft_slots`：这一轮排进来之后，工作区还要能给这条请求留出
        `draft_slots` 行（普通 draft 的额外 1 行）。上游同一处是
        `min(needed, token_budget, input_budget - draft_slots, ...)`。
        """
        if start is None:
            start = request.num_computed_tokens
        # 70 关：异步调度下**占位符也要算进"本轮要算的行数"**——占位符对应的输出位置已经
        # 被算过/正在算，而 `num_tokens_with_spec` 只数**已确认**的 token，所以要加回来
        # （上游同一行：`num_tokens_with_spec + num_output_placeholders - num_computed_tokens`，
        # 注释原话："output placeholders are also included in the computed tokens count"）。
        num_new_tokens = (request.num_tokens_with_spec
                          + request.num_output_placeholders - start)
        num_new_tokens = min(num_new_tokens, token_budget, input_budget - self.draft_slots)
        # 给本轮采样出来的 token 留位置：算到 start + n 之后还要能放下 1 个新 token
        num_new_tokens = min(num_new_tokens,
                             self.max_model_len - start - _NUM_SAMPLED_TOKENS_PER_STEP)
        return max(num_new_tokens, 0)

    def _make_cached_request_data(self, running_reqs: list[Request],
                                  req_to_new_blocks: dict, resumed_req_ids: set) -> CachedRequestData:
        req_ids, new_block_ids, num_computed_tokens, num_output_tokens = [], [], [], []
        all_token_ids: dict[str, list[int]] = {}
        for request in running_reqs:
            req_id = request.request_id
            req_ids.append(req_id)
            # 新 list：快照与 Scheduler 手里的块表不共享可变对象
            new_block_ids.append(req_to_new_blocks[req_id].get_block_ids(allow_none=True))
            # 注意：resumed 请求的"新增块"是**整张表**（见 sched/output.py 的说明），
            # 执行侧靠 resumed_req_ids 区分"替换"与"追加"两种语义
            # 70 关：`num_computed_tokens` 照上游原样发（异步下它含**乐观预留**的行）。
            # 执行侧会把它校正成"已确认历史"再用来算 positions——上游在 GPU 侧做同一件事
            # （`update_num_computed_tokens_for_batch_change`：`prev_computed + valid_count`），
            # 本仓库在校正阶段用 CPU 镜像做（见 `GPUModelRunner._update_states` 的 async 分支）。
            num_computed_tokens.append(request.num_computed_tokens)     # 旧值
            # `num_output_tokens` 要**加上占位**（上游同款）：执行侧拿它判断"这条请求已有
            # 多少输出"，不报占位就会把执行侧刚写进去的那一段当成"该丢弃的尾部"。
            num_output_tokens.append(request.num_output_tokens
                                     + request.num_output_placeholders)
            if not self.use_v2_model_runner and req_id not in self.prev_step_scheduled_req_ids:
                # 上一轮没被调度过（新接纳、或刚从抢占恢复）：执行侧可能没有它的历史，
                # 带上完整 token 列表。**不是每轮都复制全部历史**。
                # 73 关：V2 的 runner 不读这一份（状态按常驻 slot 存），所以 V2 下不发。
                all_token_ids[req_id] = list(request.all_token_ids)
        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=set(resumed_req_ids),
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
            all_token_ids=all_token_ids,
        )

    # -------- 抢占 --------

    def _pick_victim(self) -> Request | None:
        """挑一个牺牲者。**FCFS 取 running 尾部，priority 取优先级最低的那条**（196 §5）。

        数值大的 priority 优先级低、同优先级里到达晚的先让路（`max` 的键就是
        `(priority, arrival_time)`）。本关不做"新来的高优先级请求一定立刻赶走正在运行的请求"
        ——它只在**本轮分配失败**时才触发。
        """
        if not self.running:
            return None
        if self.policy == "priority":
            return max(self.running, key=lambda request: (request.priority, request.arrival_time))
        return self.running[-1]

    def _preempt_request(self, request: Request) -> None:
        """抢占：释放块、退回 waiting 队首、保留历史（196 §6）。

        **调用方负责把它从 running 里摘掉**（vLLM 也是这条约定），避免两边都删。
        """
        self.kv_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.spec_token_ids = []
        # 70 关（异步调度）：被抢占时**这一轮已经发出去、还没回来的**输出变成 stale。
        # 它的 token 照常交付给用户（丢掉会扰动投机的接受判决），但**不许再改计数**——
        # 进度已经归零、占位也要清零，stale 的那份结果再减就会减出负数（上游同款注释：
        # "a stale delivery must not decrement them (it would underflow)"）。
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_preemptions += 1
        self.num_preemptions += 1
        # 放到 waiting **队首**：它已经有一条历史了，应该比新来的先得到机会
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)

    # -------- 空转保护 --------

    def _check_no_progress(self, scheduler_output: SchedulerOutput) -> None:
        """连续两轮一个 token 都排不出、却还有未完成请求 → 明确报错，不无限空转。

        vLLM 没有这条；这是本关的**教学保护**（196 §9.7：失败策略要可查，不能空转）。
        结束清理轮不算：那时 `has_unfinished_requests()` 已经是 False。

        抢占之后不该再走到这里——`_check_no_progress` 的报错信息里会带上 running 的进度，
        因为"排不出"在 57C 之后通常意味着"容量真的不够（比如 unary 请求就比池子大）"。
        """
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.num_no_progress_steps = 0
            return
        if not self.has_unfinished_requests():
            self.num_no_progress_steps = 0
            return
        self.num_no_progress_steps += 1
        if self.num_no_progress_steps >= _MAX_NO_PROGRESS_STEPS:
            raise RuntimeError(
                "调度连续排不出任何 token，且仍有未完成请求：\n"
                f"  running={[(r.request_id, r.num_tokens, r.num_computed_tokens) for r in self.running]}\n"
                f"  waiting={[r.request_id for r in self.waiting]}\n"
                f"  空闲块={self.kv_cache_manager.num_free_blocks()} / "
                f"总块={self.kv_cache_manager.num_gpu_blocks}\n"
                "  常见原因：max_num_batched_tokens 不够、请求已到上下文上限、"
                "或单条请求需要的块比整个池子还大（抢占也救不了）。")

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """调度成功之后才推进进度（顺序不能反：快照里必须是旧值）。"""
        for req_id, num_scheduled_token in scheduler_output.num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            # 70 关：在飞的 token 数（抢占时用它把"在飞的那部分"标成 stale，见
            # `update_from_output` 的抵扣与 `_preempt_request`）。上游在同一处 +。
            request.num_in_flight_tokens += num_scheduled_token
            # 派生判断：还没算到已有历史的末尾（中间 prefill 块）。57A 没有代码依赖它，
            # 但它是"这轮该不该产出 token"的权威口径，执行侧按同一口径判 ready。
            # 70 关：`num_tokens` 是**已确认**的，异步下还要加上占位（上游同款）——不然
            # "还在飞的输出"会被当成"还没算到的历史"，请求会被长期判成中间 prefill 块。
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders)
            # 68 关：只有"已在解码阶段"的结构化输出请求才算数。中间 prefill 块这一轮不产出
            # token，给它填掩码纯属浪费（它的 grammar 也还没开始走）。上游同一个位置置位。
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk)
        self.prev_step_scheduled_req_ids = set(scheduler_output.num_scheduled_tokens)
        # 重新绑定（不是 clear）：上面那个快照还引用着旧集合，它必须保持"本轮要清理的 ID"
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    # -------- 结构化输出（68 关）--------

    def get_grammar_bitmask(self, scheduler_output: SchedulerOutput):
        """算出这一轮的语法掩码（上游同名方法）。

        掩码里**每个待定位置一行**（每请求 `1 + K` 行），由管理器试走草稿、逐一填好后回滚；
        Scheduler 在这里只挑"哪些请求要掩码"，不碰 FSM 状态（068 §2）。
        """
        from .output import GrammarOutput

        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id for req_id in scheduler_output.num_scheduled_tokens
            if (request := self.requests.get(req_id))
            and (request.use_structured_output and not request.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests, structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens)
        return GrammarOutput(structured_output_request_ids, bitmask)

    # -------- 结果回来之后 --------

    def update_from_output(self, scheduler_output: SchedulerOutput,
                           model_runner_output) -> object:
        """按 **request_id** 找结果、逐 token 提交、判停、发布缓存、收尾。"""
        from ...outputs import EngineCoreOutput, EngineCoreOutputs

        outputs: list[EngineCoreOutput] = []
        stopped_running: list[Request] = []
        finished_now: set[str] = set()
        # 本步的接受率统计（上游同名局部变量：每步重建，随 SchedulerStats 送前端）
        spec_decoding_stats = None
        # 68 关：这一轮的 logprobs（行序与 `req_id_to_index` 对齐，由 Runner 保证）
        logprobs = getattr(model_runner_output, "logprobs", None)

        # 按 Scheduler 自己的 num_scheduled_tokens 遍历（顺序稳定），再用 req_id_to_index
        # 去结果里取——**不能**按 Runner 的行顺序 zip（Runner 允许重排）。
        for req_id, _num_scheduled in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            # 70 关：先按"这一轮排了多少行"抵扣 stale 份额（上游按 num_scheduled_tokens 抵扣，
            # 不是按交付的 token 数——stale 的结果可能整批被丢弃）。
            stale = False
            if request is not None:
                request.num_in_flight_tokens = max(
                    0, request.num_in_flight_tokens - _num_scheduled)
                if request.num_stale_output_tokens > 0:
                    stale = True
                    request.num_stale_output_tokens -= _num_scheduled
                    if request.num_stale_output_tokens < 0:
                        raise RuntimeError(
                            f"{req_id!r} 的 stale 份额被抵扣成负数：说明 stale 记账与调度"
                            f"口径不一致（上游同款断言）")
            if request is None or request.is_finished():
                # 执行期间被 abort 掉了：跳过（它的收尾已经在 abort 路径里做过）
                continue
            req_index = model_runner_output.req_id_to_index[req_id]
            new_token_ids = list(model_runner_output.sampled_token_ids[req_index])

            # 投机：**被拒的草稿要把进度退回来**。`_update_after_schedule()` 是按"排了多少
            # 行"推进的（K+1 行），但其中只有"接受的 a 枚 + 最后那个 token"是有效的：
            # 被拒的草稿行虽然算过 KV（下一次会被同位置的写入覆盖），但它们不对应任何已提交
            # token，留在进度里会让下一轮从错误的位置续算（vLLM 在同一处做同样的减法）。
            # 注意要在 `_update_request_with_output()` **之前**算：停止截断之后的长度不算数。
            scheduled_spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            if scheduled_spec_token_ids and new_token_ids:
                num_accepted = max(len(new_token_ids) - 1, 0)      # 去掉最后那个 token
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
                # stale 的结果对应的是抢占**之前**那一轮的计划：那时的被拒数已经随进度归零
                # 一起作废了，再减一次等于重复回退（上游同款保护）。
                if not stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
                # 59：统计**已经验证过**的候选（排了 K 枚、验完接受 a 枚）。
                # 提议数（上一轮提了多少）不能拿来做接受数：这一轮可能只采用了它的前缀。
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=len(scheduled_spec_token_ids),
                    num_accepted_tokens=num_accepted)

            stopped = False
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids, is_stale=stale)

            # 68 关：**只有真正提交的 token** 才推进 grammar（068 §2）。
            # 掩码阶段对草稿的试走已经回滚过，所以这里推的是"实际发生的历史"；
            # FSM 拒绝一串本该合法的 token 说明状态已经走错（例如掩码被填到了别的行上），
            # 上游把它当致命错误终止这条请求——本项目同样报错，不静默继续。
            if new_token_ids and self.structured_output_manager is not None \
                    and self.structured_output_manager.should_advance(request):
                grammar = request.structured_output_request.grammar
                if grammar is None:
                    raise RuntimeError(
                        f"{req_id!r} 有结构化输出请求，但 grammar 还没编译（grammar_init 漏了）")
                if not grammar.accept_tokens(req_id, new_token_ids):
                    raise RuntimeError(
                        f"语法拒绝了本该合法的 token {new_token_ids}（请求 {req_id!r}）："
                        f"上游在这里终止该请求（它认为这是不该发生的事）。"
                        f"常见原因：掩码填到了别的 logits 行上，或者 grammar 被推进了两次")

            # 68 关：logprobs 按**提交后**的数量切（与 `new_token_ids` 逐位置对齐）。
            # 停止 token 把剩余候选截断时，这里同步少切几个——尾部不会漏出来（068 §3.5）。
            new_logprobs = None
            if (request.sampling_params is not None
                    and request.sampling_params.num_logprobs is not None
                    and logprobs is not None):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            # 发布缓存：此刻本轮的 KV 已经写完（forward 在前），进度也是校正过的值。
            # 放在"释放块之前"——释放之后块就进空闲队列了，但内容还在，只是我们要在
            # 还持有它的时候把 hash 登记好（197 §4）。
            #
            # 投机时这里**不**额外夹 draft 侧的进度（vLLM 也不夹）：执行端每轮都让 drafter
            # 与 target 跑同一段位置（中间 prefill 块也同步 KV），所以 target 算完的块在 draft
            # 那一层也已经写完——同一个 group 的各层都有效，才能声明"完整可复用"（199 §9）。
            # 这条不变量由 check_step57_draft_model.py §6 的用例盯着（发布边界 ≤ draft 进度，
            # 且发布位置上的 draft KV 确实非零）。
            self._publish_blocks(request, is_stale=stale)

            should_emit = bool(new_token_ids) or stopped
            if not should_emit:
                # 中间 prefill 块：这一轮不产出 token，也不该给用户发消息
                continue

            finish_reason = None
            if stopped:
                finish_reason = request.get_finished_reason()
                # 上面刚发布过缓存，这里不再发布（publish=False）
                self._free_request(request, publish=False)
                stopped_running.append(request)
                finished_now.add(req_id)

            outputs.append(EngineCoreOutput(
                request_id=req_id,
                new_token_ids=new_token_ids,
                finish_reason=finish_reason,
                stop_reason=request.stop_reason,
                new_logprobs=new_logprobs,
            ))

        if stopped_running:
            stopped_ids = {request.request_id for request in stopped_running}
            self.running = [r for r in self.running if r.request_id not in stopped_ids]
            # 70 关（异步调度）：停下来的请求**也可能正排在 waiting 里**——它在结果回来之前
            # 被抢占过（抢占把它放回 waiting），而它的结果随后才到、并且停止判定在这里发生。
            # 不清 waiting 的话会留下一个"已经结束、已经从 requests 里摘掉"的幽灵：下一轮
            # 调度把它从 waiting 捞出来放进计划，`_update_after_schedule()` 当场 KeyError
            # （上游同样处理这一种：它的 `stopped_preempted_reqs` 集合就是干这个的）。
            waiting_ids = set(self.waiting.request_ids())
            for request in stopped_running:
                if request.request_id in waiting_ids:
                    self.waiting.remove_request(request)

        self.spec_decoding_stats = spec_decoding_stats
        # 81：即使本轮没有用户输出（中间 prefill/清理轮），也要把统计交给前端。
        scheduler_stats = self.make_stats(spec_decoding_stats)
        return EngineCoreOutputs(outputs=outputs, finished_requests=finished_now,
                                 scheduler_stats=scheduler_stats)

    def make_stats(self, spec_decoding_stats=None):
        """构造本步 `SchedulerStats`；真实字段只保留运行/等待计数与投机统计。"""
        from ...metrics.stats import SchedulerStats

        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            spec_decoding_stats=spec_decoding_stats,
        )

    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens: int,
                                 num_accepted_tokens: int):
        """把一条请求本轮的 (验证了几枚, 接受了几枚) 记进本步统计（上游同名方法）。

        只记**验证过**的候选：调用点在本步结果已经按 req_id 取到之后（能走到那里就说明
        执行侧验证过这 K 枚）。上游还会扣掉 `num_invalid_spec_tokens`（排了草稿但结果整批
        被丢弃的请求）并受 `log_stats` 开关控制，本项目没有这两条路径。
        """
        if not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        spec_decoding_stats.observe_draft(num_draft_tokens=num_draft_tokens,
                                         num_accepted_tokens=num_accepted_tokens)
        return spec_decoding_stats

    def _publish_blocks(self, request: Request, is_stale: bool = False) -> None:
        """把这条请求已经确定的完整块登记进前缀缓存（关缓存时是空操作）。

        发布上限是 `floor(min(num_computed_tokens, num_tokens)/block_size)`：最后一个不满的
        块、以及预留给提议者的 lookahead 位置**都不算**（"预留块不等于 token 已计算"）。

        70 关（异步调度）：还要再减掉 `num_output_placeholders`——那些位置是**乐观预留**的，
        "预计会被接受"的 token 绝不能进 hash/发布（否则别的请求会命中一段根本没算出来的 KV）。
        stale 的那一批结果连碰都不该碰发布（抢占已经把块还回去了）。
        """
        if is_stale:
            return
        if self.enable_prefix_caching:
            self.kv_cache_manager.cache_blocks(request, self.publish_bound(request))

    @staticmethod
    def publish_bound(request: Request) -> int:
        """能被发布的"已确认进度"上界（同步路径下就是 `num_computed_tokens`）。

        `AsyncScheduler` 覆写它（减去占位符）。上游把这条减法写在
        `AsyncScheduler._update_request_with_output()` 里；本仓库放在"发布口径"这一处，
        好处是"同步/异步只差一个表达式"，不会两处各减一次。
        """
        return request.num_computed_tokens

    def _update_request_with_output(self, request: Request,
                                    new_token_ids: list[int],
                                    is_stale: bool = False) -> tuple[list[int], bool]:
        """逐 token 提交 + 判停。停下就**截断本轮剩余候选**（后面的 token 不提交）。

        `is_stale`（70 关）：这一批结果属于抢占前的计划——只交付 token、不改占位计数。
        `AsyncScheduler` 覆写本方法时用它（同步路径恒 False，行为一字不变）。
        """
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]
                break
        return new_token_ids, stopped

    # -------- 投机草稿（57E）--------

    def update_draft_token_ids(self, draft_token_ids) -> None:
        """把执行侧交回的草稿记到请求上，供**下一轮** `schedule()` 采用（对应 vLLM 同名方法）。

        时序是这条：轮 t 的 `sample_tokens` 里验证并顺便提了草稿 → `post_step` 取回来 →
        写进 `request.spec_token_ids` → 轮 t+1 的 `schedule()` 决定采用几枚。
        **草稿不在这里提交**，只是候选：采用与否则由 budget 和命中决定。

        三种情况要丢掉：
        - 请求已经结束/不存在（提议时还在，回来时已经收尾了）；
        - 它还是个中间 prefill 块（没有可用来验证草稿的 next token）；
        - 结构化输出：草稿要先过 `grammar.validate_tokens`（**试走不推进**），不合语法的
          尾巴直接砍掉（68 关；上游同款）。不砍的话，下一轮的掩码生成会因为"草稿没被语法
          预筛过"而断言失败——那正是"非法候选不该进验证器"这条要求的落点。
        """
        if draft_token_ids is None:
            return
        # 60 关：GPU 提议者的草稿是**固定宽度**的（尾部 -1 占位），所以要按每行的有效个数裁一遍。
        # 上游在 Runner 侧裁（异步调度让 Scheduler 的计划是乐观的），本机在交接处裁——
        # 效应相同：`-1` 从不进入 `spec_token_ids`/计划/预算/统计。详见
        # `spec_decode/ngram_proposer_gpu.py::update_scheduler_for_invalid_drafts` 与 alignment §3。
        valid_counts = draft_token_ids.num_valid_draft_tokens
        for index, (req_id, spec_token_ids) in enumerate(zip(draft_token_ids.req_ids,
                                                            draft_token_ids.draft_token_ids)):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            if request.is_prefill_chunk:
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue
            num_valid = None if valid_counts is None else valid_counts[index]
            spec_token_ids = update_scheduler_for_invalid_drafts(
                list(spec_token_ids), num_valid)
            # 68 关：语法预筛（试走 + 回滚，**不推进** FSM——推进只发生在真正提交之后）
            if (self.structured_output_manager is not None
                    and self.structured_output_manager.should_advance(request)
                    and request.structured_output_request.grammar is not None):
                spec_token_ids = request.structured_output_request.grammar.validate_tokens(
                    spec_token_ids)
            request.spec_token_ids = spec_token_ids

    # -------- 结束与清理 --------

    def finish_requests(self, request_ids, finished_status: RequestStatus) -> list[Request]:
        """外部（abort / shutdown）要求结束。已经结束或不存在的不算。"""
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = [request_ids]
        finished = []
        for req_id in list(request_ids):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            if request.status == RequestStatus.RUNNING:
                self.running = [r for r in self.running if r.request_id != req_id]
            else:
                self.waiting.remove_request(request)
            request.status = finished_status
            self._free_request(request, publish=False)
            finished.append(request)
        return finished

    def _free_request(self, request: Request, publish: bool = True) -> None:
        """结束一条请求：发布缓存、还块、登记"要通知执行侧"、从活动索引里摘掉。

        `publish=False` 用于 **abort**：被取消的请求不该把它那半截历史发布出去——
        它可能是"用户不想要了"的中途状态，而且 abort 时本轮的 KV 未必写完。
        """
        if publish:
            self._publish_blocks(request)
        self.kv_cache_manager.free(request)
        self.finished_req_ids.add(request.request_id)
        self.requests.pop(request.request_id, None)

    # -------- trace --------

    def _record_trace(self, scheduler_output: SchedulerOutput, preempted_reqs: list[Request],
                      num_hit_tokens: dict[str, int]) -> None:
        """记一轮的调度决策。**给人看的**：抢占/命中/块占用三件事要一眼看出来。"""
        self.trace.append({
            "step": self.num_steps,
            "scheduled": dict(scheduler_output.num_scheduled_tokens),
            "hits": dict(num_hit_tokens),
            "preempted": [request.request_id for request in preempted_reqs],
            "running": [request.request_id for request in self.running],
            # 用 request_ids()：priority 队列是堆，不能直接迭代（而且堆里有懒惰删除的旧条目）
            "waiting": self.waiting.request_ids(),
            # 71 关：本轮选出的 K（动态投机长度时它随批大小变）。**必须记在 trace 里**：
            # "这一轮为什么只提了 1 枚"要能一眼看出来，而不是靠推测（需求 071 §4 要求
            # B 跨区间时检查 SchedulerOutput 与实际 proposal 的对应关系）。
            "num_spec_tokens_to_schedule": scheduler_output.num_spec_tokens_to_schedule,
            **self.kv_cache_manager.block_stats(),
        })
        if len(self.trace) > _MAX_TRACE_STEPS:
            del self.trace[0]

    def format_trace(self) -> str:
        """把 trace 排成一张表（`demo.py --scheduler-trace` 直接打印它）。"""
        lines = [f"{'step':>4} {'scheduled':<28} {'hits':<14} {'preempted':<12} "
                 f"{'running':<18} {'waiting':<14} {'free':>5} {'cached':>6}"]
        for record in self.trace:
            lines.append(
                f"{record['step']:>4} {str(record['scheduled']):<28} "
                f"{str(record['hits'] or ''):<14} {str(record['preempted'] or ''):<12} "
                f"{str(record['running']):<18} {str(record['waiting']):<14} "
                f"{record['free']:>5} {record['cached']:>6}")
        return "\n".join(lines)
