"""Record vLLM's real block inputs and outputs for teacher-forced replay."""

import argparse
from functools import partial
from pathlib import Path

import torch


def install(model, folder):
    import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as backend
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )
    from vllm.models.deepseek_v4.nvidia.model import mhc_post_tilelang

    original_attention = backend.flashinfer_trtllm_batch_decode_sparse_mla_dsv4
    current = {}

    def gather(cache, indices):
        page_size = cache.shape[1]
        raw = cache.flatten(1)
        page, slot = indices // page_size, indices % page_size
        data = raw[:, : page_size * 576].view(-1, page_size, 576)[page, slot]
        scales = raw[:, page_size * 576 : page_size * 584].view(-1, page_size, 8)[
            page, slot, :7
        ]
        return torch.cat((data, scales), -1).cpu()

    def observe(**kw):
        result = original_attention(**kw)
        r, attn = current["record"], current["attn"]
        r["q_last"] = kw["query"].reshape(-1, 64, 512)[-1].cpu()
        r["mla_last"] = kw["out"].reshape(-1, 64, 512)[-1].cpu()
        for stem, key, ikey, lkey in [
            ("swa", "swa_kv_cache", "sparse_indices", "swa_topk_lens"),
            (
                "compressed",
                "compressed_kv_cache",
                "extra_sparse_indices",
                "extra_sparse_topk_lens",
            ),
        ]:
            if kw.get(key) is None:
                continue
            indices = (
                kw[ikey]
                .reshape(-1, kw[ikey].size(-1))[-1, : int(kw[lkey].flatten()[-1])]
                .long()
            )
            # Translate physical page addresses back into request-local slots.
            meta = get_forward_context().attn_metadata
            entry = meta[attn.swa_cache_layer.prefix if stem == "swa" else attn.prefix]
            page_size = kw[key].shape[1]
            table = entry.block_table[0].long()
            if stem == "compressed":
                all_ids = kw[ikey].reshape(-1, kw[ikey].shape[-1]).long()
                lens = kw[lkey].reshape(-1)
                valid = (
                    torch.arange(all_ids.shape[-1], device=all_ids.device)[None]
                    < lens[:, None]
                )
                physical = all_ids[valid]
                keys, mapped = torch.unique(physical // page_size, return_inverse=True)
                if keys.numel():
                    matches = keys[:, None] == table[None, :]
                    assert matches.any(1).all()
                    local = (
                        matches.int().argmax(1)[mapped] * page_size
                        + physical % page_size
                    )
                else:
                    local = physical
                logical = torch.full_like(all_ids, -1, dtype=torch.int32)
                logical[valid] = local.int()
                r.setdefault("selected_chunks", []).append(logical.cpu())
            pages = indices // page_size
            if len(pages):
                matches = pages[:, None] == table[None, :]
                assert matches.any(1).all()
                slots = matches.int().argmax(1) * page_size + indices % page_size
            else:
                slots = indices
            r[stem + "_slots"] = slots.cpu()
            r[stem + "_bytes"] = gather(kw[key], indices)
        return result

    backend.flashinfer_trtllm_batch_decode_sparse_mla_dsv4 = observe
    for layer, original in zip(model.model.layers, (0, 2, 3), strict=True):
        directory = Path(folder) / str(original)
        directory.mkdir(parents=True, exist_ok=True)
        record = {}

        def before(mod, args, record=record):
            x, positions, ids, post, mix, residual = args
            if residual is None:
                if x.ndim == 2:
                    x = x[:, None, :].expand(-1, mod.hc_mult, -1)
            else:
                x = mhc_post_tilelang(x, residual, post, mix)
            current.update(record=record, attn=mod.attn)
            record.update(
                hidden=x.contiguous().cpu(), positions=positions.cpu(), ids=ids.cpu()
            )
            return (x.contiguous(), positions, ids, None, None, None)

        def after(mod, args, result, record=record, directory=directory):
            record["out"] = mhc_post_tilelang(*result).cpu()
            path = directory / f"{after_counter[directory]:04}.pt"
            after_counter[directory] += 1
            torch.save(record, path)
            record.clear()

        def attention(mod, args, result, record=record):
            record["attention_in"] = args[1].cpu()
            record["attention"] = result.cpu()

        def moe(mod, args, result, record=record):
            x, ids = args
            record["ffn_in"] = x.cpu()
            record["ffn"] = result.cpu()
            logits, _ = mod.gate(x)
            record["gate_logits"] = logits.cpu()
            record["gate_flags"] = {
                k: getattr(mod.gate, k, None)
                for k in (
                    "allow_cublas_router_gemm",
                    "allow_ll_bf16_gemm",
                    "allow_dsv3_router_gemm",
                )
            }
            record["shared"] = mod.shared_experts(x).cpu()
            weights, indices = fused_topk_bias(
                hidden_states=x,
                gating_output=logits,
                scoring_func=mod.scoring_func,
                e_score_correction_bias=mod.gate.e_score_correction_bias,
                topk=mod.n_activated_experts,
                renormalize=mod.renormalize,
                indices_type=torch.int32,
                input_tokens=ids,
                hash_indices_table=mod.gate.tid2eid,
                routed_scaling_factor=mod.routed_scaling_factor,
            )
            record.update(expert_ids=indices.cpu(), routing_weights=weights.cpu())

        def projection(mod, args, result, record=record):
            value = result[0] if isinstance(result, tuple) else result
            record["qkv"] = value.cpu()

        def wo_input(mod, args, record=record):
            record["wo_b_input_last"] = args[0][-1].cpu()

        layer.attn.wo_b.register_forward_pre_hook(wo_input)
        layer.register_forward_pre_hook(before)
        layer.register_forward_hook(after)
        layer.attn.register_forward_hook(attention)
        layer.attn.fused_wqa_wkv.register_forward_hook(projection)
        layer.ffn.register_forward_hook(moe)
    after_counter = {Path(folder) / str(i): 0 for i in (0, 2, 3)}


if __name__ == "__main__":
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("folder")
    args = parser.parse_args()
    llm = LLM(
        model=args.model,
        enforce_eager=True,
        max_model_len=2304,
        max_num_seqs=2,
        max_num_batched_tokens=2304,
        block_size=256,
        kv_cache_dtype="fp8",
        attention_config={"indexer_kv_dtype": "fp8"},
        moe_backend="marlin",
        tokenizer_mode="deepseek_v4",
        enable_prefix_caching=False,
        gpu_memory_utilization=0.80,
    )
    llm.apply_model(partial(install, folder=args.folder))
    for n in (3, 127, 255, 257, 2052):
        ids = [100 + (i * 37) % 20000 for i in range(n)]
        llm.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
            use_tqdm=False,
        )
