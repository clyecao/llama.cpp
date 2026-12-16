# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. This is used without a CPU share and not with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Experimental next-layer prefetch

On a single CUDA GPU, set `LLAMA_MOE_CACHE_PREFETCH` to `1` for route history,
`hidden` for early routing on Qwen4Exp, or `hidden-gpu` for GPU candidate
selection. Run the following from the repository root with a Qwen4Exp model.

```bash
LLAMA_MOE_CACHE_PREFETCH=hidden-gpu LLAMA_MOE_CACHE_PREFETCH_MAX=2 \
    build/bin/llama-server -m model.gguf -ngl all \
    --load-mode none --n-cpu-moe 16 --moe-cache-mib 2048 -lv 4
```

This experiment targets layers that select eight of at most 256 experts per token.
It needs adjacent layers in the same cache group, pinned host weights, zero CPU
share and a partially resident cache with room for a staging slot. Eligible groups
use host lookup. Other groups retain the normal cache path. Borrowed banks never
hold speculative copies.

For microbatches of up to eight tokens, predictors stage missing experts on a
separate CUDA stream. History and basic hidden-state prediction stage at most
one expert per eligible layer pair.

- **History** keeps the last 128 observed token routes per pair. It awards two
  points per common expert and one more per identical rank. The minimum score
  is 18 out of 24.
- **Hidden state** applies the next layer's FFN mixer and router to the current
  post-attention residual, before the current FFN. It skips the noisy transition
  from layer 0 to 1. For each token it compares the highest uncached logit with
  the ninth-highest logit across all experts. The largest margin in the batch
  must reach 0.35. These settings were calibrated on Qwen4-35B-A3B UD-IQ4_XS.
  The scores are read back alongside the real expert IDs. Training and graphs
  with an evaluation callback skip the extra router.
- **GPU candidate selection** uses the same early router. Each CUDA warp ranks
  one token's scores, discards margins below 0.35 and packs the eight candidates
  and margins with the real router IDs. For 256 experts this reduces the
  readback from 1,056 to 96 bytes per token per eligible pair. The host checks
  the updated slot map, merges duplicate experts by maximum margin and stages
  the strongest remaining candidates. Set `LLAMA_MOE_CACHE_PREFETCH_MAX` to
  1–4 (default 2). Use 1 to compare with CPU candidate selection.

Staging slots come out of the cache budget. Small caches reserve fewer slots
to keep room for at least one token. The real router and normal
eviction policy still select all experts and destination slots. An unused
prediction consumes bandwidth but cannot evict another expert.

In `hidden-gpu` mode, promotions from staging to real slots run on the copy
stream alongside demand uploads to other slots on the compute stream. Where
backend events are available, the compute stream waits once for the layer's
promotions. The next speculative uploads follow the event, so this wait does
not include them. Without events each bank uses the usual cross-stream copy.

At shutdown the `llama_moe_cache: prefetch:` line reports copies issued and
used. Divide used by issued for prefetch precision. For hidden mode, the
`hidden router lookups` counter also includes evaluations that skipped a copy.
Check that `GPU candidate lookups` equals this count when using `hidden-gpu`.
An unsupported candidate op falls back to reading logits for single-expert
selection. `multi-expert prefetches` counts layer pairs that staged more than
one expert, and `grouped waits` counts joins after successful promotions.
Add the staged bytes to the ordinary upload totals to measure host traffic.
The avoided demand uploads are already excluded from those ordinary totals.
Compare against both the normal cache and `LLAMA_MOE_CACHE_IN_GRAPH=0` without
prefetch to isolate the cost of host lookup.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.
