---
status: accepted
date: 2026-12-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, wd14, docker]
---

# 0025. Run WD14 on the GPU in the images, under a lease

## Context and problem

Both Dockerfiles installed `[local]`, which names the CPU build of ONNX Runtime, so WD14 ran on the CPU in a container
that held a GPU. On an RTX 3090 `wd-vit-tagger-v3` took about 650 ms an image on the CPU and 12 ms on CUDA.

Moving it to the GPU raised a second problem. `WD14Backend.requires_gpu` was `False`, so `wd14` alone, or
`hybrid:wd14+openai-compat`, took no lease: the GPU work would have run outside argus-iris's accounting.

## Decision drivers

- Every model lens runs on the GPU is leased (argus-iris, or the host lock behind it).
- `onnxruntime` and `onnxruntime-gpu` ship the same import, so one environment holds one of them.
- ONNX Runtime falls back to the CPU without raising when its CUDA provider cannot load.

## Considered options

1. **Images install a `local-gpu` extra; `requires_gpu` follows the provider WD14 would get.** Chosen.
2. **`[local]` itself names `onnxruntime-gpu`.** Rejected: every PyPI user of `[local]`, CPU hosts included, would
   download the CUDA build.
3. **Swap the package in the Dockerfiles with `pip uninstall`.** Rejected: the installed metadata would then name a
   requirement that is not there.
4. **Keep WD14 on the CPU.** It saves about 0.6 GB of VRAM and costs about 0.6 s an image.

## Decision

Both Dockerfiles install `local-gpu`. `WD14Backend.requires_gpu` is true when its session would use CUDA, and
`HybridPipeline.requires_gpu` reads its stages late, after `load` set the device. The session preloads the CUDA
libraries torch brings, grows its arena only by what is asked for, and logs `wd14_cuda_unavailable` if it lands on
the CPU. Its allocation errors count as OOM. `[local]`, `[wd14]` and `all` keep the CPU build.

A hybrid whose prose stage is hosted elsewhere (a remote model or a cloud API) leases its tag stage alone, sized by
that stage's estimate, so the lease neither asks for room the tagger will not use nor waits on the network.

`local-gpu` asks for `onnxruntime-gpu[cuda,cudnn]`: torch's wheels do not bring `libcurand`, and without it the
standalone image, which has no system CUDA, ran WD14 on the CPU.

## Consequences

- WD14 takes about 0.6 GB of VRAM (1.3 GB with the default arena strategy). The lease already asked for it:
  `estimate_footprint_mb("wd14")` is 1500, which a hybrid that leases WD14 alone asks for, and the default hybrid's
  4000 includes it.
- A `wd14`-only request now waits for the GPU like any other local backend.
- The images are about 0.7 GB larger (the standalone image went from 10.2 GB to 10.9 GB).
