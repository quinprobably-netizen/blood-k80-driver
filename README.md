# Blood K80 driver

This repository contains the R470 compatibility path and a native DRM driver stack for both GK210 dies on a Tesla K80.

- [Architecture and hardware gates](ARCHITECTURE.md) covers the CUDA ABI, exchange, telemetry and the route off R470.
- [Blood-Qepler](qepler/README.md) runs Blood-generated projection kernels through R470. Its guarded dual-die vector trial matched all 2,432 output words across nine formats on both dies (live pilot scripts stay outside this public export).
- [Native driver](layer2/README.md) covers the nouveau patch, Blood compiler, queue and offline builds.
- [Model worker](layer2/engine/README.md) follows a token through the decoder, dual-die scheduler and cache.
- [Supervisor](layer2/supervisor/README.md) checks both dies before granting or renewing the worker's lease.
- [Service](layer2/serve/README.md) covers the lease protocol and HTTP adapter.

The native driver has only been exercised offline. Production R470 K80 hosts must stay on R470. On the pinned nouveau tree the supervisor refuses a live lease because the kernel lacks an enforced power cap and [nine memory-health readings](layer2/nouveau-gk210/telemetry/README.md). Use the [spare-board procedure](layer2/nouveau-gk210/PATCH_SPEC.md) before hardware work. Never use a recorded sensor sample as a live authorization.

For a two-token prompt, the [paired worker](layer2/engine/check-schedule/README.md) reproduced the scalar decoder's full output in 192 simulated launches instead of 282. The [worker options](layer2/engine/README.md#model-options) for pairing, video weights and video KV are independent and off by default. Only a physical card can establish transfer reliability and speed.

The [40-layer comparison](layer2/engine/check-decode/README.md) uses synthetic weights. CPU `compat` matched all 33,812,480 bytes from the original C++ engine. The arithmetic used by the native worker reproduced both ordered top-20 lists, but 29 of 90 arrays exceeded the original relative L2 limit of 0.0001.

The [Qepler trace](qepler/model/full-trace.log) uses the scalar Blood decoder as its reference. Across 10,472 emulated launches, all 33,812,480 bytes of scores and caches matched that decoder. The difference from the original C++ arithmetic remains open.

## Local checks

Use a local Blood installation and a Linux host with bubblewrap. The offline scripts copy inputs into a private directory under `~/.cache/tmp` and run with graphics devices and network access removed. Create that parent directory first. The full service, reference disassembly and guest checks have additional inputs documented in the respective guides.

    (cd layer2 && sha256sum --strict -c frozen.sha256)
    (cd layer2/engine/check-decode/reference && sha256sum --strict -c SHA256SUMS)
    (cd layer2/engine/published && sha256sum --strict -c SHA256SUMS)

Create the private scratch parent (`mkdir -p "$HOME/.cache/tmp"`) and run the CUDA binding tests from the repository root with

    bash check.sh --release

The [model metadata](layer2/engine/published) contains the configuration and tensor index used in the [40-layer comparison](layer2/engine/check-decode/published.log). Their hashes match that run. There are no checkpoint weights. The engine check validates the index against the compiled decoder. To estimate memory per die without generating any weights, run

    python3 -IB layer2/engine/footprint.py layer2/engine/published/layout.txt

To include packed streams in VRAM and the attention cache on die 0, use the same index with the model configuration. The [memory plan](layer2/engine/README.md#planning-video-memory) estimates the free VRAM required and the BAR1 range needed to map the largest buffer on each die. Actual placement still depends on the driver.

    python3 -IB layer2/engine/footprint.py --video layer2/engine/published/config.json layer2/engine/published/layout.txt

The [allocator check](layer2/engine/README.md#offline-reproduction) runs the same index through the Blood memory bank with simulated driver calls. The tighter die has 86 MiB left under the 11 GiB video budget. Mapped transfers need a contiguous BAR1 range for the largest CPU-visible buffer on each die. The [copy engine option](layer2/engine/README.md#model-options) instead uses 2,101,248 bytes of system buffers per participating die. It still needs a spare board to verify that the graphics channel supports these transfers.

Historical evidence and deterministic test fixtures are part of the source. Rebuild executables and staged payloads locally. They are excluded from version control.

## Release scope and license

This public export is a single-commit snapshot of the offline-tested R470 driver bindings, native DRM (`layer2/`) driver stack, FITQ SM37 compiler/emulator, and model worker/supervisor. Live SSH pilot runners, hardware serials/UUIDs, and local machine paths have been removed or replaced with synthetic placeholders.

Original code and documentation are licensed under the [MIT License](LICENSE), with two explicit third-party exceptions whose full license texts are included: (1) hunks targeting `drivers/gpu/drm/nouveau/nvkm/engine/fifo/runl.h` in `layer2/nouveau-gk210/gk210-bringup.patch` follow [GPL-2.0-only](LICENSES/GPL-2.0-only.txt), and (2) model metadata fixtures in `layer2/engine/published/` (no weights) are redistributed under the [Mistral 5 Ecosystem Open-Weight License](LICENSES/Mistral-5-Ecosystem-Open-Weight.txt) (Attribution notice: `2026 - Mistral`). See [THIRD-PARTY.md](THIRD-PARTY.md) for upstream attributions (including Linux 7.4-rc7 `nouveau`, Mesa/envytools/NVIDIA `open-gpu-doc`, Morrowmake's CC BY 4.0 FITQ 2.0 format, and the published model metadata revision). NVIDIA, Tesla, CUDA, NVML, and Kepler are trademarks of NVIDIA Corporation.
