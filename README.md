# DeepSeek-V4.1-Flash on four Blackhole cards

Run [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on four Tenstorrent Blackhole p150a cards in a 1×4 mesh, including a compatible QuietBox. This overlay adds a model, an OpenAI-compatible chat endpoint and native TT-Metal and TTNN changes to [tt-metal at `cf6ec3d128`](https://github.com/tenstorrent/tt-metal/tree/cf6ec3d1285cc385c02eec04be3879134770f9ff).

**This is an approximation.** It trades expert precision and capacity for throughput. Quality checks were limited to spot checks. There is no systematic comparison with the reference model. The preset serves one request at a time and allocates **262,144 tokens** by default. [Total host memory use](bench/host-memory-and-psu.tsv) peaked at about **430 GiB** on the measured workload.

[Status](#status) · [Results](#results) · [How it works](#how-it-works) · [Requirements](#requirements) · [Build](#build) · [Weights](#weights) · [Serve](#serve) · [Measure](#measure) · [Test](#test)

## Status

**Verified on CPU.** The overlay installer and Git patch produced identical files. All 1,533 tests passed on each installation.

**Still unverified.** The native build, full weight conversion and four-card serving have yet to be run from this package. The measurements below come from the original installation.

## Results

These measurements come from one four-card system on **2026-12-21**, using the **2026-10-17** Flash checkpoint release. The server's [eight request records](bench/server-requests.tsv) include timing, token counts and draft acceptance.

### Short prompts

Each request used greedy decoding with thinking disabled. Both samples of each prompt generated 1,000 tokens.

| Prompt | Input tokens | Decode seconds, runs 1 / 2 | Decode tok/s, runs 1 / 2 |
| --- | ---: | ---: | ---: |
| Travel story | 44 | 36.97 / 34.65 | **27.0 / 28.9** |
| Python worker pool | 52 | 18.18 / 18.14 | **55.0 / 55.1** |

### Long prompts

Each size used a different synthetic document with a code planted 90% of the way through. Thinking was enabled. The server generated 64 tokens after each prompt.

| Input tokens | Prefill seconds | Prefill tok/s | Decode seconds | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 15,825 | 43.42 | **365** | 2.81 | 22.7 |
| 65,095 | 155.24 | **419** | 2.97 | 21.6 |
| 131,139 | 306.09 | **428** | 3.29 | 19.4 |
| 246,726 | 588.46 | **419** | 3.28 | 19.5 |

**Retrieval was not measured.** The [needle client](bench/needle-client.tsv) recorded an empty visible answer for all four requests at the 64-token limit. The tool scores only visible text, so these rows measure throughput only.

The server divides newly processed prompt tokens by prefill time. Decode speed is generated tokens divided by request execution time after subtracting prefill. All eight requests reused zero tokens and ended at the length limit. The tables round rates from the original timers. Network delivery and queue wait are excluded.

### Startup, memory and power

Startup took about 5 minutes (300 s, the server's ready record). A cold kernel cache can add time.

The [host readings](bench/host-memory-and-psu.tsv) show total memory use peaking at **429 GiB** and power-supply output at **888 W**. The host monitor sampled both about every five seconds.

The four highest totals in the [one-minute board-power samples from `tt-smi`](bench/board-power.tsv) ranged from **880 to 906 W** across the four cards. The highest reading on one card was **about 290 W**. Both monitoring files give times in seconds from server launch.

## How it works

- **Expert pages.** Each of 40 layers routes a token to six of 384 experts. Each card owns 96 experts per layer. The host keeps the full-width weights packed in 4-bit blocks. The cards start with frequently selected experts and load other pages in the background as demand changes.
- **Resident slots.** Layers 0–35 allocate 13 full-width slots per card. Layers 36–39 allocate 96. The pager reserves one slot per card and layer for incoming writes, leaving up to **12 or 95** selectable at once.
- **Smaller copies.** In layers 0–35 each card also keeps a reduced copy of every expert it owns. A miss can use 256 of the original 2,304 hidden channels immediately. Gate and up projections use 4-bit blocks, and the down projection uses 2-bit blocks. Layers 36–39 skip the slice bank. An unavailable late-layer pick can contribute zero. Its frequency was not measured.
- **Speculative decoding.** A smaller three-block DSpark draft head proposes four tokens. The target checks the proposals together. When acceptance is high enough, a second four-token draft can extend the check. The code workload kept more draft tokens than the story.
- **Long prompts.** Dense prefill processes groups of 32 rows and prepares the next group while the cards work. Attention keeps recent key and value information at full resolution and selects relevant older rows from a compressed history. Engram hashes short token sequences on the host, gathers matching table rows from memory-mapped weights and sends them to the cards for projection and gating.

The active slot and fallback rules are in [the pager](overlay/models/demos/blackhole/deepseek_v41/tt/zero_stall_pager.py), [bank setup](overlay/models/demos/blackhole/deepseek_v41/tt/streaming_support.py) and [expert formats](overlay/models/demos/blackhole/deepseek_v41/tt/expert_store.py).

## Requirements

- A Linux x86-64 host supporting x86-64-v3. Use four connected p150a cards visible as devices 0–3 with a working Tenstorrent driver, compatible firmware and a usable 1×4 Ethernet line route. Configure the host for TT-Metal, including 1 GiB huge pages mounted at `/dev/hugepages-1G` and device access for the container user.
- Provide memory headroom above the observed peak. The preset retains the full expert page store in RAM. Check the container memory limit as well as host capacity.
- Allow **333.2 GiB for packed payloads alone**, plus the checkpoint, build tree, image, calibration, other caches and temporary space. Use fast local storage that supports memory mapping, hard links, file locks and executable helper libraries.
- Install Git, Python 3, Bash, GNU coreutils and tar, `flock` and Docker Engine with host networking. Build and checkpoint download need network access. The image uses Ubuntu 22.04 and the pinned tt-metal dependency installer.

Reserve the four devices exclusively and provide independent power and thermal monitoring before serving. The launcher does not stop other jobs or enforce power limits.

## Build

Run commands from this package's root. Use a dedicated clone because the build initializes submodules and the upstream Python environment installer sets up a Git hook.

```bash
export TT_METAL_HOME="$HOME/tt-metal"
export CACHE_ROOT="$HOME/.cache/ds41"
git clone --no-checkout https://github.com/tenstorrent/tt-metal.git "$TT_METAL_HOME"
git -C "$TT_METAL_HOME" checkout --detach cf6ec3d1285cc385c02eec04be3879134770f9ff
scripts/apply-overlay.sh --dry-run "$TT_METAL_HOME"
scripts/apply-overlay.sh "$TT_METAL_HOME"
scripts/build.sh
```

The installer checks the base revision and all destination files before copying. It uses the full Git blob IDs in `patches/` and skips identical files on a rerun. It also accepts a `git archive` of this revision for source inspection. The build needs a real clone with submodules.

Alternatively, substitute these commands for the two installer commands on a clean checkout. Both routes have the same contents.

```bash
patch="$PWD/patches/0001-deepseek-v41-blackhole.patch"
git -C "$TT_METAL_HOME" -c core.whitespace=cr-at-eol apply --check "$patch"
git -C "$TT_METAL_HOME" -c core.whitespace=cr-at-eol apply "$patch"
```

The build creates the development image, compiles the release runtime and host helpers, prepares `python_env` and checks native imports. Set `CMAKE_BUILD_PARALLEL_LEVEL` to adjust parallelism (default 4). If Python setup was interrupted, `scripts/build.sh --rebuild-venv` replaces the clone's `python_env`, including any local changes in that environment.

## Weights

Hugging Face lists [510 GB for the pinned snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518). Budget roughly 1 TiB or more of free disk for the complete installation. The table gives the calculated payload sizes before metadata and temporary files. Conversion time has not been measured for this script.

| Output | Contents | GiB |
| --- | --- | ---: |
| `PAGE_STORE` | 40 layers × 4 owners × 96 full-width experts, dithered BFP4 | 293.47 |
| `SLICES` | 256 selected channels per expert, mixed BFP4/BFP2 | 32.40 |
| `DRAFTS` | 3 blocks × 128 BFP4 draft experts | 7.34 |

Use a trusted checkpoint. The server loads tokenizer and encoding code from it. To download the public snapshot and convert it using the development image, run

```bash
scripts/prepare-weights.sh --download
```

To use an existing local snapshot instead, set `CHECKPOINT` to the directory containing `config.json`, `inference/`, `encoding/`, the tokenizer, `model.safetensors.index.json` and the weight shards. Run `scripts/prepare-weights.sh` without `--download`. Keep the checkpoint after conversion. The server still reads it.

### Default inputs

The default uses the original channel selections and startup order. It needs no calibration prompts or routing traces. Both files contain only numeric IDs.

| File | Contents | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [channels-r256.npy](data/channels-r256.npy) | 40 layers × 384 experts × 256 channel IDs, unsigned 16-bit | 7,864,448 | `1fba0d201fd27d7a56515379000af3cd033dfadc5aff9481c8e7aedefed158b6` |
| [startup-code.json](data/startup-code.json) | 3,408 expert IDs in slot order across four cards | 13,058 | `51228aae67cac510540b27b3ad17f7f8f53b70eacd33542ccbb09dd537b585ab` |

The script checks both files, restores the per-layer channel tables and packs all 96 experts per card in each layer. The full pages use `bf4-dither`. The slices use rank 256 and `bf2-w2`. The startup order is specific to the `code` profile with 13 slots per card through layer 35 and 96 thereafter.

The script compares all 320 full-page payload checksums with those recorded for the measured store. A warning means the full pages differ. This comparison covers only the full pages. The exact checkpoint revision used for the measurements is unknown. The pinned download and complete conversion still need end-to-end verification.

### Optional recalibration

Use `scripts/prepare-weights.sh --recalibrate` to regenerate both inputs with the CPU reference. This alternative uses twelve replacement prompts. It ranks experts by frequency with the `code` prompt held out and selects channels from the observed expert inputs. Expect different startup rankings and slice contents.

Only `--recalibrate` reads `$CACHE_ROOT/calibration.json`. To supply custom prompts, put a JSON object with twelve named prompt strings, including `code`, in that file. Use letters, digits, hyphens and underscores in names. Each rendered prompt must fit in 2,048 tokens. The other eleven prompts together must cover at least 32 distinct experts per card in each layer. If coverage is insufficient, use longer, more varied prompts.

### Resuming conversion

Rerun the same command to resume with unchanged inputs. Use a fresh slice directory for the first run. Partial trial outputs from the standalone packer can appear full-sized. The wrapper requires its own completed-layer checksums before it reuses them. Keep prepared files immutable.

When switching modes or changing prompts, use a fresh `CACHE_ROOT`, including new slice and residency directories. If the checkpoint is unchanged you can point `CHECKPOINT`, `PAGE_STORE`, `DRAFTS` and `DEV_HOME` at their previous locations. Use fresh weight and calibration directories for a different checkpoint.

### Configuration

Export any overrides in the shell used for all steps. The launchers mount paths at the same locations inside Docker. Keep input and output directories distinct. If you change `CACHE_ROOT` after building, keep `DEV_HOME` at its original location because the virtual environment can link to Python there. For a local checkpoint, make sure any symlink targets are also visible inside the mounts.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TT_METAL_HOME` | `$HOME/tt-metal` | Dedicated upstream clone |
| `CACHE_ROOT` | `$HOME/.cache/ds41` | Model caches, calibration and request records |
| `CHECKPOINT` | `$CACHE_ROOT/DeepSeek-V4.1-Flash-1017` | Original snapshot |
| `PAGE_STORE` | `$CACHE_ROOT/bf4-dither` | Packed full-width expert pages and helper |
| `SLICES` | `$CACHE_ROOT/r256-w2b2` | Reduced expert weights |
| `DRAFTS` | `$CACHE_ROOT/dspark-bfp4` | Draft banks |
| `RESIDENCY_ROOT` | `$CACHE_ROOT/reference/residency` | Startup order in `seeds.json`. Recalibration also stores traces in the sibling `picks` directory. |
| `DEV_HOME` | `$CACHE_ROOT/dev-home` | Persistent container home and build caches |
| `IMAGE` | `ds41-dev:22.04` | Development image tag |
| `PREP_THREADS` | `2` | CPU math threads during preparation. The tile encoder uses up to two workers separately. |
| `DEVICE_GID` | unset | Extra numeric group ID if required for device access |
| `CTX` | `262144` | Allocated token capacity, including the response |
| `PORT` | `8031` | Loopback HTTP port |

## Serve

The launcher uses Docker host networking, `SYS_NICE` and a 203,073,081,344-byte memory-lock limit. It claims a cache lock and the container name `ds41-blackhole`. These do not reserve devices against unrelated workloads.

```bash
scripts/serve.sh --dry-run
set -o pipefail
scripts/serve.sh 2>&1 | tee server.log
```

Wait for the JSON `ready` event. To allocate fewer tokens, pass the context length as a positional argument, for example `scripts/serve.sh 65536`. This overrides `CTX`. The device index capacity stays at 262,144. Stop the foreground process with Ctrl+C or run `docker stop ds41-blackhole`.

From another terminal, check readiness and send a request. The endpoint listens on loopback only.

```bash
base="http://localhost:${PORT:-8031}"
curl -fsS "$base/health"
curl -fsS "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 17 plus 25?"}],"temperature":0,"enable_thinking":false,"max_tokens":32}'
```

**Streaming is buffered.** The preset can resample a malformed tool call, so it holds the reply until generation finishes. Even a streaming client gets the content at the end. Only one request executes at a time.

## Measure

Run the following with the full context allocation. The short requests are examples reconstructed from the evaluation prompts. The long-prompt generator targets approximate sizes and uses a new document at each size.

```bash
base="http://localhost:${PORT:-8031}"
python3 bench/openai-request-replay-speed.py --base "$base" --repeat 2 \
  bench/story.json bench/code.json
python3 bench/openai-prefill-needle.py --base "$base" \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --sizes 16000,64000,128000,240000 --depth 0.9 --max-tokens 64
python3 bench/tt-model-request-log.py server.log
```

Read throughput from the last command. The first two tools also report client-side timing, which measures the final burst of buffered text. It overstates decode speed. Use the server log's `reused` field to identify prefix reuse when comparing runs.

**To test retrieval**, add `--no-thinking` to the needle command above. This sends `"enable_thinking": false`. To keep thinking enabled, raise `--max-tokens` enough to allow a visible answer after reasoning. The 64-token command above uses the original timing settings. If reasoning exhausts the budget and `answer_head` is empty, disregard the `correct` field.

## Test

After applying the overlay, run the CPU suite in the development image built above. The test launcher bypasses tt-metal's hardware fixtures. It requires neither a checkpoint nor access to the cards.

```bash
scripts/test.sh
```

To use a local CPU Python environment, run `PYTHON=python3 scripts/test.sh --local`. Use Python 3.10 with pytest, CPU PyTorch 2.11, NumPy, safetensors, transformers, Pillow, PyYAML and SymPy. G++ must support C++17 and OpenMP. The suite compiles two small libraries in temporary storage that must support hard links and executable mappings.

Tests cover numerical packing, routing, paging, attention, drafting, sampling, prompt formatting and server sessions. The build, conversion, serve and test launchers accept `--dry-run` to inspect the commands without executing them.

## Credits and licenses

Built on [Tenstorrent tt-metal](https://github.com/tenstorrent/tt-metal) under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution and changes. DeepSeek provides the [model and weights under the MIT license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/LICENSE). The bundled reference implementation includes its [original license](overlay/models/demos/blackhole/deepseek_v41/reference/deepseek/LICENSE).
