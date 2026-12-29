# CI and releases

English | [简体中文](releasing.zh-CN.md)

The `CI and Release` GitHub Actions workflow builds CUDA packages for Linux x86-64
(Ubuntu 22.04) and Windows x64 (Windows Server 2022 / MSVC) against a CUDA
12.9 / 13.2 matrix. It uses pinned vcpkg dependencies and the Go version in the
router's `go.mod`.

## Publish a version

1. Change the semantic version in the repository root `VERSION` file:

   ```text
   1.5.0
   ```

2. Commit the version change with the release changes and push it to `main`.
3. Wait for all platform builds. The workflow creates tag `v1.5.0`, creates a
   draft Release, uploads the Linux `.tar.gz`, Windows `.zip`, and matching
   `.sha256` files, then publishes the Release with generated notes.

No personal access token is needed: only the release job receives
`contents: write` through `GITHUB_TOKEN`. If a run fails after creating the tag
or draft, re-running it resumes that unpublished version. A push whose `VERSION`
already has a published Release runs normal CI and does not replace that Release.
Increment `VERSION` again to publish another release.

## Build without publishing

PRs and pushes to `main` run CI automatically. `Actions → CI and Release → Run
workflow` on `main` also builds downloadable artifacts and publishes the version
only if it does not already have a Release. Pull requests and manual runs from
other branches never publish.

PRs compile for SM 86 to keep review builds smaller. Main and manual builds
compile for SM 75, 80, 86, 87, 89, 90, 100 and 120. Toolkit and architecture changes
should be made together in `.github/workflows/ci.yml` and `tools/ci/build_release.py`.
HIP/ROCm and ARM builds are not included in this workflow.

## Vulkan inference packages

CI builds `*-linux-x64-vulkan.tar.gz` on Ubuntu 24.04, `*-windows-x64-vulkan.zip` on Windows Server 2022, and `*-macos-arm64-vulkan.tar.gz` on macOS 26 (Apple Silicon) and publishes all three with SHA-256 checksums.
`tools/ci/build_vulkan.py` packages the inference server, vocabulary, runtime libraries, startup script and notices. On macOS arm64 (macOS 26+), the bundle also includes `libvulkan.1.dylib`, Mesa's `libvulkan_kosmickrisp.dylib` driver and a relative ICD manifest (`share/vulkan/icd.d/libkosmickrisp_icd.json`), with `@loader_path` library paths and ad-hoc code signing (`codesign --force --sign -`). CI extracts each archive and checks the version, runtime files and startup script with `--help`.

Put one `.pth` or `.rwkvq` model in the extracted `bundle/`. Run `./start.sh` on Linux/macOS or double-click `start.cmd` on Windows. You can also run `./start.sh /path/to/model.pth --port 8001` or drag a model onto `start.cmd`. Check `http://127.0.0.1:8000/v1/models` with the default settings. No CUDA, Python or Vulkan SDK installation is required.
On macOS, releases built without an Apple Developer certificate are ad-hoc signed; if Gatekeeper blocks a browser-downloaded archive after extraction, run `xattr -dr com.apple.quarantine bundle/` once to allow execution.
See the [Vulkan README](https://github.com/Alic-Li/rwkv_lightning_cuda/blob/main/vulkan/README.md) for local builds.

## CUDA package contents and use

Each CUDA archive contains a single `bundle/` directory, staged at
`build/bundle/`:

```text
bundle/
├── README.md
├── README_zh.md
├── assets/
├── .agents/skills/rwkv-lightning-cuda/
│   ├── SKILL.md
│   └── references/
├── dist/
│   ├── assets/
│   └── index.html
├── lib/                  # Linux runtime dependencies
├── rwkv_launcher
├── rwkv_router
├── router.config.example.toml
├── rwkv_lighting_cuda
├── rwkv_miss_tune
├── rwkv_mtp_train
├── rwkv_nora_tune
├── rwkv_nora_tune_server
├── rwkv_miss_tune_server
├── rwkv_quantize
├── rwkv_state_tune
├── rwkv_state_tune_server
├── rwkv_state_tune_dp    # Linux only
├── rwkv_miss_tune_dp     # Linux only
├── rwkv_nora_tune_dp     # Linux only
├── tools/online_rl.py
├── docs/
└── rwkv_vocab_v20230424.txt
```

The two READMEs use the images in `assets/`. The project skill and its reference guides are in the hidden `.agents/skills/rwkv-lightning-cuda/` directory. The archive includes the guides in `docs/` and module guides at their original relative paths. Links to source code and tests require the matching repository checkout.

CI installs frontend dependencies from `bun.lock`, runs lint/tests, and rebuilds
`dist/` before compiling the launcher. The same frontend is embedded in the Go
executable and copied into the archive. Asset hashes and library names vary with
the build and CUDA version; they are not hardcoded. Windows executables use `.exe`
and runtime DLLs sit beside them. Linux CI installs NCCL and requires all three
`*_tune_dp` CLIs; Windows disables NCCL DP. Models are not included. The [English](peft-weight-merge.md) and [Chinese](peft-weight-merge.zh-CN.md) merge guides are always included. The `rwkv_peft_weight_merge` and `rwkv_weight_patch` binaries are included only when PEFT merge is enabled.

Extract the whole directory, change into it, and run `rwkv_launcher` (Windows:
`rwkv_launcher.exe`). The launcher uses the included vocabulary by default.
Linux libraries are resolved using the executables' origin-relative RPATH.
Pass `--vocab ./rwkv_vocab_v20230424.txt` when using the state, MiSS, or NoRA tuning CLI
(its compiled default points to the build machine's source tree).

The target machine needs an NVIDIA driver compatible with the CUDA version of the
package (12.9 or 13.2) and its GPU. Linux packages require glibc 2.35 or newer.
CUDA development tools are not required
on the target machine. Keep the bundled CUDA and third-party runtime libraries
with the executables.

Verify an archive on Linux:

```bash
sha256sum --check rwkv-lightning-v0.1.0-linux-x64-cuda12.9.tar.gz.sha256
```

On Windows, compare `Get-FileHash <archive.zip> -Algorithm SHA256` with the `.sha256`
file. Checksums detect corruption; they are not signatures.

Every executable in the package prints its own version with `--version` or `-v`
and exits: one line, `<program> <version>`, on stdout.

```console
$ ./rwkv_lighting_cuda --version
rwkv_lighting_cuda 1.8.7
$ ./rwkv_router -v | cut -d' ' -f2
1.8.7
```

The C++ binaries take the version from `VERSION` at CMake configure time. The Go
launcher and router are stamped at packaging time and print `dev` when built
with a plain `go build`.

## What CI verifies

Both platforms run router tests and Go vet, compile all C++/CUDA targets including
GPU tests, and run nine CPU-only CTest suites covering the tokenizer, PTH archive,
quantized archive, prefill admission, state-tuning API, uploaded-state store,
prefix-cache index, checkpoint configuration and MTP training windows.
Packaging fails on unresolved runtime dependencies. CI checks each relocated
C++ CLI's `--help` and verifies that `--version` and `-v` print exactly
`<program> <version>` for every packaged executable.

The [MTP trainer](../src/mtp_train/README.md) ships in all four CUDA packages.
CI runs `rwkv_mtp_train --check-data` from outside the bundle using a small JSONL
sample and the vocabulary beside the executable. This check needs no model or GPU.

Hosted runners have no CUDA GPU. Kernel correctness, inference, GPU state tuning
and performance still require validation on a GPU before publishing; CI does not
claim these tests passed. CTest logs are uploaded even on failure.

Implementation: `tools/ci/build_release.py` builds/tests/packages both platforms;
`tools/ci/vcpkg.json` lists dependencies; the workflow handles provisioning, caching,
artifacts and releases. You can run the Python script locally on Linux/Windows
with CUDA in `CUDA_PATH`, the pinned vcpkg checkout in `third_party/vcpkg`, Go,
Bun (run `bun install --frozen-lockfile` and `bun run build` in the launcher first),
CMake, Ninja and the platform compiler available (MSVC developer shell on Windows).

## Recover from GitHub API failures

The publisher (`tools/ci/publish_release.py`) retries transient API failures up to
five times with backoff. Tag and draft creation re-check server state before each
retry, so a successful create with a lost response can resume. Release notes are
generated separately; if that service fails, a short fallback description is used.
Assets are uploaded through the REST `upload_url` returned by the release API,
using its numeric release ID rather than resolving the tag again through
`gh release upload`. Same-name assets (including incomplete uploads) are removed
before retrying. Tag lookup also falls back to paginated release listing to find
existing drafts, matching interrupted drafts by release name when they sit on an
`untagged-<hex>` placeholder tag. GitHub also rewrites a draft's `tag_name` to a
placeholder whenever a PATCH touches the draft while the target tag ref already
exists (observed on release-notes updates right after the tag was created). The
publisher therefore re-reads and re-pins the real tag right before publishing
and verifies the binding again afterwards, failing the job rather than letting
the release land on a placeholder tag and the next push publish the same
version again.
Uploads are checked for completed state and file size.
The release remains a draft if
any upload fails. Already published releases are never overwritten.

After changing the workflow or publisher, push the fix to `main` (or run the
workflow on that updated commit). Re-running an old failed run uses its original
workflow/code, not this fix. An unpublished version such as `1.4.1` can keep its
current `VERSION`; no tag/draft deletion is required. A persistent GitHub outage
can still exhaust retries; retry the updated run once GitHub recovers.

Release bundles also include the standalone `rwkv_router` (`rwkv_router.exe` on
Windows). Copy `router.config.example.toml` to `router.config.toml`, configure the
listen address and backends, then run `./rwkv_router -config router.config.toml`
(use `./rwkv_router.exe` on Windows). CI builds the router with `CGO_ENABLED=0`
and smoke-tests `--help` before archiving the bundle.

All three online RL servers participate in dependency packaging and relocated `--help` checks. See the [online RL guide](online-rl.md) for startup, the Python loop, and recovery. Pass `--vocab ./rwkv_vocab_v20230424.txt` when running them from an extracted archive.
