# AGENTS.md

Notes for working in this repository. The product is **Nexllama**; the crate
directory is `crates/app` and it is **its own Cargo workspace** (excluded from
the root workspace), so app commands run from inside `crates/app`.

## Layout

- `crates/infer-core` — inference engine (speculative decoding, EAGLE-3, etc.)
- `crates/infer-daemon` — HTTP daemon that hosts a loaded model
- `crates/infer-hub` — HuggingFace search/list/download client
- `crates/model-index`, `crates/gguf-probe` — model metadata helpers
- `crates/app` — Tauri desktop app (separate workspace; `nexllama-app`)
- `frontend/` — SvelteKit UI
- `vendor/` — patched `bindgen` and the `llama-cpp-4` / `llama-cpp-sys-4`
  crates. The sys crate builds a llama.cpp tree from
  `vendor/llama-cpp-sys-4/llama.cpp`, which is **not committed** (third-party
  C/C++, ~190 MB): `scripts/build.ps1` fetches it on the first build, or run
  `scripts/fetch-llama-cpp.ps1` yourself. The pinned release is v1.1.1 — the
  first one that knows the `qwen4` architecture.

## Build, test, lint

Root workspace (all crates except the app):

```powershell
cargo fmt --all
cargo clippy -p infer-hub --all-targets -- -D warnings   # per crate as needed
cargo test
```

App (from `crates/app`):

```powershell
cargo clippy -- -D warnings
```

Frontend (from repo root):

```powershell
npm --prefix frontend run build     # production build into frontend/dist
npm --prefix frontend run dev       # dev server
```

There is no separate frontend typecheck/lint script; `vite build` is the gate
(it prints pre-existing a11y warnings that are not failures).

## Backends

Each backend is a self-contained `infer-daemon` build staged into
`crates/app/backends/<backend>/` (gitignored, never committed):

```powershell
scripts\build-daemon.ps1 -Backend cpu|cuda|vulkan -Release
```

It sets `CARGO_TARGET_DIR=target/backend-<backend>` so backends do not share a
target dir. `package.ps1` clears that variable before the desktop build so the
bundle lands under the app's own `target/`.

## Packaging

```powershell
scripts\package.ps1 -Edition full|lite|both    # default full
```

- `-Edition both` is required to get **both** installers from one run. A lone
  `-Edition lite` run overwrites the plain-named installer before renaming it,
  which deletes the full one.
- Output: `crates/app/target/release/bundle/nsis/Nexllama_0.1.0_x64[-lite]-setup.exe`.
- `-Native` is off by default on purpose: shipped backends must run on any CPU,
  so they are built against a baseline, not the build host's ISA.
- Default backends are `cpu` + `cuda`, plus `vulkan` **when a Vulkan SDK is
  found**. When none is found the AMD/Intel path silently uses CPU.
- A backend folder left by an earlier build is **deleted** before packaging:
  `tauri.conf.json` bundles `backends/**/*`, so a stale one would ship old code
  under a new version number.
- Two environment variables are needed on this machine and are not set for you:
  `LIBCLANG_PATH` (bindgen; `C:\Program Files\LLVM\bin` does not exist here, use
  the Python `clang\native` folder) and `TAURI_SIGNING_PRIVATE_KEY` (updater
  signature, `~/.tauri/nexllama.key`, empty password). Without the first the
  daemon build fails in `llama-cpp-sys`; without the second `tauri build` fails
  after makensis has already written the installer.

## Vulkan SDK (for the `vulkan` backend)

`ggml-vulkan` needs `glslc`, the Vulkan headers, `vulkan-1.lib`, and the
SPIRV-Headers CMake config (`CMakeLists.txt` under `ggml/src/ggml-vulkan`).
`build.rs` locates the SDK via `$env:VULKAN_SDK` (validated by the presence of
`Lib\vulkan-1.lib`), then the registry, then `C:\VulkanSDK\<version>`.

The LunarG download CDN is not reachable from this environment, so a **portable
SDK** is assembled under `%TEMP%\opencode\vulkan\sdk` (not committed):

```
sdk\
  Include\vulkan\ + Include\vk_video\     # Vulkan-Headers
  include\spirv\                          # SPIRV-Headers
  share\cmake\SPIRV-Headers\              # SPIRV-HeadersConfig.cmake
  Lib\vulkan-1.lib                        # synthesized from C:\Windows\System32\vulkan-1.dll
  Bin\glslc.exe + shaderc/glslang/SPIRV-Tools DLLs
```

To build or package the Vulkan backend:

```powershell
$sdk = "C:\Users\ADMINI~1\AppData\Local\Temp\opencode\vulkan\sdk"
$env:VULKAN_SDK = $sdk
$env:Path = "$sdk\Bin;$env:Path"
scripts\build-daemon.ps1 -Backend vulkan -Release
scripts\package.ps1 -Edition both
```

`vulkan-1.lib` only names symbols; the runtime `vulkan-1.dll` comes from the
installed GPU driver and is not redistributed. If the SDK directory is cleared,
it must be reassembled from Vulkan-Headers, SPIRV-Headers, and MSYS2
`shaderc`/`glslang`/`spirv-tools` packages.

## Server mode (`llama-server`)

The daemon can host a `llama-server` child and forward `/v1/*` to it, which is
what several people sharing one card need. The binary is **not** built by the
daemon build: `llama-cpp-sys-4` ships a llama.cpp copy with `tools/server`
stripped, so it comes from the full tree at the commit the crate pins.

```powershell
# Build both variants from the full source tree (see docs/benchmarks/concurrency.md
# for where the tree comes from). GGML_NATIVE=OFF matters: the CPU fallback inside
# a CUDA build must not be compiled for the build host's ISA.
cmake -S <llama.cpp> -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF `
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_CURL=OFF
cmake --build build-cpu --target llama-server -j 20
```

`llama-server` is a shared-library build, so the exe is a thin launcher: it needs
its own `llama*.dll` / `ggml*.dll` / `mtmd*.dll`. Those go into
`crates/app/backends/<backend>/server/` — **never** flat in the backend folder,
where they would collide with the daemon's copies of the same names (different
CMake runs). The daemon adds the parent folder to the child's `PATH` so the CUDA
runtime in `<backend>/` resolves.

Packaging picks the stage up from a directory tree:

```powershell
scripts\stage-llama-server.ps1 -Backend cuda -From <llama.cpp>\build-cuda\bin
$env:NEXLLAMA_LLAMA_SERVER_DIR = "D:\builds\llama-server"   # cpu\ and cuda\ inside
scripts\package.ps1 -Edition both
```

`package.ps1` warns when the variable is unset: the installer then ships without
server mode, and Settings reports that no binary was found instead of leaving a
switch that does nothing.

## Never commit

`crates/app/backends/`, `target/`, `frontend/dist/`, `models/`, and any
`*.gguf`/`*.bin`/`*.safetensors` (see `.gitignore`).
