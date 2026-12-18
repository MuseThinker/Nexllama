mod cloud;
mod http;
mod hub;
mod lifecycle;
mod server_mode;
mod state;
mod tts;
mod tune;
mod ui;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use tracing_subscriber::EnvFilter;

use infer_core::{Engine, FlashAttn, LoadConfig, LoadMode};

use crate::state::{AppState, Loaded, RuntimeStats, TtsModel};

#[derive(Parser, Debug)]
#[command(name = "infer-daemon", about = "Local llama.cpp inference daemon")]
struct Args {
    /// GGUF model to load at startup. Can be repeated for multiple models.
    #[arg(long)]
    model: Vec<String>,

    /// TCP port to listen on.
    #[arg(long, default_value_t = 15656)]
    port: u16,

    /// Interface to bind. Use 0.0.0.0 to accept connections from the network.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Require this bearer token on every request except /health.
    #[arg(long)]
    api_key: Option<String>,

    /// Check the token for local callers too.
    ///
    /// By default a token guards the network, not the machine: a request that
    /// arrives over loopback is answered without it, the way a local tool
    /// would be. `host.docker.internal` counts as local — Docker Desktop
    /// proxies container traffic through a loopback connection, so a container
    /// calling the host is exempt as well. Pass this when even processes on
    /// this machine must present the token.
    #[arg(long, default_value_t = false)]
    require_token_local: bool,

    /// Run on a routable interface without a token.
    ///
    /// The server has no accounts, no rate limit and no quota, so anyone who
    /// can reach the port can load models onto the GPU and spend its time.
    /// That combination is refused unless it is asked for by name — this is the
    /// flag a container or reverse proxy sets when something in front of it
    /// already authenticates callers.
    #[arg(long, default_value_t = false)]
    allow_unauthenticated: bool,

    /// Extra browser origin allowed to call this server, e.g.
    /// `https://example.com`. Repeatable; this machine's own origins are always
    /// allowed.
    #[arg(long = "cors-origin")]
    cors_origin: Vec<String>,

    /// Serve the web UI from this directory on the same port.
    ///
    /// Without it this is a plain API server and `GET /` is the banner that says
    /// so. With it, the built UI is answered from `/` and its assets from the
    /// paths they were built at, which is what lets a container ship the app as
    /// a single port instead of a second web server in front of it.
    #[arg(long = "ui-dir")]
    ui_dir: Option<PathBuf>,

    /// Folder listed by `GET /admin/models`.
    ///
    /// Unset means that endpoint answers "no library", which is the truth for a
    /// daemon that was handed models by path (`--model`) and never asked to look
    /// at a folder.
    #[arg(long = "models-dir")]
    models_dir: Option<PathBuf>,

    /// `llama-tts` executable used by `/v1/audio/speech`.
    ///
    /// Defaults to `llama-tts.exe` beside this daemon, which is where the
    /// packaged backends keep it.
    #[arg(long = "tts-bin")]
    tts_bin: Option<PathBuf>,

    /// Resident speech worker used by `/v1/audio/speech`.
    ///
    /// Defaults to `llama-tts-worker.exe` beside this daemon. When it is
    /// missing, speech falls back to one `llama-tts` process per request.
    #[arg(long = "tts-worker-bin")]
    tts_worker_bin: Option<PathBuf>,

    /// Serve chat through a `llama-server` child process instead of this
    /// process's own decode loop.
    ///
    /// The in-process engine answers one request at a time; `llama-server` does
    /// continuous batching with `--parallel` slots, which is what several people
    /// sharing one card need. Point this at `llama-server.exe`; `/admin/server`
    /// starts and stops it, and `/v1/*` is forwarded to it while it runs.
    #[arg(long = "server-exe")]
    server_exe: Option<PathBuf>,

    /// Slots the managed `llama-server` serves at once.
    ///
    /// The context is divided between them: `-c 32768 -np 8` gives each
    /// conversation 4k. Four is the measured sweet spot on a 24 GB card; see
    /// `docs/benchmarks/concurrency.md`.
    #[arg(long = "server-parallel", default_value_t = 4)]
    server_parallel: u32,

    /// Layers to offload to the GPU (999 = all).
    #[arg(long, default_value_t = 999)]
    n_gpu_layers: u32,

    /// GPU used for the first layers.
    #[arg(long, default_value_t = 0)]
    main_gpu: i32,

    /// Context size. 0 = size it from the device and the checkpoint.
    #[arg(long, default_value_t = 0)]
    n_ctx: u32,

    /// Logical batch size.
    #[arg(long, default_value_t = 2048)]
    n_batch: u32,

    /// Physical (micro) batch size.
    #[arg(long, default_value_t = 512)]
    n_ubatch: u32,

    /// CPU threads (0 = llama.cpp default).
    #[arg(long, default_value_t = 0)]
    threads: i32,

    /// CPU threads for prompt processing (0 = same as --threads).
    #[arg(long, default_value_t = 0)]
    threads_batch: i32,

    /// Weight load mode: auto | none | mmap | mlock | mmap_mlock | dio.
    #[arg(long, default_value = "auto")]
    load_mode: String,

    /// Lock the model in RAM.
    #[arg(long, default_value_t = false)]
    mlock: bool,

    /// Flash attention: auto | on | off.
    #[arg(long, default_value = "auto")]
    flash_attn: String,

    /// Disable offloading the KV cache to the GPU.
    #[arg(long, default_value_t = false)]
    no_offload_kqv: bool,

    /// Load the model's bundled MTP head for speculative decoding.
    #[arg(long, default_value_t = false)]
    load_mtp: bool,

    /// Recurrent-state snapshots per sequence for draft rollback.
    #[arg(long, default_value_t = 0)]
    n_rs_seq: u32,

    /// MTP speculative decoding: draft tokens per round (upstream
    /// --spec-draft-n-max). 0 takes the budget from --load-mtp, so it only
    /// disables MTP when --load-mtp is not set. Implies --load-mtp and
    /// --n-rs-seq.
    #[arg(long, default_value_t = 0)]
    mtp_n_max: u32,

    /// Multimodal projector that lets the model read images.
    ///
    /// Pass it once to serve every startup model, or once per --model to pair
    /// them by position. It is a startup option only: a model loaded later from
    /// the library brings its own.
    #[arg(long)]
    mmproj: Vec<PathBuf>,

    /// A separate draft checkpoint (DFlash / EAGLE-3) that proposes tokens for
    /// the model it sits next to.
    ///
    /// Pairing works the same way as --mmproj. This is not the bundled MTP
    /// head, which needs no file: see --load-mtp and --mtp-n-max.
    #[arg(long)]
    draft_model: Vec<PathBuf>,

    /// Draft tokens per round for --draft-model (0 = the engine's default).
    #[arg(long, default_value_t = 0)]
    draft_n_max: u32,

    /// RoPE base frequency (0 = model default).
    #[arg(long, default_value_t = 0.0)]
    rope_freq_base: f32,

    /// RoPE frequency scaling (0 = model default).
    #[arg(long, default_value_t = 0.0)]
    rope_freq_scale: f32,

    /// Seconds to keep an idle model resident (0 = forever).
    #[arg(long, default_value_t = 0)]
    keep_alive_secs: u64,

    /// File backing the cross-session n-gram draft cache.
    ///
    /// Speculative decoding only. Learned continuations are written back here so
    /// drafts keep working after a restart; without it the cache is in-memory.
    #[arg(long)]
    ngram_cache: Option<PathBuf>,

    /// Default reasoning mode for startup models: on | off (default: model's own).
    #[arg(long)]
    thinking: Option<String>,
}

fn parse_load_mode(s: &str) -> LoadMode {
    match s.to_ascii_lowercase().as_str() {
        "none" => LoadMode::None,
        "mmap" => LoadMode::Mmap,
        "mlock" => LoadMode::Mlock,
        "mmap_mlock" | "mmap+mlock" => LoadMode::MmapMlock,
        "dio" | "direct_io" | "directio" => LoadMode::DirectIo,
        _ => LoadMode::Auto,
    }
}

fn parse_flash(s: &str) -> FlashAttn {
    match s.to_ascii_lowercase().as_str() {
        "on" | "enabled" => FlashAttn::On,
        "off" | "disabled" => FlashAttn::Off,
        _ => FlashAttn::Auto,
    }
}

fn parse_thinking(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "enabled" => Some(true),
        "off" | "false" | "0" | "disabled" => Some(false),
        _ => None,
    }
}

/// Whether a bind address only accepts connections from this machine.
///
/// Blanket "not loopback" would treat `127.0.0.2` or `::1` as exposed, so the
/// common spellings are checked explicitly and anything unrecognised is assumed
/// to be routable — the safe direction for a warning.
fn is_loopback(host: &str) -> bool {
    let host = host.trim().trim_start_matches('[').trim_end_matches(']');
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    false
}

/// Where `llama-tts` lives.
///
/// The packaged backends put it beside `infer-daemon.exe`, so that is the first
/// place to look. An explicit flag wins; otherwise the sibling is used even if
/// it does not exist yet, so the error at request time can name the exact path
/// that was expected instead of saying "not configured".
fn resolve_tts_bin(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path);
    }
    let exe = std::env::current_exe().ok()?;
    let name = if cfg!(windows) {
        "llama-tts.exe"
    } else {
        "llama-tts"
    };
    Some(exe.parent()?.join(name))
}

/// Where the resident speech worker lives.
///
/// Same rule as [`resolve_tts_bin`]: an explicit flag wins, otherwise the
/// sibling next to the daemon. The worker is optional; without it speech falls
/// back to the one-shot `llama-tts` path.
fn resolve_tts_worker_bin(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path);
    }
    let exe = std::env::current_exe().ok()?;
    let name = if cfg!(windows) {
        "llama-tts-worker.exe"
    } else {
        "llama-tts-worker"
    };
    Some(exe.parent()?.join(name))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let args = Args::parse();
    watch_parent();
    let startup_thinking = args.thinking.as_deref().and_then(parse_thinking);

    let mut base = LoadConfig::new("");
    base.n_gpu_layers = args.n_gpu_layers;
    base.main_gpu = args.main_gpu;
    base.n_ctx = args.n_ctx;
    base.n_batch = args.n_batch;
    base.n_ubatch = args.n_ubatch;
    base.n_threads = (args.threads > 0).then_some(args.threads);
    base.n_threads_batch = (args.threads_batch > 0).then_some(args.threads_batch);
    base.load_mode = parse_load_mode(&args.load_mode);
    base.use_mlock = args.mlock;
    base.flash_attn = parse_flash(&args.flash_attn);
    base.offload_kqv = !args.no_offload_kqv;
    base.load_mtp = args.load_mtp;
    base.n_rs_seq = args.n_rs_seq;
    base.mtp_n_max = args.mtp_n_max;
    if args.mtp_n_max > 0 {
        base.n_rs_seq = base.n_rs_seq.max((args.mtp_n_max as i32).max(4) as u32);
        base.load_mtp = true;
    }
    base.rope_freq_base = args.rope_freq_base;
    base.rope_freq_scale = args.rope_freq_scale;
    base.ngram_cache = args.ngram_cache.clone();

    // Checked before anything is loaded: a mispaired list would otherwise only
    // surface after the first model was already resident in VRAM.
    for (flag, n) in [
        ("--mmproj", args.mmproj.len()),
        ("--draft-model", args.draft_model.len()),
    ] {
        if n > 1 && n != args.model.len() {
            anyhow::bail!(
                "{flag} was given {n} times but there are {} startup models",
                args.model.len()
            );
        }
    }

    let state = AppState::new(Duration::from_secs(args.keep_alive_secs), base.clone())
        .with_models_dir(args.models_dir.clone())
        .with_tts_bin(resolve_tts_bin(args.tts_bin.clone()))
        .with_tts_worker_bin(resolve_tts_worker_bin(args.tts_worker_bin.clone()))
        .with_server(args.server_exe.clone(), args.server_parallel)
        .with_require_token_local(args.require_token_local);

    // A startup model is not fast: 33 GB of weights have to be read and a
    // context built before the first token, which is minutes. Loading it before
    // the listener existed meant nothing answered on the port for that whole
    // time, and the app — whose health probe is the only thing that says
    // "connected" — told the user the service was not running while it was, in
    // fact, still loading. The socket is bound first and the models are loaded
    // behind it (spawned below, after the bind), so the port answers from the
    // first second and the load shows up as what it is.
    let startup_models = args.model.clone();
    let startup_mmproj = args.mmproj.clone();
    let startup_draft = args.draft_model.clone();
    let startup_draft_n_max = args.draft_n_max;
    // Claim the load slots before the listener starts answering: a Load click
    // arriving in the first moments used to race the not-yet-started startup
    // task and start a second copy of the model on the same card.
    let startup_slots: Vec<_> = startup_models
        .iter()
        .map(|model| {
            let stem = Path::new(model)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model");
            state.begin_load(model_index::split_stem(stem))
        })
        .collect();
    let startup_state = state.clone();
    let startup_base = base.clone();
    let startup_load = async move {
        let mut startup_slots = startup_slots;
        let mut first = true;
        for (i, model) in startup_models.iter().enumerate() {
            // Projector and draft file describe *this* model, so they are
            // resolved per model and never left in the base config: that config
            // is also where a later load from the library starts from, and the
            // library's model has its own files to bring.
            let one = |values: &[PathBuf]| {
                if values.len() == 1 {
                    values.first().cloned()
                } else {
                    values.get(i).cloned()
                }
            };
            let mut cfg = startup_base.clone();
            cfg.model_path = model.clone().into();
            cfg.mmproj = one(&startup_mmproj);
            cfg.draft_model = one(&startup_draft);
            // `--load-mtp` is daemon-wide, but only a generation model that
            // actually ships the head may act on it. Without this, auto-loading an
            // embedding model beside a chat model made every startup model ask for
            // a head, so the flag had to be dropped for all of them — and MTP
            // silently disappeared after a restart.
            if cfg.load_mtp
                && !(infer_core::model_class_of(std::path::Path::new(model)) == "llm"
                    && infer_core::has_mtp(std::path::Path::new(model)))
            {
                cfg.load_mtp = false;
                // `--mtp-n-max` also implies the head (`load_mtp || mtp_n_max > 0`),
                // so clearing only the flag would still ask an embedding model to
                // draft and fail its load.
                cfg.mtp_n_max = 0;
            }
            cfg.draft_n_max = startup_draft_n_max;
            // Embedding, rerank, ASR and TTS contexts are chosen from their own
            // class; a daemon-wide `--ctx-size` or advanced-panel value must not
            // impose a chat-sized cache on them.
            let ctx_class =
                infer_core::context_class_of(std::path::Path::new(model), cfg.mmproj.as_deref());
            if ctx_class != "llm" {
                cfg.n_ctx = 0;
            }
            cfg.n_parallel = startup_state.server_parallel.clamp(1, 32);
            // An automatic context is sized here exactly as it is on `/admin/load`.
            // Zero must not reach llama.cpp: it reads 0 as "the model's own default",
            // which for a long-context checkpoint means the full 256k KV cache —
            // most of the card, for a context nobody asked for.
            if cfg.n_ctx == 0 {
                if let Ok(hardware) = infer_core::hwprofile::probe() {
                    let path = std::path::Path::new(model);
                    cfg.n_ctx = infer_core::fit::auto_ctx_kv(
                        ctx_class,
                        infer_core::fit::train_ctx(path),
                        infer_core::fit::ModelFootprint::of(path),
                        &hardware,
                        cfg.cache_type_k == infer_core::KvCacheType::Q8_0,
                    );
                    tracing::info!(n_ctx = cfg.n_ctx, "context sized automatically");
                }
            }
            let path = cfg.model_path.clone();
            let draft_model = cfg
                .draft_model
                .as_ref()
                .map(|p| p.to_string_lossy().to_string());
            let mmproj = cfg.mmproj.as_ref().map(|p| p.to_string_lossy().to_string());
            let id = Path::new(model)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model");
            // The same normalisation `/admin/load` applies: `...-00001-of-00003`
            // and the model it belongs to are one id. Without it a startup load
            // and a click on the same checkpoint produced two entries that
            // released each other, and a request naming either found the other
            // one gone.
            let id = model_index::split_stem(id).to_string();
            let Some(slot) = startup_slots.get_mut(i).and_then(Option::take) else {
                tracing::warn!(%id, "duplicate startup model; skipping");
                continue;
            };
            // Serialise with `/admin/load` as well: two different checkpoints
            // loading at once would size themselves against the same free VRAM.
            let _one_load_at_a_time = startup_state.load_lock.lock().await;
            let n_gpu_layers = cfg.n_gpu_layers;
            let n_ctx = cfg.n_ctx;
            let load_mtp = cfg.load_mtp;
            // Kept so this model can be reloaded after the idle reaper frees it.
            let config = cfg.clone();

            // Speech models do not go through `Engine::load`: their output is audio,
            // and llama.cpp serves them from the `llama-tts` sidecar. Register the
            // pairing now so `/v1/audio/speech` works from the first request.
            if infer_core::model_class_of(Path::new(model)) == "tts" {
                let Some(mmproj) = cfg.mmproj.clone() else {
                    tracing::error!(
                        %id,
                        "startup TTS model has no audio projector (--mmproj); serving without it"
                    );
                    continue;
                };
                let now = Instant::now();
                let worker_weights = path.clone();
                let worker_mmproj = mmproj.clone();
                let worker_cfg = config.clone();
                let mut guard = startup_state.inner.lock().await;
                guard.tts.insert(
                    id.clone(),
                    TtsModel {
                        id: id.clone(),
                        path,
                        mmproj,
                        config,
                        n_gpu_layers,
                        loaded_at: now,
                        last_used: now,
                    },
                );
                drop(guard);
                // Start loading in the background; the first speech request waits
                // for the READY handshake.
                if let Err(e) = startup_state
                    .tts_worker
                    .start(id.clone(), worker_weights, worker_mmproj, &worker_cfg)
                    .await
                {
                    tracing::warn!(%id, error = %e, "startup speech worker failed to start");
                }
                tracing::info!(%id, "registered startup speech model");
                continue;
            }

            // In server mode a startup chat/vision model is hosted by
            // llama-server too, so a restart does not quietly drop back to the
            // single-request engine.
            if ctx_class == "llm" {
                if let Some(exe) = startup_state.server_exe.clone() {
                    let port = match crate::http::free_port() {
                        Ok(p) => p,
                        Err(e) => {
                            tracing::error!(%id, error = %e, "startup server could not reserve a port");
                            continue;
                        }
                    };
                    match crate::server_mode::ServerProc::spawn(
                        &exe,
                        &cfg,
                        id.clone(),
                        port,
                        startup_state.server_parallel,
                        startup_thinking,
                    )
                    .await
                    {
                        Ok(proc) => {
                            {
                                let mut guard = startup_state.inner.lock().await;
                                if first {
                                    guard.default_model = Some(id.clone());
                                    first = false;
                                }
                            }
                            *startup_state.server.lock().await = Some(proc);
                            tracing::info!(%id, "started startup llama-server");
                        }
                        Err(e) => {
                            tracing::error!(%id, error = %e, "startup llama-server failed; serving without it");
                        }
                    }
                    drop(slot);
                    continue;
                }
            }

            // The file name reaches the log; the full path does not. A log that
            // lives on disk indefinitely does not need a record of where the user
            // keeps their models.
            let draft = draft_model
                .as_deref()
                .map(Path::new)
                .and_then(Path::file_name)
                .and_then(|n| n.to_str())
                .unwrap_or("none");
            tracing::info!(%id, %draft, "loading startup model");
            // A startup model is a convenience, not a requirement: the file may have
            // been moved since it was configured, and a daemon that exits on that
            // leaves the UI unable to load anything else. Log it and keep serving —
            // the library can still load whatever is actually on disk.
            let engine = match tokio::task::spawn_blocking(move || {
                Engine::load(cfg, |ev| tracing::info!(?ev, "load"))
            })
            .await
            {
                Ok(Ok(engine)) => engine,
                Ok(Err(e)) => {
                    tracing::error!(%id, error = %e, "startup model failed to load; serving without it");
                    continue;
                }
                Err(e) => {
                    tracing::error!(%id, error = %e, "startup model load task failed; serving without it");
                    continue;
                }
            };

            let info = engine.info().clone();
            let mut guard = startup_state.inner.lock().await;
            let now = Instant::now();
            guard.models.insert(
                id.clone(),
                Loaded {
                    id: id.clone(),
                    path,
                    engine,
                    info,
                    config,
                    loaded_at: now,
                    last_used: now,
                    n_gpu_layers,
                    n_ctx,
                    load_mtp,
                    mmproj,
                    draft_model,
                    thinking: startup_thinking,
                    loras: Vec::new(),
                    in_flight: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    stats: std::sync::Arc::new(std::sync::Mutex::new(RuntimeStats::default())),
                },
            );
            if first {
                guard.default_model = Some(id);
                first = false;
            }
            drop(guard);
            drop(slot);
        }
    };

    lifecycle::spawn_reaper(state.clone(), Duration::from_secs(5));

    // An empty token used to be read as "no authentication", which quietly
    // turned the flag meant to protect the server into the one that opens it.
    // Say so instead: either there is a token or there is not, and the caller
    // gets to find out which.
    let api_key = match args.api_key.as_deref().map(str::trim) {
        Some("") => {
            anyhow::bail!(
                "--api-key was given but is blank; pass a token, or drop the flag and pass \
                 --allow-unauthenticated"
            );
        }
        Some(k) => Some(Arc::new(k.to_string())),
        // The desktop app passes the token this way: an environment variable
        // is not visible in `ps` or the task manager, which an `--api-key`
        // argument is.
        None => std::env::var("NEXLLAMA_API_KEY")
            .ok()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .map(Arc::new),
    };
    if api_key.is_none() && !is_loopback(&args.host) && !args.allow_unauthenticated {
        anyhow::bail!(
            "refusing to listen on {} without --api-key: anyone who can reach this port can \
             load models and spend GPU time on them. Pass --api-key <token>, bind to \
             127.0.0.1, or pass --allow-unauthenticated if something else guards the port",
            args.host
        );
    }

    let app = http::router(
        state,
        api_key,
        args.cors_origin.clone(),
        args.ui_dir.clone(),
    );
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("infer-daemon listening on http://{addr}");
    tokio::spawn(startup_load);

    // Connect info is what lets the token check tell "this machine" from "the
    // network": a loopback peer is exempt unless `--require-token-local` was
    // asked for, which is how a container calling `host.docker.internal` gets
    // in without the token while a browser on the LAN still has to present it.
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    Ok(())
}

/// Exit when the process that started us is gone.
///
/// A desktop app that is killed rather than closed used to leave its daemon
/// running: the model stayed in memory and the port stayed taken. On Windows a
/// job object handles that from outside; the other platforms have no equivalent
/// we can attach to a child, so the daemon watches for its parent instead.
#[cfg(unix)]
fn watch_parent() {
    let parent = std::env::var("NEXLLAMA_PARENT_PID")
        .ok()
        .and_then(|s| s.parse::<libc::pid_t>().ok())
        .filter(|p| *p > 1);
    let Some(parent) = parent else {
        return;
    };
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(2));
        // Re-parented to init once the starter is gone, so the id simply stops
        // matching; no signal handling needed.
        if unsafe { libc::getppid() } != parent {
            tracing::info!("the app that started this daemon is gone; shutting down");
            std::process::exit(0);
        }
    });
}

#[cfg(not(unix))]
fn watch_parent() {}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutdown signal received");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_detection() {
        for host in [
            "127.0.0.1",
            "127.0.0.53",
            "localhost",
            "LOCALHOST",
            "::1",
            "[::1]",
        ] {
            assert!(is_loopback(host), "{host} should count as loopback");
        }
        for host in [
            "0.0.0.0",
            "192.168.1.20",
            "10.0.0.5",
            "::",
            "example.local",
            "",
        ] {
            assert!(!is_loopback(host), "{host} should count as routable");
        }
    }
}
