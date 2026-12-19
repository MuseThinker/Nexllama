use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{ConnectInfo, Path as AxumPath, Request, State};
use axum::http::{header, header::AUTHORIZATION, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;

use infer_core::{
    ChatMsg, Engine, EngineHandle, FitReport, FlashAttn, InferError, LoadConfig, LoadMode,
    LoraAdapter, SamplerParams,
};

use crate::cloud;
use crate::state::{
    record_stats, AppState, DaemonState, Dormant, InFlight, Loaded, RuntimeStats, TtsModel,
};

/// Shared secret required on every request when set.
pub type ApiKey = Option<Arc<String>>;

/// Upper bounds on what a request may ask this server to allocate or repeat.
///
/// These are not tuning values. `/admin/load` hands `n_ctx` and `n_batch`
/// straight to llama.cpp, which sizes the KV cache and the batch from them: a
/// request carrying `n_ctx: 4294967295` does not fail cleanly, it asks the
/// allocator for terabytes and takes the whole process — and every model
/// loaded in it — down. Checking here turns that into a 400.
mod limits {
    /// Largest context a load may ask for. The KV cache is
    /// O(n_ctx × n_layer × n_embd), so this is the one that matters most.
    pub const N_CTX: u32 = 1 << 20;
    /// Largest logical batch.
    pub const N_BATCH: u32 = 1 << 16;
    /// Largest physical (micro) batch.
    pub const N_UBATCH: u32 = 1 << 16;
    /// Most layers that can be offloaded.
    pub const N_GPU_LAYERS: u32 = 4096;
    /// Most layers whose experts may be kept on the CPU.
    pub const N_CPU_MOE: u32 = 4096;
    /// Largest GPU expert cache a load may ask for, in MiB.
    pub const MOE_CACHE_MIB: u32 = 1 << 20;
    /// Most threads that can be requested.
    pub const THREADS: i32 = 1024;
    /// Largest request body accepted.
    ///
    /// A chat transcript carries images as base64, so this has to be generous:
    /// 64 MB is far past any real prompt, and it stops a client from pushing an
    /// unbounded blob into memory a megabyte at a time.
    pub const BODY_BYTES: usize = 64 * 1024 * 1024;
}

pub fn router(
    state: AppState,
    api_key: ApiKey,
    cors_origins: Vec<String>,
    ui_dir: Option<std::path::PathBuf>,
) -> Router {
    let protected = Router::new()
        // OpenAI-compatible surface.
        .route("/v1", get(list_models))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(embeddings))
        // Speech synthesis, served by the `llama-tts` sidecar. Same port and
        // same bearer token as everything else; no second server to expose.
        .route("/v1/audio/speech", post(speech))
        // Speech recognition, served in-process by an ASR bundle (llama.cpp's
        // mtmd audio projector). OpenAI-compatible multipart surface.
        .route("/v1/audio/transcriptions", post(transcription))
        // Upstream llama.cpp registers the same four rerank spellings.
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/v1/reranking", post(rerank))
        .route("/reranking", post(rerank))
        // Ollama-compatible surface, so an example written against Ollama works
        // here by changing the port and nothing else.
        .route("/api/tags", get(ollama_tags))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .route("/api/embed", post(ollama_embed))
        .route("/api/embeddings", post(ollama_embeddings_legacy))
        .route("/admin/status", get(status))
        .route("/admin/load", post(load))
        .route("/admin/unload", post(unload))
        .route("/admin/fit", post(fit_check))
        // Measured tuning: rank context-level configurations by real speed on
        // this machine. The sweep unloads the resident instance and runs on
        // its own thread; the report lands under the job's id.
        .route("/admin/tune", get(tune_list).post(tune_start))
        .route("/admin/tune/{id}", get(tune_status))
        .route("/admin/tune/{id}/cancel", post(tune_cancel))
        // The models folder, read with the same rules the desktop library uses
        // (`model-index`), so a browser opened against this daemon shows the
        // library the app would show. Only when `--models-dir` named one.
        .route("/admin/models", get(list_models_folder))
        // HuggingFace search and downloads, so the browser UI has the same
        // catalog the desktop app gets from its Tauri commands.
        .route("/admin/hub/authors", get(crate::hub::authors))
        .route("/admin/hub/search", get(crate::hub::search))
        .route("/admin/hub/files", get(crate::hub::files))
        .route(
            "/admin/hub/download",
            get(crate::hub::status).post(crate::hub::download),
        )
        .route("/admin/hub/download/pause", post(crate::hub::pause))
        .route("/admin/hub/download/cancel", post(crate::hub::cancel))
        .route("/admin/hub/downloads", get(crate::hub::downloads))
        // Cloud providers: pushed by the desktop app over loopback. The key is
        // write-only — `GET` lists the providers but never their keys.
        .route("/admin/providers", get(list_providers).post(set_providers))
        .route("/admin/providers/test", post(test_provider))
        // The `auto` alias's preference: local-first (default) or cloud-first.
        .route("/admin/routing", get(get_routing).post(set_routing))
        // The hosted llama-server: start, stop, and what is running.
        .route("/admin/server", get(server_status))
        .route("/admin/server/start", post(server_start))
        .route("/admin/server/stop", post(server_stop))
        // Forwarding sits *inside* the key check. As an outer layer it proxied
        // `/v1/*` before `require_key` ran, so a hosted llama-server answered
        // anyone who could reach the port — the one thing the token exists to
        // prevent. `route_layer` applies the last call outermost, so the token
        // is checked first and only then is the request handed over.
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            forward_to_server,
        ))
        .route_layer(middleware::from_fn_with_state(
            (api_key, state.require_token_local),
            require_key,
        ));

    let api = Router::new()
        .route("/openapi.json", get(openapi))
        .route("/docs", get(docs))
        .route("/api/version", get(ollama_version))
        .route("/health", get(health))
        .merge(protected);

    // With a UI to serve, `/` is the app rather than the banner: the banner is
    // where you go when there is no UI, and an API-only daemon on a port with
    // nothing else on it should still say what it is. The API is merged on top
    // either way, so the UI and the engine are one port.
    let app = match ui_dir {
        Some(dir) => crate::ui::router(dir).merge(api),
        None => api.route("/", get(root)),
    };

    app.layer(cors_layer(&cors_origins))
        .layer(RequestBodyLimitLayer::new(limits::BODY_BYTES))
        // `RequestBodyLimitLayer` caps the stream, but extractors keep their own
        // 2 MB default — below a real audio upload, and `Multipart` is an
        // extractor. Both limits have to be raised.
        .layer(axum::extract::DefaultBodyLimit::max(limits::BODY_BYTES))
        .with_state(state)
}

/// The models folder behind `GET /admin/models`.
///
/// Answers `{"dir": null, "models": []}` when no folder was configured rather
/// than a 404: the caller is a UI asking "what is there?", and "there is no
/// folder configured" is a fact about this daemon, not a missing endpoint. A
/// folder that cannot be read is an error with the reason — that is a volume
/// that went missing, and saying so beats an empty list that looks like an empty
/// library.
async fn list_models_folder(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Some(dir) = state.models_dir.as_deref().cloned() else {
        return Ok(Json(json!({ "dir": null, "models": [] })));
    };
    // Reading GGUF headers is file IO, and a library on a slow disk can hold a
    // worker for a while. Off the async runtime so a scan cannot delay the
    // chat completions running next to it.
    let models = tokio::task::spawn_blocking(move || model_index::scan(&dir))
        .await
        .map_err(|e| ApiError::Worker(format!("listing models failed: {e}")))?
        .map_err(ApiError::Worker)?;
    Ok(Json(json!({
        "dir": state.models_dir.as_deref().map(|d| d.to_string_lossy().to_string()),
        "models": models,
    })))
}

/// Which browser origins may call this server.
///
/// `CorsLayer::permissive()` answered every cross-origin request, which turned
/// "open a web page" into "drive this daemon": any site the machine visited
/// could load a model, burn GPU time and read the replies, whether or not a
/// token was configured. Only origins that are this app — the WebView it
/// serves, the dev server, or one the operator named with `--cors-origin` —
/// are answered.
///
/// Programmatic clients are unaffected either way: curl, Python and the desktop
/// app send no `Origin` header, and CORS is a browser rule, not a server one.
fn cors_layer(extra: &[String]) -> CorsLayer {
    const LOCAL: &[&str] = &[
        // Tauri's WebView, and the dev server that feeds it.
        "http://asset.localhost",
        "tauri://localhost",
        "http://tauri.localhost",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ];
    let allowed: Vec<HeaderValue> = LOCAL
        .iter()
        .copied()
        .chain(extra.iter().map(String::as_str))
        .filter_map(|o| HeaderValue::from_str(o).ok())
        .collect();

    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(move |origin: &HeaderValue, _| {
            allowed.contains(origin)
        }))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([AUTHORIZATION, header::CONTENT_TYPE])
        .max_age(std::time::Duration::from_secs(600))
}

/// `GET /openapi.json` — the specification, parsed once and handed out as-is.
///
/// Parsing at first use keeps a malformed document from booting, and the drift
/// test below keeps it from describing routes that do not exist.
async fn openapi() -> Json<serde_json::Value> {
    static SPEC: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    Json(
        SPEC.get_or_init(|| {
            serde_json::from_str(include_str!("../openapi.json")).expect("openapi.json parses")
        })
        .clone(),
    )
}

/// `GET /docs` — a browsable list built from the specification.
///
/// The page renders itself from `/openapi.json` with no script or style fetched
/// from anywhere: this runs on machines that may have no internet at all.
async fn docs() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        include_str!("docs.html"),
    )
}

/// `GET /` — the banner.
///
/// Pointing a browser or a curl at the base URL is the first thing anyone does;
/// answering with a JSON menu beats a 404.
async fn root(State(state): State<AppState>) -> Json<serde_json::Value> {
    let loaded = state.inner.lock().await.ids().len();
    Json(json!({
        "name": "Nexllama",
        "version": env!("CARGO_PKG_VERSION"),
        "status": "ok",
        "models_loaded": loaded,
        "endpoints": {
            "list_models": ["GET /v1", "GET /v1/models", "GET /api/tags"],
            "chat": ["POST /v1/chat/completions", "POST /api/chat", "POST /api/generate"],
            "embeddings": ["POST /v1/embeddings", "POST /api/embed", "POST /api/embeddings"],
            "rerank": ["POST /v1/rerank", "POST /rerank"],
            "admin": ["GET /health", "GET /admin/status", "POST /admin/load", "POST /admin/unload", "POST /admin/fit"]
        }
    }))
}

/// `GET /api/version` — Ollama clients ask for this before anything else.
async fn ollama_version() -> Json<serde_json::Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

/// `GET /api/tags` — Ollama's model list.
async fn ollama_tags(State(state): State<AppState>) -> Json<serde_json::Value> {
    let guard = state.inner.lock().await;
    let mut models: Vec<serde_json::Value> = guard
        .models
        .values()
        .map(|l| {
            json!({
                "name": l.id,
                "model": l.id,
                "size": l.info.model_size,
                "digest": "",
                "modified_at": "",
                "details": {
                    "family": l.info.description,
                    "parameter_size": format!("{:.2}B", l.info.n_params as f64 / 1e9),
                    "quantization_level": l.info.ftype,
                    "class": l.info.model_class,
                },
            })
        })
        .collect();
    models.extend(guard.tts.values().map(|t| {
        json!({
            "name": t.id,
            "model": t.id,
            "size": std::fs::metadata(&t.path).map(|m| m.len()).unwrap_or(0),
            "digest": "",
            "modified_at": "",
            "details": { "family": "speech synthesis", "parameter_size": "", "quantization_level": null, "class": "tts" },
        })
    }));
    drop(guard);
    {
        let mut server = state.server.lock().await;
        if let Some(p) = server.as_mut() {
            if p.is_alive() {
                models.push(json!({
                    "name": p.model_id,
                    "model": p.model_id,
                    "size": std::fs::metadata(&p.model_path).map(|m| m.len()).unwrap_or(0),
                    "digest": "",
                    "modified_at": "",
                    "details": { "family": "llama-server", "parameter_size": "", "quantization_level": null, "class": "llm" },
                }));
            } else {
                *server = None;
            }
        }
    }
    Json(json!({ "models": models }))
}

/// Reject requests that do not carry the configured bearer token.
///
/// Binding to a routable interface hands this server to the whole network, and
/// it has no accounts of its own, so the token is the only thing standing
/// between a stranger and someone's GPU. `/health` stays open for readiness
/// probes; it exposes loaded model names and nothing more.
/// Whether the request came in over loopback.
///
/// `ConnectInfo` exists only when the server was started with
/// `into_make_service_with_connect_info`, which `main` does. A request that
/// carries no peer address (a test, or an embedding) is treated as remote —
/// the safe answer.
fn is_loopback_peer(request: &Request) -> bool {
    request
        .extensions()
        .get::<ConnectInfo<std::net::SocketAddr>>()
        .map(|ConnectInfo(addr)| addr.ip().is_loopback())
        .unwrap_or(false)
}

/// Reject a request that does not carry the configured token.
///
/// The token guards the *network*. A caller on this machine is answered without
/// it unless `--require-token-local` was passed: a local process can already
/// read the model files, and every local-first tool behaves this way. Docker
/// Desktop proxies container traffic to the host over a loopback connection, so
/// `host.docker.internal` arrives here as `127.0.0.1` and is covered too — while
/// a browser on the LAN is not.
async fn require_key(
    State((key, require_local)): State<(ApiKey, bool)>,
    request: Request,
    next: Next,
) -> Response {
    let Some(expected) = key else {
        return next.run(request).await;
    };

    // A CORS preflight never carries credentials, and it has to reach the CORS
    // layer to be answered. Rejecting it here would break every cross-origin
    // browser client that does send a token on the real request.
    if request.method() == Method::OPTIONS {
        return next.run(request).await;
    }

    if !require_local && is_loopback_peer(&request) {
        return next.run(request).await;
    }

    let presented = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);

    // A plain compare is fine here: this guards a local model server, not a
    // timing-sensitive secret, and keeping it constant-length avoids leaking
    // anything through early returns.
    let ok = match presented {
        Some(got) => {
            let (a, b) = (got.as_bytes(), expected.as_bytes());
            a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
        }
        None => false,
    };

    if ok {
        return next.run(request).await;
    }

    (
        StatusCode::UNAUTHORIZED,
        [(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"nexllama\""),
        )],
        Json(json!({ "error": "missing or invalid bearer token" })),
    )
        .into_response()
}

#[derive(Debug)]
pub enum ApiError {
    NotLoaded,
    NotFound(String),
    /// A request asked for something outside what this server will do.
    BadRequest(String),
    Model(String),
    Worker(String),
    /// A cloud provider returned an error (or could not be reached). Carries the
    /// provider's own status so the client sees, say, a 401 as a 401.
    Upstream(StatusCode, String),
}

impl ApiError {
    fn code(&self) -> StatusCode {
        match self {
            ApiError::NotLoaded => StatusCode::CONFLICT,
            ApiError::NotFound(_) | ApiError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ApiError::Model(_) | ApiError::Worker(_) => StatusCode::INTERNAL_SERVER_ERROR,
            ApiError::Upstream(code, _) => *code,
        }
    }

    fn message(&self) -> String {
        match self {
            ApiError::NotLoaded => "no model loaded".to_string(),
            ApiError::NotFound(m)
            | ApiError::BadRequest(m)
            | ApiError::Model(m)
            | ApiError::Worker(m)
            | ApiError::Upstream(_, m) => m.clone(),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

type ApiResult<T> = std::result::Result<T, ApiError>;

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.code(), Json(json!({ "error": self.message() }))).into_response()
    }
}

impl From<InferError> for ApiError {
    fn from(e: InferError) -> Self {
        match &e {
            // A bad parameter or a class mismatch is the caller's mistake:
            // naming the field with a 400 lets a client fix the request, where
            // a 500 reads as "the server is broken" and invites a retry that
            // will fail the same way.
            InferError::InvalidParameter(_) | InferError::Unsupported { .. } => {
                ApiError::BadRequest(e.to_string())
            }
            _ => ApiError::Model(e.to_string()),
        }
    }
}

impl From<tokio::task::JoinError> for ApiError {
    fn from(e: tokio::task::JoinError) -> Self {
        ApiError::Worker(e.to_string())
    }
}

async fn health(State(state): State<AppState>) -> Response {
    let guard = state.inner.lock().await;
    // A model can sit in the map and still be unable to answer: its worker
    // thread may have exited. Asking costs nothing, and answering "ok" while
    // every loaded model is dead is what makes a readiness probe useless — the
    // orchestrator never learns to restart this.
    let dead: Vec<String> = guard
        .models
        .iter()
        .filter(|(_, l)| !l.engine.handle().is_alive())
        .map(|(id, _)| id.clone())
        .collect();
    if !dead.is_empty() {
        tracing::error!(?dead, "loaded models are no longer answering");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "degraded", "unresponsive": dead })),
        )
            .into_response();
    }
    Json(json!({
        "status": "ok",
        // Lets the app check that the process answering here is the one it
        // started, rather than a leftover holding the port.
        "pid": std::process::id(),
        "models_loaded": guard.ids().len(),
        "models": guard.ids(),
        // The port answers before a startup model is loaded, so this is what
        // tells "nothing loaded" apart from "still coming up".
        "loading": state.loading_now(),
        "default_model": guard.default_model,
        "keep_alive_secs": guard.keep_alive.as_secs(),
    }))
    .into_response()
}

/// A hosted llama-server, shaped like a resident model.
///
/// The status list, the chat picker and the model card all read the same shape,
/// so a server that answers the same API needs no special case in the UI.
fn server_entry(p: &crate::server_mode::ServerProc) -> serde_json::Value {
    let class = infer_core::model_class_of(&p.model_path);
    let (vision, audio) = match p.mmproj.as_deref() {
        Some(mmproj) => (
            infer_core::mmproj_has_vision(mmproj),
            infer_core::mmproj_has_audio(mmproj),
        ),
        None => (false, false),
    };
    json!({
        "id": p.model_id,
        "path": p.model_path,
        "info": {
            "model_class": class,
            "vision": vision,
            "audio": audio,
            "mtp": infer_core::has_mtp(&p.model_path),
            "n_ctx": p.n_ctx,
            "n_ctx_train": p.n_ctx,
            "pooling": "none",
            "mmproj_path": p.mmproj.as_ref().map(|m| m.display().to_string()),
            "description": p.model_id,
        },
        "n_gpu_layers": p.n_gpu_layers,
        "n_ctx": p.n_ctx,
        "n_cpu_moe": 0,
        "moe_cache_mib": 0,
        "prefix_cache": false,
        "load_mtp": false,
        "mmproj": p.mmproj.as_ref().map(|m| m.display().to_string()),
        "draft_model": serde_json::Value::Null,
        "loras": [],
        "loaded_secs_ago": 0,
        "idle_secs": 0,
        "perf": serde_json::Value::Null,
        "loaded": true,
        "server": {
            "port": p.port(),
            "parallel": p.parallel,
            "base": p.base(),
        },
    })
}

async fn status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let guard = state.inner.lock().await;
    let mut models: Vec<serde_json::Value> = guard
        .models
        .values()
        .map(|l| {
            // Read under its own lock and tolerate poisoning: a model that has
            // already answered should not be able to take /admin/status down
            // with it over a statistic.
            let perf = l.stats.lock().ok().map(|s| {
                json!({
                    "requests": s.requests,
                    "tokens": s.tokens,
                    "tokens_per_second": round2(s.tokens_per_second),
                    "first_token_ms": round2(s.first_token_ms),
                    "draft_acceptance": s.draft_acceptance.map(round2),
                })
            });
            json!({
                "id": l.id,
                "path": l.path,
                "info": l.info,
                "n_gpu_layers": l.n_gpu_layers,
                "n_ctx": l.n_ctx,
                "n_cpu_moe": l.config.n_cpu_moe,
                "moe_cache_mib": l.config.moe_cache_mib,
                "prefix_cache": l.config.prefix_cache,
                // The whole load configuration, in the same vocabulary the load
                // endpoint accepts, so a client can tell what is running from
                // what the settings page would load next.
                "config": l.config,
                "load_mtp": l.load_mtp,
                "mmproj": l.mmproj,
                "draft_model": l.draft_model,
                "loras": l.loras,
                "loaded_secs_ago": l.loaded_at.elapsed().as_secs(),
                "idle_secs": l.last_used.elapsed().as_secs(),
                "perf": perf,
                "loaded": true,
            })
        })
        .collect();
    // Models freed while idle are still names a client can ask for — the first
    // request reloads them — so they are listed too, marked as not loaded.
    models.extend(guard.dormant.values().map(|d| {
        json!({
            "id": d.id,
            "path": d.path,
            "info": d.info,
            "n_gpu_layers": d.n_gpu_layers,
            "n_ctx": d.n_ctx,
            "n_cpu_moe": d.config.n_cpu_moe,
            "moe_cache_mib": d.config.moe_cache_mib,
            "prefix_cache": d.config.prefix_cache,
            "config": d.config,
            "load_mtp": d.load_mtp,
            "mmproj": d.mmproj,
            "draft_model": d.draft_model,
            "loras": d.loras,
            "loaded_secs_ago": 0,
            "idle_secs": 0,
            "perf": serde_json::Value::Null,
            "loaded": false,
        })
    }));
    // Speech models are registered with a resident worker: the model is
    // loaded once and stays in memory until it is unloaded, so it has no chat
    // performance figures.
    for t in guard.tts.values() {
        let worker = state.tts_worker.status().await;
        models.push(json!({
            "id": t.id,
            "path": t.path,
            "info": { "model_class": "tts", "description": format!("{} (speech)", t.id) },
            "n_gpu_layers": t.n_gpu_layers,
            "n_ctx": t.config.n_ctx,
            "load_mtp": false,
            "mmproj": t.mmproj,
            "draft_model": serde_json::Value::Null,
            "loras": Vec::<String>::new(),
            "loaded_secs_ago": t.loaded_at.elapsed().as_secs(),
            "idle_secs": t.last_used.elapsed().as_secs(),
            "perf": serde_json::Value::Null,
            "loaded": true,
            "worker": worker.label(),
            "worker_error": worker.error(),
        }));
    }
    // Cloud providers are callable through this same port, so list them here
    // too — with `model_class: llm` so a chat client keeps them, and `cloud`
    // set so the UI can tell them from the local ones. The `auto` alias is
    // deliberately *not* here: it is an API-side routing policy, not a model to
    // pick from the library or the chat dropdown.
    //
    // Scoped: this is a `std` read guard, which is not `Send`, and the hosted
    // server's lock below is awaited.
    {
        let providers = state
            .cloud
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for p in providers.iter() {
            for m in &p.models {
                models.push(json!({
                    "id": format!("{}/{}", p.id, m),
                    "info": { "model_class": "llm" },
                    "cloud": true,
                    "provider": p.name,
                    "loaded": true,
                }));
            }
        }
    }
    // The hosted server is listed with the same shape, but its lock must not be
    // taken while the model lock is held: that guard is not `Send`, and holding
    // it across an await would also block every request behind this one.
    let default_model = guard.default_model.clone();
    let keep_alive_secs = guard.keep_alive.as_secs();
    drop(guard);
    {
        let mut server = state.server.lock().await;
        if let Some(p) = server.as_mut() {
            if p.is_alive() {
                models.push(server_entry(p));
            } else {
                *server = None;
            }
        }
    }
    Json(json!({
        "models": models,
        "default_model": default_model,
        "keep_alive_secs": keep_alive_secs,
    }))
}

#[derive(Deserialize)]
struct FitRequest {
    /// Path to a GGUF already on disk.
    #[serde(default)]
    model: Option<String>,
    /// Context to measure against; `0` (the default) sizes it automatically.
    #[serde(default)]
    n_ctx: Option<u32>,
    /// Size in bytes of a file that is *not* on disk yet.
    ///
    /// Given instead of `model` when there is nothing to open — a download that
    /// has not started. Checking that is the only way to warn before several
    /// gigabytes have already been transferred.
    #[serde(default)]
    size_bytes: Option<u64>,
}

/// `POST /admin/fit` — measure one checkpoint against this machine.
///
/// Advisory in every field, and it never refuses a model on its own. The whole
/// point of measuring is that guessing has already been tried: an auto-tuner
/// that offloads too much gets the process killed part-way through a load,
/// which is a worse outcome than loading something that turns out slow. So this
/// reports, and the caller decides.
async fn fit_check(
    State(state): State<AppState>,
    Json(req): Json<FitRequest>,
) -> Result<Json<FitReport>, ApiError> {
    // A size needs no file, which is the point: it can be checked before the
    // download that would have brought the file.
    if let Some(bytes) = req.size_bytes {
        let hardware = tokio::task::spawn_blocking(infer_core::hwprofile::probe)
            .await
            .map_err(|e| ApiError::Model(format!("hardware probe failed: {e}")))?
            .map_err(|e| ApiError::Model(e.to_string()))?;
        return Ok(Json(infer_core::fit::from_size(bytes, hardware)));
    }

    let Some(model) = req.model else {
        return Err(ApiError::BadRequest(
            "fit needs either `model` (a path) or `size_bytes` (a size)".into(),
        ));
    };
    // A later shard has no metadata to measure; the first one is the checkpoint.
    let path = model_index::first_shard(std::path::Path::new(&model))
        .unwrap_or_else(|| std::path::PathBuf::from(&model));
    let n_ctx = req.n_ctx.unwrap_or(0);
    // llama.cpp's fitter loads the checkpoint a second time inside this
    // process, which fails while another model is resident — so an honest
    // "not measured" beats an attempt that ends in a null result.
    let resident = { state.inner.lock().await.models.len() };
    // Measuring reads the checkpoint's metadata, which is real file input on a
    // multi-gigabyte file; it must not run on the async runtime.
    let report = tokio::task::spawn_blocking(move || {
        if resident > 0 {
            infer_core::fit::fit_unmeasured(
                &path,
                n_ctx,
                "not measured: a model is resident, and measuring would load this checkpoint a second time in the same process; unload to measure",
            )
        } else {
            infer_core::fit::fit(&path, n_ctx)
        }
    })
    .await
    .map_err(|e| ApiError::Model(format!("fit task failed: {e}")))?
    .map_err(|e| ApiError::Model(e.to_string()))?;
    Ok(Json(report))
}

/// A residency slot: one model of each kind stays resident, and loading
/// another of the same kind releases the first.
///
/// Chat and vision are separate slots even though both are `llm` class,
/// because a projector model answers a different kind of request and the two
/// are routinely wanted at once — an OCR pass feeding a chat turn.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelSlot {
    Chat,
    Vision,
    /// Speech recognition: an LLM whose projector is an audio encoder. Kept
    /// apart from Chat so a transcription model is not picked as the default
    /// chat model, and so `/v1/chat/completions` can refuse it by slot.
    Audio,
    Embedding,
    Rerank,
}

impl ModelSlot {
    fn label(self) -> &'static str {
        match self {
            ModelSlot::Chat => "the other chat model",
            ModelSlot::Vision => "the other vision model",
            ModelSlot::Audio => "the other speech model",
            ModelSlot::Embedding => "the other embedding model",
            ModelSlot::Rerank => "the other rerank model",
        }
    }
}

/// The slot a checkpoint occupies, read from its header alone.
///
/// `mmproj` is passed in when the caller already knows — a bundle being loaded
/// with its projector — because the projector file is what makes it one, and
/// that pairing is only known at load time. An audio projector outranks the
/// text checkpoint's class: an ASR bundle's weights are an ordinary LLM.
fn model_slot_for(path: &std::path::Path, mmproj: Option<&std::path::Path>) -> Option<ModelSlot> {
    let class = infer_core::model_class_of(path);
    match class {
        "embedding" => Some(ModelSlot::Embedding),
        "rerank" => Some(ModelSlot::Rerank),
        // An unreadable file classifies as a chat model, which is the safe
        // default: it will simply be asked to serve as one.
        _ => match mmproj {
            Some(mmproj) if infer_core::mmproj_has_audio(mmproj) => Some(ModelSlot::Audio),
            Some(_) => Some(ModelSlot::Vision),
            None => Some(ModelSlot::Chat),
        },
    }
}

/// The slot of a model that is already loaded.
fn slot_of(info: &infer_core::EngineInfo) -> ModelSlot {
    match info.model_class.as_str() {
        "embedding" => ModelSlot::Embedding,
        "rerank" => ModelSlot::Rerank,
        // A speech bundle is filed as `asr` even when it was loaded without its
        // encoder, so it takes the audio slot instead of the chat one.
        "asr" => ModelSlot::Audio,
        _ if info.audio && !info.vision => ModelSlot::Audio,
        _ if info.vision => ModelSlot::Vision,
        _ => ModelSlot::Chat,
    }
}

/// Release every resident model sharing `slot` but `keep`, and return them.
async fn park_models_in_slot(state: &AppState, keep: &str, slot: ModelSlot) -> Vec<Loaded> {
    let mut guard = state.inner.lock().await;
    let stale: Vec<String> = guard
        .models
        .iter()
        .filter(|(k, m)| k.as_str() != keep && slot_of(&m.info) == slot)
        .map(|(k, _)| k.clone())
        .collect();
    let mut parked = Vec::new();
    for other in stale {
        if let Some(l) = guard.models.remove(&other) {
            tracing::info!(%other, "released: one model per slot is resident at a time");
            if guard.default_model.as_deref() == Some(other.as_str()) {
                // The chat panel should follow the model the caller just asked
                // for, not keep pointing at the one it replaced.
                guard.default_model = None;
            }
            guard.dormant.insert(other, Dormant::from_loaded(&l));
            parked.push(l);
        }
    }
    parked
}

/// Release every resident model except `keep`, parking rather than dropping.
///
/// Used when a load has already failed: the device can be full because *another
/// slot's* model is sitting on it, and a caller switching models should not have
/// to know which one is in the way. Parking keeps them reloadable, so the worst
/// case is that they are listed as released rather than resident.
async fn release_all_except(state: &AppState, keep: &str) -> Vec<Loaded> {
    let mut guard = state.inner.lock().await;
    let others: Vec<String> = guard
        .models
        .keys()
        .filter(|k| k.as_str() != keep)
        .cloned()
        .collect();
    let mut freed = Vec::new();
    for id in others {
        if let Some(l) = guard.models.remove(&id) {
            if guard.default_model.as_deref() == Some(id.as_str()) {
                guard.default_model = None;
            }
            guard.dormant.insert(id, Dormant::from_loaded(&l));
            freed.push(l);
        }
    }
    freed
}

/// Load on a worker thread, naming the model in the log either way.
/// Release resident models when the next one cannot fit beside them.
///
/// Returns the note to show when something had to be released. Nothing is done
/// when there is no dedicated GPU, or when the card has room: this is the
/// safety net for the case the slot rules miss, not a policy of its own.
async fn free_the_card_for(
    state: &AppState,
    keep: &str,
    path: &std::path::Path,
    n_ctx: u32,
) -> Option<String> {
    let hardware = infer_core::hwprofile::probe().ok()?;
    let free_mb = hardware.best_gpu().map(|g| g.vram_free_mb).unwrap_or(0);
    if free_mb == 0 {
        return None;
    }
    let weights_mb = infer_core::ModelFootprint::of(path).weights_mb;
    let kv_mb = infer_core::kv_bytes_per_token(path)
        .unwrap_or(0)
        .saturating_mul(u64::from(n_ctx))
        / (1024 * 1024);
    // Compute buffers, the projector and fragmentation come out of the same pool.
    let need_mb = weights_mb + kv_mb + 1024;
    if free_mb >= need_mb {
        return None;
    }
    let freed = release_all_except(state, keep).await;
    if freed.is_empty() {
        return None;
    }
    let names: Vec<String> = freed.iter().map(|m| m.id.clone()).collect();
    let _ = tokio::task::spawn_blocking(move || drop(freed)).await;
    Some(format!(
        "released {} to make room: about {need_mb} MiB is needed and {free_mb} MiB was free",
        names.join(", ")
    ))
}

/// Wait for a load of `id` that is already running, then report the model it
/// produced.
///
/// Polling rather than a notification: the wait is minutes, the check is set
/// membership, and a missed wake-up would be a request that hangs forever.
/// `None` means the other load ended without leaving the model resident — a
/// failure the caller then gets to retry, with its own error to report.
async fn await_loaded(state: &AppState, id: &str) -> Option<Json<serde_json::Value>> {
    // A load that has not finished in half an hour is not going to: report it
    // to this caller rather than holding the request open indefinitely.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(1800);
    while state.is_loading(id) {
        if tokio::time::Instant::now() >= deadline {
            return None;
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    {
        let guard = state.inner.lock().await;
        if let Some(loaded) = guard.models.get(id) {
            return Some(Json(json!({
                "status": "ok",
                "id": loaded.id,
                "info": loaded.info,
                "notes": ["a load of this model was already running; this is the copy it produced"],
                "fit": serde_json::Value::Null,
            })));
        }
    }
    // A server-mode model lives in `state.server`, not in `models`. Returning
    // None here used to make a Load click during startup spawn a second
    // llama-server beside the first one, and the second died on VRAM.
    let mut server = state.server.lock().await;
    if let Some(p) = server.as_mut() {
        if p.is_alive() && p.model_id == id {
            let entry = server_entry(p);
            return Some(Json(json!({
                "status": "ok",
                "id": id,
                "info": entry["info"],
                "notes": ["a load of this model was already running; this is the copy it produced"],
                "server": entry["server"],
                "fit": serde_json::Value::Null,
            })));
        }
    }
    None
}

async fn spawn_engine(cfg: LoadConfig, log_id: &str) -> Result<infer_core::Engine, InferError> {
    let log_id = log_id.to_string();
    let load_id = log_id.clone();
    match tokio::task::spawn_blocking(move || {
        Engine::load(cfg, |ev| tracing::info!(?load_id, ?ev, "load"))
    })
    .await
    {
        Ok(result) => match result {
            Ok(engine) => Ok(engine),
            Err(e) => {
                // The message is returned to the caller, but a failed load is
                // also the one thing worth having in the log afterwards: the
                // UI only shows a status line, and a native failure leaves no
                // stack behind.
                tracing::error!(%log_id, error = %e, "model load failed");
                Err(e)
            }
        },
        Err(e) => {
            let e = InferError::Backend(format!("load task failed: {e}"));
            tracing::error!(%log_id, error = %e, "model load task failed");
            Err(e)
        }
    }
}

/// What to tell someone whose load just failed.
///
/// llama.cpp reports a failed allocation the same way whatever the cause — the
/// binding surfaces it as `NullResult` — so the useful information has to be
/// gathered here: what is already resident, how much device memory is left, and
/// whether the file is still where it was. A load that fails with the whole
/// picture in one line can be acted on; the same failure without it can only be
/// repeated.
async fn load_failure_context(path: &std::path::Path, state: &AppState) -> String {
    let resident = {
        let guard = state.inner.lock().await;
        guard
            .models
            .values()
            .map(|m| m.id.clone())
            .collect::<Vec<_>>()
    };
    let (gpu_free, ram_free) = match infer_core::hwprofile::probe() {
        Ok(h) => (
            h.best_gpu().map(|g| g.vram_free_mb).unwrap_or(0),
            h.ram_free_mb,
        ),
        Err(_) => (0, 0),
    };

    let mut facts = Vec::new();
    if !resident.is_empty() {
        facts.push(format!(
            "{} model(s) resident: {}",
            resident.len(),
            resident.join(", ")
        ));
    }
    if gpu_free > 0 {
        facts.push(format!("{gpu_free} MiB of video memory free"));
    }
    if ram_free > 0 {
        facts.push(format!("{ram_free} MiB of system memory free"));
    }
    if !path.exists() {
        facts.push(format!("{} is no longer at that path", path.display()));
    }
    if facts.is_empty() {
        return String::new();
    }

    // Twice the file size free means room is not the problem. llama.cpp returns
    // the same null result for "this build does not know the architecture" and
    // for a damaged file, so blaming memory there sends people to the wrong
    // knob — which is exactly what happened to a Qwen4 checkpoint on a 48 GB
    // card.
    let file_mb = std::fs::metadata(path)
        .map(|m| m.len() / (1024 * 1024))
        .unwrap_or(0);
    let headroom = gpu_free.saturating_add(ram_free);
    if file_mb > 0 && headroom > file_mb.saturating_mul(2) {
        return format!(
            " — {}. There is room for it, so this is not a memory failure: the engine \
             rejected the model itself, which is usually an architecture this build does \
             not know, or a damaged file. The daemon log has llama.cpp's reason.",
            facts.join("; ")
        );
    }
    format!(
        " — {}. Offload fewer layers, use a smaller quantisation, or unload a model first.",
        facts.join("; ")
    )
}

/// The local generation model to route to, if one is loaded or remembered.
fn local_llm(guard: &DaemonState) -> Option<String> {
    guard
        .models
        .values()
        .find(|l| l.info.model_class == "llm")
        .map(|l| l.id.clone())
        .or_else(|| {
            guard
                .dormant
                .values()
                .find(|d| d.info.model_class == "llm")
                .map(|d| d.id.clone())
        })
}

/// The first cloud model, as `<provider>/<model>`, if any provider is configured.
fn first_cloud(providers: &[cloud::Provider]) -> Option<String> {
    providers
        .iter()
        .find_map(|p| p.models.first().map(|m| format!("{}/{}", p.id, m)))
}

/// The `auto` alias, when it is enabled. It names a policy rather than a
/// checkpoint, so it is only offered to API clients (`/v1/models`) while on.
fn alias_entries(
    guard: &DaemonState,
    providers: &[cloud::Provider],
    enabled: bool,
) -> Vec<serde_json::Value> {
    if !enabled {
        return Vec::new();
    }
    let local = local_llm(guard).unwrap_or_else(|| "—".to_string());
    let cloud = first_cloud(providers).unwrap_or_else(|| "—".to_string());
    vec![serde_json::json!({
        "id": "auto",
        "object": "model",
        "alias": true,
        "info": { "model_class": "llm" },
        "loaded": true,
        "routes_to": format!("{local} / {cloud}"),
    })]
}

/// Whether a loaded or remembered local model can see images.
fn local_has_vision(guard: &DaemonState, id: &str) -> bool {
    guard
        .models
        .get(id)
        .map(|l| l.info.vision)
        .or_else(|| guard.dormant.get(id).map(|d| d.info.vision))
        .unwrap_or(false)
}

/// Whether a request carries any image, read cheaply from the raw body.
fn body_has_images(body: &serde_json::Value) -> bool {
    body.get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|msgs| {
            msgs.iter().any(|msg| {
                msg.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|parts| {
                        parts.iter().any(|p| {
                            matches!(
                                p.get("type").and_then(|t| t.as_str()),
                                Some("image_url") | Some("input_image")
                            )
                        })
                    })
            })
        })
}

/// Decide which concrete model `auto` means.
///
/// Local-first unless `prefer` is `cloud`, and skips a local model that cannot
/// see an image the request carries.
fn route_alias(
    guard: &DaemonState,
    providers: &[cloud::Provider],
    prefer: &str,
    has_images: bool,
) -> Option<String> {
    let local = local_llm(guard);
    let cloud = first_cloud(providers);
    let local_vision = local
        .as_deref()
        .is_some_and(|id| local_has_vision(guard, id));
    route_choice(prefer, local, cloud, local_vision, has_images)
}

/// The pure decision behind [`route_alias`], split out so it can be tested
/// without a loaded engine.
fn route_choice(
    prefer: &str,
    local: Option<String>,
    cloud: Option<String>,
    local_vision: bool,
    has_images: bool,
) -> Option<String> {
    if prefer == "cloud" && cloud.is_some() {
        return cloud;
    }
    local.filter(|_| !has_images || local_vision).or(cloud)
}

/// What [`expand_alias`] did, so `chat` can fall back the right way.
#[derive(Default, Clone, Copy)]
struct AliasRoute {
    /// The request named `auto` (and it is enabled).
    auto: bool,
    /// `auto` resolved to a local model.
    local: bool,
}

/// Expand the `auto` alias in `body["model"]` to a concrete id.
async fn expand_alias(state: &AppState, body: &mut serde_json::Value) -> ApiResult<AliasRoute> {
    if body.get("model").and_then(serde_json::Value::as_str) != Some("auto") {
        return Ok(AliasRoute::default());
    }
    let (enabled, prefer) = state
        .routing
        .read()
        .map(|r| (r.enabled, r.prefer.clone()))
        .unwrap_or_else(|_| (true, "local".to_string()));
    if !enabled {
        return Err(ApiError::NotFound(
            "auto routing is off; enable it in the app, or name a concrete model".into(),
        ));
    }
    let has_images = body_has_images(body);
    let target = {
        let guard = state.inner.lock().await;
        let providers = state
            .cloud
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        route_alias(&guard, providers.as_slice(), &prefer, has_images)
    };
    match target {
        Some(id) => {
            // A cloud id carries a provider prefix; a local one has no slash.
            let local = !id.contains('/');
            body["model"] = json!(id);
            Ok(AliasRoute { auto: true, local })
        }
        None => Err(ApiError::NotFound(
            "auto: nothing to route to — load a local model or add a cloud provider".into(),
        )),
    }
}

async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let guard = state.inner.lock().await;
    let mut data: Vec<serde_json::Value> = guard
        .models
        .values()
        .map(|l| {
            json!({
                "id": l.id,
                "object": "model",
                "path": l.path,
                "info": l.info,
                "loaded": true,
            })
        })
        .collect();
    // Freed models are still names a client can request (they reload on use).
    data.extend(guard.dormant.values().map(|d| {
        json!({
            "id": d.id,
            "object": "model",
            "path": d.path,
            "info": d.info,
            "loaded": false,
        })
    }));
    // Speech models are callable through `/v1/audio/speech` rather than chat.
    data.extend(guard.tts.values().map(|t| {
        json!({
            "id": t.id,
            "object": "model",
            "path": t.path,
            "info": { "model_class": "tts" },
            "loaded": true,
        })
    }));
    drop(guard);
    // A chat model hosted by llama-server still belongs in the model list.
    {
        let mut server = state.server.lock().await;
        if let Some(p) = server.as_mut() {
            if p.is_alive() {
                let entry = server_entry(p);
                data.push(json!({
                    "id": entry["id"],
                    "object": "model",
                    "path": entry["path"],
                    "info": entry["info"],
                    "loaded": true,
                }));
            } else {
                *server = None;
            }
        }
    }
    // Cloud providers, snapped so the alias list can describe them too.
    let providers: Vec<cloud::Provider> = state.cloud.read().map(|p| p.clone()).unwrap_or_default();
    // The `auto` alias, listed after the concrete names while it is enabled, so
    // an API client can ask for the routing policy by name.
    let enabled = state.routing.read().map(|r| r.enabled).unwrap_or(true);
    let aliases = {
        let guard = state.inner.lock().await;
        alias_entries(&guard, &providers, enabled)
    };
    data.extend(aliases);
    for p in &providers {
        for m in &p.models {
            data.push(json!({
                "id": format!("{}/{}", p.id, m),
                "object": "model",
                "owned_by": p.id,
                "provider": p.name,
                "cloud": true,
            }));
        }
    }
    Json(json!({ "object": "list", "data": data }))
}

/// `POST /admin/providers` — replace the cloud provider set.
///
/// The desktop app owns this list; it reads the keys from the OS credential
/// store and pushes them here over loopback. Keys live only in memory.
async fn set_providers(
    State(state): State<AppState>,
    Json(list): Json<Vec<cloud::ProviderIn>>,
) -> ApiResult<Json<serde_json::Value>> {
    let providers: Vec<cloud::Provider> = list
        .into_iter()
        .filter(|p| !p.id.trim().is_empty() && !p.base_url.trim().is_empty())
        .map(|p| cloud::Provider {
            id: p.id,
            name: if p.name.trim().is_empty() {
                p.base_url.clone()
            } else {
                p.name
            },
            base_url: p.base_url,
            api_key: p.api_key,
            models: p.models,
        })
        .collect();
    let count = providers.len();
    let ids: Vec<String> = providers.iter().map(|p| p.id.clone()).collect();
    *state
        .cloud
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = providers;
    // Ids only — never a key.
    tracing::info!(providers = ?ids, "cloud providers updated");
    Ok(Json(json!({ "status": "ok", "count": count })))
}

/// `GET /admin/providers` — the set, without any key.
async fn list_providers(State(state): State<AppState>) -> Json<serde_json::Value> {
    let providers: Vec<serde_json::Value> = state
        .cloud
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .map(|p| {
            json!({
                "id": p.id,
                "name": p.name,
                "base_url": p.base_url,
                "models": p.models,
                "has_key": !p.api_key.is_empty(),
            })
        })
        .collect();
    Json(json!({ "providers": providers }))
}

#[derive(Deserialize)]
struct RoutingRequest {
    /// Turn the `auto` alias on or off. Omitted leaves it unchanged.
    #[serde(default)]
    enabled: Option<bool>,
    /// `"local"` (default) or `"cloud"`. Omitted leaves it unchanged.
    #[serde(default)]
    prefer: Option<String>,
}

/// `GET /admin/routing` — the `auto` alias's current on/off and preference.
async fn get_routing(State(state): State<AppState>) -> Json<serde_json::Value> {
    let (enabled, prefer) = state
        .routing
        .read()
        .map(|r| (r.enabled, r.prefer.clone()))
        .unwrap_or_else(|_| (true, "local".to_string()));
    Json(json!({ "enabled": enabled, "prefer": prefer }))
}

/// `POST /admin/routing` — set the `auto` alias's policy (partial update).
async fn set_routing(
    State(state): State<AppState>,
    Json(req): Json<RoutingRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    let mut routing = state
        .routing
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(enabled) = req.enabled {
        routing.enabled = enabled;
    }
    if let Some(prefer) = req.prefer.as_deref() {
        // Anything but an explicit "cloud" means local-first: the safe, cheap,
        // private default.
        routing.prefer = if prefer.trim() == "cloud" {
            "cloud"
        } else {
            "local"
        }
        .to_string();
    }
    Ok(Json(json!({
        "status": "ok",
        "enabled": routing.enabled,
        "prefer": routing.prefer,
    })))
}

#[derive(Deserialize)]
struct ProviderTest {
    base_url: String,
    #[serde(default)]
    api_key: String,
}

/// `POST /admin/providers/test` — ask a provider what it serves, before saving.
///
/// Takes an unsaved base URL and key so the UI can populate the model list (and
/// catch a bad key) while the user is still editing.
async fn test_provider(
    State(state): State<AppState>,
    Json(req): Json<ProviderTest>,
) -> ApiResult<Json<serde_json::Value>> {
    let models = cloud::fetch_models(&state.client, &req.base_url, &req.api_key).await?;
    Ok(Json(json!({ "status": "ok", "models": models })))
}

#[derive(Deserialize)]
struct LoadRequest {
    model: String,
    #[serde(default)]
    name: Option<String>,
    /// Refuse the load when the checkpoint measures as not fitting.
    ///
    /// Off by default. The measurement is advisory because being wrong about
    /// memory costs an out-of-memory kill mid-load, while a wrong warning costs
    /// nothing — so this only refuses when the caller explicitly asks it to.
    #[serde(default)]
    strict_fit: Option<bool>,
    /// Reuse the KV state of an already-encoded prefix for this model.
    #[serde(default)]
    prefix_cache: Option<bool>,
    /// How many prompts to remember.
    #[serde(default)]
    prefix_cache_entries: Option<u32>,
    /// Ceiling on remembered state, in MiB.
    #[serde(default)]
    prefix_cache_max_mb: Option<u32>,
    #[serde(default)]
    n_gpu_layers: Option<u32>,
    /// Keep the routed experts of the first N layers in host memory.
    ///
    /// `None` lets the daemon choose: all experts stay on the GPU when the
    /// model fits, and the first 8 layers fall back to the CPU when it does not.
    #[serde(default)]
    n_cpu_moe: Option<u32>,
    /// GPU cache for host-resident experts, in MiB. 0 disables it.
    #[serde(default)]
    moe_cache_mib: Option<u32>,
    #[serde(default)]
    main_gpu: Option<i32>,
    #[serde(default)]
    n_ctx: Option<u32>,
    #[serde(default)]
    n_batch: Option<u32>,
    #[serde(default)]
    n_ubatch: Option<u32>,
    #[serde(default)]
    threads: Option<i32>,
    #[serde(default)]
    threads_batch: Option<i32>,
    #[serde(default)]
    load_mode: Option<LoadMode>,
    #[serde(default)]
    mmap: Option<bool>,
    #[serde(default)]
    use_mlock: Option<bool>,
    #[serde(default)]
    flash_attn: Option<FlashAttn>,
    /// K/V cache precision. `q8_0` is the default; f16 is the fallback for
    /// backends where quantized V is unavailable.
    #[serde(default)]
    cache_type_k: Option<infer_core::KvCacheType>,
    #[serde(default)]
    cache_type_v: Option<infer_core::KvCacheType>,
    #[serde(default)]
    offload_kqv: Option<bool>,
    #[serde(default)]
    rope_freq_base: Option<f32>,
    #[serde(default)]
    rope_freq_scale: Option<f32>,
    #[serde(default)]
    load_mtp: Option<bool>,
    #[serde(default)]
    mtp_n_max: Option<u32>,
    #[serde(default)]
    mmproj: Option<String>,
    #[serde(default)]
    draft_model: Option<String>,
    #[serde(default)]
    draft_n_max: Option<u32>,
    #[serde(default)]
    lora: Option<Vec<String>>,
    #[serde(default)]
    keep_alive_secs: Option<u64>,
    #[serde(default)]
    set_default: Option<bool>,
    /// Default reasoning mode for this model: `false` renders every prompt with
    /// `enable_thinking` off, `true`/omitted leaves it on. A per-model setting
    /// that a request may still override with its own `thinking`.
    #[serde(default)]
    thinking: Option<bool>,
}

fn model_id(req: &LoadRequest) -> String {
    if let Some(name) = req.name.as_ref().filter(|s| !s.trim().is_empty()) {
        return name.trim().to_string();
    }
    let stem = Path::new(&req.model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    // `...-00001-of-00003` is the same model as the shards beside it.
    model_index::split_stem(stem).to_string()
}

/// Drop the MTP flags a request only inherited.
///
/// `cfg` is cloned from the daemon's startup config, which carries
/// `load_mtp`/`mtp_n_max` for the model the daemon came up on. A request that
/// supplies its own draft model is choosing the other way to draft, so those
/// inherited flags must not ride along — the engine refuses MTP and a separate
/// drafter together, and the error would name a conflict this request never
/// asked for. When the request *did* ask for MTP itself, both flags stay and
/// the engine reports the genuine conflict.
fn drop_inherited_mtp(cfg: &mut LoadConfig, asked_mtp: bool) {
    if cfg.draft_model.is_some() && !asked_mtp {
        cfg.load_mtp = false;
        cfg.mtp_n_max = 0;
    }
}

async fn load(
    State(state): State<AppState>,
    Json(mut req): Json<LoadRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // The first line the handler runs. Every field the engine is about to get is
    // logged here: a load that kills the process leaves no other record of what
    // it was asked for, and "which flag was on" is otherwise guesswork.
    tracing::info!(
        model = %req.model,
        n_ctx = ?req.n_ctx,
        n_batch = ?req.n_batch,
        n_ubatch = ?req.n_ubatch,
        n_gpu_layers = ?req.n_gpu_layers,
        flash = ?req.flash_attn,
        kv = ?req.cache_type_k,
        mmproj = ?req.mmproj,
        draft = ?req.draft_model,
        load_mtp = ?req.load_mtp,
        mtp_n_max = ?req.mtp_n_max,
        prefix_cache = ?req.prefix_cache,
        "load requested"
    );
    // A later shard of a split model cannot be loaded on its own: only the first
    // one carries the metadata, and the loader opens the rest itself. Redirect
    // here so the id, the fit measurement and the load all see one checkpoint.
    // llama.cpp's first complaint about a later shard names the wrong problem
    // ("device memory query failed"), which is how a shard mistake turns into a
    // hunt for a hardware problem.
    if let Some(first) = model_index::first_shard(Path::new(&req.model)) {
        req.model = first.display().to_string();
    }
    let id = model_id(&req);
    // A load already running for this checkpoint — a startup model the daemon
    // is bringing up behind its listener, or a second click on the same row —
    // owns the card until it finishes. Waiting for it is the only answer that
    // does not need a second set of weights in video memory: this returns the
    // copy that load produces, once it is up.
    if state.is_loading(&id) {
        if let Some(loaded) = await_loaded(&state, &id).await {
            return Ok(loaded);
        }
    }
    let Some(_load_slot) = state.begin_load(&id) else {
        return Err(ApiError::BadRequest(format!(
            "\"{id}\" is already being loaded; the model appears in the library when that \
             finishes, and loading it a second time would need a second copy on the card"
        )));
    };
    // Two different checkpoints must not come up at once: each sizes itself
    // against the same free memory, and together they do not fit (this is the
    // startup model racing a click on another row). Serialised, the second one
    // sees the first's memory already gone.
    let load_lock = state.load_lock.clone();
    let _one_load_at_a_time = load_lock.lock().await;
    // A running sweep holds this checkpoint's weights on the GPU. Loading the
    // same file again would not contend for a lock — it would contend for
    // VRAM, and lose. Wait for the report instead; it is minutes away.
    if state
        .tunes
        .running_for_path(std::path::Path::new(&req.model))
    {
        return Err(ApiError::BadRequest(format!(
            "a measured-tuning sweep is running against {}; its report will be at GET /admin/tune",
            req.model
        )));
    }
    // The sweep released every other model to get the card to itself, so a
    // load that arrives mid-sweep would hand back the VRAM the sweep just
    // reclaimed and make the remaining candidates measure contention instead
    // of speed. The released models are dormant, not gone: they load again
    // the moment the sweep finishes.
    if let Some(active) = state.tunes.running_model() {
        return Err(ApiError::BadRequest(format!(
            "a measured-tuning sweep is running for \"{active}\" and the GPU stays reserved for \
             it; its report will be at GET /admin/tune, and other models load again once it \
             finishes"
        )));
    }
    let mut cfg;
    {
        let guard = state.inner.lock().await;
        cfg = guard.base_cfg.clone();
    }
    // Reject the sizes before they reach llama.cpp, where they stop being a
    // bad number and start being an allocation. Done before the file check so a
    // request that cannot be honoured does not touch the disk at all.
    // `n_ctx: 0` is not a size, it is "size it to the machine" — let it through
    // and the fit measurement below fills in what actually fits.
    if let Some(v) = req.n_ctx {
        if v > limits::N_CTX {
            return Err(ApiError::BadRequest(format!(
                "n_ctx must be between 0 and {}, got {v}",
                limits::N_CTX
            )));
        }
    }
    for (name, v, max) in [
        ("n_batch", req.n_batch, limits::N_BATCH),
        ("n_ubatch", req.n_ubatch, limits::N_UBATCH),
    ] {
        if let Some(v) = v {
            if v == 0 || v > max {
                return Err(ApiError::BadRequest(format!(
                    "{name} must be between 1 and {max}, got {v}"
                )));
            }
        }
    }
    if let (Some(batch), Some(ubatch)) = (req.n_batch, req.n_ubatch) {
        if ubatch > batch {
            return Err(ApiError::BadRequest(format!(
                "n_ubatch ({ubatch}) must not exceed n_batch ({batch})"
            )));
        }
    }
    for (name, v) in [
        ("threads", req.threads),
        ("threads_batch", req.threads_batch),
    ] {
        if let Some(v) = v {
            if !(0..=limits::THREADS).contains(&v) {
                return Err(ApiError::BadRequest(format!(
                    "{name} must be between 0 and {}, got {v}",
                    limits::THREADS
                )));
            }
        }
    }

    if let Some(v) = req.n_gpu_layers {
        if v > limits::N_GPU_LAYERS {
            return Err(ApiError::BadRequest(format!(
                "n_gpu_layers must be <= {}, got {v}",
                limits::N_GPU_LAYERS
            )));
        }
        cfg.n_gpu_layers = v;
    }
    if let Some(v) = req.n_cpu_moe {
        if v > limits::N_CPU_MOE {
            return Err(ApiError::BadRequest(format!(
                "n_cpu_moe must be <= {}, got {v}",
                limits::N_CPU_MOE
            )));
        }
        cfg.n_cpu_moe = v;
    }
    if let Some(v) = req.moe_cache_mib {
        if v > limits::MOE_CACHE_MIB {
            return Err(ApiError::BadRequest(format!(
                "moe_cache_mib must be <= {}, got {v}",
                limits::MOE_CACHE_MIB
            )));
        }
        cfg.moe_cache_mib = v;
    }
    // Expert placement is a MoE-only knob. A dense checkpoint has no
    // `ffn_*_exps` tensors, so accepting the request would only mislabel it.
    if let Some(v) = req.main_gpu {
        if !(0..=64).contains(&v) {
            return Err(ApiError::BadRequest(format!(
                "main_gpu must be between 0 and 64, got {v}"
            )));
        }
        cfg.main_gpu = v;
    }
    cfg.model_path = req.model.clone().into();
    if !Path::new(&req.model).is_file() {
        return Err(ApiError::NotFound(format!(
            "model file not found: {}",
            req.model
        )));
    }
    // Read the family once, from the header. A speech checkpoint is not a
    // decoder: handing it to the chat engine is what produced the bare 500 the
    // library used to show for Qwen3-TTS.
    let inbound_class = infer_core::model_class_of(Path::new(&req.model));
    let is_moe = inbound_class == "llm" && infer_core::is_moe(Path::new(&req.model));
    // Expert placement is a MoE-only knob. A dense checkpoint has no
    // `ffn_*_exps` tensors, so accepting the request would only mislabel it.
    if !is_moe {
        cfg.n_cpu_moe = 0;
        cfg.moe_cache_mib = 0;
    }
    if let Some(v) = req.n_ctx {
        cfg.n_ctx = v;
    }
    if let Some(v) = req.n_batch {
        cfg.n_batch = v;
    }
    if let Some(v) = req.n_ubatch {
        cfg.n_ubatch = v;
    }
    if let Some(v) = req.threads {
        cfg.n_threads = (v > 0).then_some(v);
    }
    if let Some(v) = req.threads_batch {
        cfg.n_threads_batch = (v > 0).then_some(v);
    }
    if let Some(v) = req.load_mode {
        cfg.load_mode = v;
    }
    if let Some(v) = req.mmap {
        cfg.load_mode = if v { LoadMode::Auto } else { LoadMode::None };
    }
    if let Some(v) = req.use_mlock {
        cfg.use_mlock = v;
    }
    if let Some(v) = req.flash_attn {
        cfg.flash_attn = v;
    }
    if let Some(v) = req.cache_type_k {
        cfg.cache_type_k = v;
    }
    if let Some(v) = req.cache_type_v {
        cfg.cache_type_v = v;
    }
    // Quantized V needs flash attention; without it, the context falls back to
    // f16 rather than failing to load.
    if matches!(cfg.flash_attn, FlashAttn::Off) {
        cfg.cache_type_k = infer_core::KvCacheType::F16;
        cfg.cache_type_v = infer_core::KvCacheType::F16;
    }
    if let Some(v) = req.offload_kqv {
        cfg.offload_kqv = v;
    }
    if let Some(v) = req.rope_freq_base {
        cfg.rope_freq_base = v;
    }
    if let Some(v) = req.rope_freq_scale {
        cfg.rope_freq_scale = v;
    }
    // Whether *this* request asked for MTP, as opposed to inheriting the flag
    // from the daemon's startup config. Read off the request before `cfg` is
    // touched.
    let asked_mtp = req.load_mtp.unwrap_or(false) || req.mtp_n_max.unwrap_or(0) > 0;
    if let Some(v) = req.load_mtp {
        cfg.load_mtp = v;
    }
    if let Some(v) = req.mtp_n_max {
        cfg.mtp_n_max = v;
        // Asking for a budget is asking for drafting, whatever the flag next
        // to it said; leaving `load_mtp` false would load nothing to draft with.
        if v > 0 {
            cfg.load_mtp = true;
        }
    }
    // A load request owns the model it loads. A budget inherited from the
    // daemon's startup config must not follow it: a daemon started with
    // `--mtp-n-max` for a 27B would otherwise ask an ASR or embedding model
    // loaded later to draft, and fail with "needs a chat model (class llm)" —
    // a bare 500 with no hint of which setting caused it.
    let can_draft = inbound_class == "llm" && infer_core::has_mtp(Path::new(&req.model));
    if !asked_mtp || !can_draft {
        cfg.load_mtp = false;
        cfg.mtp_n_max = 0;
    }
    if let Some(v) = req.lora.as_ref() {
        cfg.lora = v
            .iter()
            .map(|p| LoraAdapter {
                path: p.clone().into(),
                scale: 1.0,
            })
            .collect();
    }
    // A speech bundle without its encoder is not a smaller version of itself:
    // it is a text model that invents transcripts, and it looks like one to
    // every rule that keeps speech models out of chat. The caller left the
    // projector out, not the bundle.
    let mut auto_projector: Option<std::path::PathBuf> = None;
    if let Some(v) = req.mmproj.as_ref() {
        if !Path::new(v).exists() {
            return Err(ApiError::NotFound(format!("mmproj not found: {v}")));
        }
        cfg.mmproj = Some(v.clone().into());
    } else if let Some(projector) = infer_core::audio_projector_beside(Path::new(&req.model)) {
        cfg.mmproj = Some(projector.clone());
        auto_projector = Some(projector);
    }
    // A separate checkpoint that drafts for this model — DFlash or EAGLE-3. It
    // is the other half of speculative decoding: `load_mtp` uses heads bundled
    // in the target, this uses a second set of weights trained to predict it.
    if let Some(v) = req.draft_model.as_ref() {
        if !Path::new(v).is_file() {
            return Err(ApiError::NotFound(format!("draft model not found: {v}")));
        }
        cfg.draft_model = Some(v.clone().into());
        if let Some(n) = req.draft_n_max {
            cfg.draft_n_max = n;
        }
        drop_inherited_mtp(&mut cfg, asked_mtp);
    }
    // An explicit `n_ctx` is a chat/model knob. Embedding, rerank, ASR and TTS
    // contexts are chosen from their own class (and kept at a small ceiling);
    // the advanced panel's chat context must not inflate them. `context_class_of`
    // files an LLM paired with an audio-only projector as ASR.
    let ctx_class = infer_core::context_class_of(Path::new(&req.model), cfg.mmproj.as_deref());
    if ctx_class != "llm" {
        cfg.n_ctx = 0;
    }
    // Embedding and rerank run in a pool of contexts sharing one copy of the
    // weights, sized by the same slot setting as the chat server. The pool is
    // used in ordinary mode and beside a hosted chat server alike.
    cfg.n_parallel = state.server_parallel.clamp(1, 32);
    let n_gpu_layers = cfg.n_gpu_layers;
    let load_mtp = cfg.load_mtp;

    // Speech has its own loader, so it is registered here rather than measured,
    // sized and handed to `Engine::load`. The sidecar reads the weights per
    // request; nothing is kept resident in this process.
    if inbound_class == "tts" {
        return register_speech(state, req, cfg, id, n_gpu_layers).await;
    }

    let mut notes: Vec<String> = Vec::new();
    if let Some(projector) = auto_projector {
        notes.push(format!(
            "attached the audio projector beside the checkpoint: {}",
            projector.display()
        ));
    }

    // Prefix reuse is opt-in per load, and off unless asked for. The budget is
    // in MiB because what a remembered prompt costs is its serialised KV state,
    // not its token count.
    if let Some(on) = req.prefix_cache {
        cfg.prefix_cache = on;
    }
    if let Some(n) = req.prefix_cache_entries {
        cfg.prefix_cache_entries = n;
    }
    if let Some(mb) = req.prefix_cache_max_mb {
        cfg.prefix_cache_max_mb = mb;
    }

    // An automatic context (`n_ctx: 0`) is sized from the model's own limit and
    // the device it will run on — see `fit::auto_ctx`. Not from the fitter: that
    // would measure the checkpoint by loading it, which is both the reason a
    // second model could not be held and a second full load on every cold start.
    // The ladder needs nothing measured, and gives the same answer every time.
    if cfg.n_ctx == 0 {
        let hardware = infer_core::hwprofile::probe()
            .map_err(|e| ApiError::Model(format!("could not read this machine's memory: {e}")))?;
        cfg.n_ctx = infer_core::fit::auto_ctx_kv(
            ctx_class,
            infer_core::fit::train_ctx(std::path::Path::new(&req.model)),
            infer_core::fit::ModelFootprint::of(std::path::Path::new(&req.model)),
            &hardware,
            cfg.cache_type_k == infer_core::KvCacheType::Q8_0,
        );
        notes.push(format!(
            "context sized to {} tokens automatically ({} model, {} of video memory)",
            cfg.n_ctx,
            ctx_class,
            hardware
                .gpus
                .iter()
                .map(|g| g.vram_total_mb)
                .max()
                .map(|mb| format!("{} MiB", mb))
                .unwrap_or_else(|| "no dedicated".to_string()),
        ));
        if ctx_class == "llm" && cfg.n_ctx <= infer_core::fit::MIN_CTX {
            notes.push(
                "that is the smallest automatic context: the model and what travels with it take \
                 nearly the whole card, so replies will be cut off mid-sentence once the \
                 conversation fills these tokens. Fewer layers on the GPU (or dropping the \
                 vision projector) buys context back"
                    .into(),
            );
        }
    }
    let n_ctx = cfg.n_ctx;

    // Replacing a resident model of the same id: free the old instance first.
    // Loading the new copy beside it needs both sets of weights on the device,
    // which a model that already fills the card cannot do — llama.cpp fails
    // inside the second load and can take the whole daemon with it. The old
    // configuration is kept as `dormant`, so a request that names the model
    // still reloads it if this attempt fails.
    let replaced = {
        let mut guard = state.inner.lock().await;
        let old = guard.models.remove(&id);
        if let Some(replaced) = &old {
            guard
                .dormant
                .insert(id.clone(), Dormant::from_loaded(replaced));
        }
        old
    };
    if let Some(old) = replaced {
        notes.push(
            "the model was already resident; the previous instance was released before loading \
             the new parameters"
                .into(),
        );
        let _ = tokio::task::spawn_blocking(move || drop(old)).await;
    }

    // Server mode: a chat or vision model is hosted by a llama-server instead
    // of decoding here. Same request and the same response shape, so the UI
    // needs no second path. Embedding, rerank, speech and TTS stay on this
    // daemon's own paths, so they can be loaded beside the hosted chat server.
    if ctx_class == "llm" {
        if let Some(exe) = state.server_exe.clone() {
            // One hosted chat server at a time: free the old child before
            // starting the replacement, or both would try to hold the card.
            let previous = state.server.lock().await.take();
            if let Some(old) = previous {
                if old.model_id != id {
                    notes.push(format!(
                        "stopped the previous hosted chat model: {}",
                        old.model_id
                    ));
                }
                let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            }
            let port = free_port()?;
            let proc = crate::server_mode::ServerProc::spawn(
                &exe,
                &cfg,
                id.clone(),
                port,
                state.server_parallel,
                req.thinking,
            )
            .await
            .map_err(ApiError::Model)?;
            let entry = server_entry(&proc);
            *state.server.lock().await = Some(proc);
            {
                let mut guard = state.inner.lock().await;
                if req.set_default.unwrap_or(false) || guard.default_model.is_none() {
                    guard.default_model = Some(id.clone());
                }
            }
            return Ok(Json(json!({
                "status": "ok",
                "id": id,
                "info": entry["info"],
                "notes": notes,
                // The port and slot count, not the whole model entry: the app reads
                // this to show where the server is listening.
                "server": entry["server"],
            })));
        }
    }

    // Measured before anything is displaced: refusing a load must not cost the
    // caller the model that is already serving. A measurement that fails is
    // advisory too — `fit.rs` documents "never refuses a model on its own" and
    // an `Err` here would contradict that. We log and continue without a
    // report, so a transient backend/probe failure cannot brick loading.
    //
    // Measured only when the measurement is actually consulted — an automatic
    // context has to be sized from it, and `strict_fit` is by definition a
    // request to be told — and only when nothing else is resident. llama.cpp's
    // Fit advice is only consulted when `strict_fit` asks for it, because the
    // fitter answers by loading the checkpoint a second time inside this
    // process. That second load fails while another model is resident — it ends
    // in `invalid vector subscript` from inside llama.cpp and reaches the caller
    // as `model load: NullResult` — so it is refused rather than attempted, with
    // a sentence saying what to do instead.
    let fit: Option<FitReport> = if req.strict_fit.unwrap_or(false) {
        let others_resident = {
            let guard = state.inner.lock().await;
            guard.models.keys().any(|k| k != &id)
        };
        if others_resident {
            return Err(ApiError::BadRequest(
                "strict_fit asks for a measurement, and a measurement loads the checkpoint a \
                 second time in this process — which cannot be done while another model is \
                 resident. Unload the other models, or drop strict_fit and let the load be \
                 tried."
                    .into(),
            ));
        }
        match tokio::task::spawn_blocking({
            let path = cfg.model_path.clone();
            let n_ctx = cfg.n_ctx;
            move || infer_core::fit::fit(&path, n_ctx)
        })
        .await
        {
            Ok(Ok(r)) => Some(r),
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "fit: could not measure; loading without fit advice");
                None
            }
            Err(e) => {
                tracing::warn!(error = %e, "fit task failed; loading without fit advice");
                None
            }
        }
    } else {
        None
    };

    if let Some(fit) = fit.as_ref() {
        if !fit.fits {
            let hint = match (fit.suggested_gpu_layers, fit.suggested_ctx) {
                (Some(layers), Some(ctx)) => {
                    format!(" (llama.cpp suggests {layers} layers, ctx {ctx})")
                }
                (Some(layers), None) => format!(" (llama.cpp suggests {layers} layers)"),
                _ => String::new(),
            };
            if req.strict_fit.unwrap_or(false) {
                return Err(ApiError::BadRequest(format!(
                    "{}{hint}; not loaded because strict_fit was requested",
                    fit.reason
                )));
            }
            notes.push(format!("warning: {}{hint}", fit.reason));
        }
    }

    // Dense models that do not fit: offload only as many layers as the free
    // VRAM can hold. MoE models use the expert fallback below instead, because
    // moving experts keeps attention and KV on the GPU.
    if !is_moe && cfg.n_gpu_layers >= 999 && inbound_class == "llm" {
        if let Ok(hardware) = infer_core::hwprofile::probe() {
            if let Some(gpu) = hardware.best_gpu() {
                let weights_mb = std::fs::metadata(&req.model)
                    .map(|m| m.len() / (1024 * 1024))
                    .unwrap_or(0);
                let kv_mb = infer_core::kv_bytes_per_token(std::path::Path::new(&req.model))
                    .unwrap_or(0)
                    .saturating_mul(u64::from(n_ctx))
                    / (1024 * 1024);
                let need_mb = weights_mb + kv_mb + 1024;
                if gpu.vram_free_mb > 0 && gpu.vram_free_mb + 512 < need_mb {
                    let layers = infer_core::layer_count(std::path::Path::new(&req.model))
                        .unwrap_or(32)
                        .max(1);
                    let budget = gpu.vram_free_mb.saturating_sub(kv_mb + 1024);
                    let per_layer = (weights_mb / u64::from(layers)).max(1);
                    let fit_layers = budget / per_layer;
                    cfg.n_gpu_layers =
                        u32::try_from(fit_layers.min(u64::from(layers))).unwrap_or(0);
                    notes.push(format!(
                        "video memory is short ({} MiB free, about {} MiB needed): {} of {} \
                         layers are offloaded to the GPU, the rest run on the CPU",
                        gpu.vram_free_mb, need_mb, cfg.n_gpu_layers, layers
                    ));
                }
            }
        }
    }

    // MoE fallback: keep every expert on the GPU when the model fits, and move
    // the first 8 layers' experts to the CPU when it does not. Dense models
    // have no expert tensors, so this is skipped for them.
    if req.n_cpu_moe.is_none()
        && cfg.n_cpu_moe == 0
        && cfg.n_gpu_layers > 0
        && inbound_class == "llm"
        && is_moe
    {
        let weights_mb = std::fs::metadata(&req.model)
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0);
        let kv_mb = infer_core::kv_bytes_per_token(Path::new(&req.model))
            .unwrap_or(0)
            .saturating_mul(u64::from(n_ctx))
            / (1024 * 1024);
        // Weights + KV + a rough compute-buffer allowance. A little slack is
        // intentional: the fallback is for a model that would otherwise fail
        // mid-load, not for one that fits with a few hundred MiB to spare.
        let need_mb = weights_mb + kv_mb + 768;
        if let Ok(hardware) = infer_core::hwprofile::probe() {
            if let Some(gpu) = hardware.best_gpu() {
                // The 8-layer fallback covers a model that *just* misses. It
                // cannot make a 94 GB model fit on a 24 GB card plus the free
                // RAM: refusing here is better than thrashing the SSD and
                // failing midway through the load.
                let free_total_mb = gpu.vram_free_mb + hardware.ram_free_mb;
                if free_total_mb + 1024 < weights_mb {
                    return Err(ApiError::BadRequest(format!(
                        "model is {weights_mb} MiB, but only {free_total_mb} MiB of VRAM and RAM \
                         is free; the 8-layer expert fallback cannot cover that. Use a smaller \
                         quantisation, free memory, or load it with a Strata-style SSD expert \
                         cache instead."
                    )));
                }
                if gpu.vram_free_mb > 0 && gpu.vram_free_mb + 256 < need_mb {
                    // Smallest expert offload that closes the gap. Experts are
                    // most of a MoE layer's weights, so a layer's share is a
                    // conservative estimate; rounding up to four layers keeps
                    // the fallback from landing just short and OOMing again.
                    let layers = infer_core::layer_count(std::path::Path::new(&req.model))
                        .unwrap_or(32)
                        .max(1);
                    let deficit = need_mb.saturating_sub(gpu.vram_free_mb);
                    let per_layer = (weights_mb / u64::from(layers)).max(1);
                    let needed = deficit.div_ceil(per_layer).max(1);
                    let rounded = needed.div_ceil(4) * 4;
                    cfg.n_cpu_moe = u32::try_from(rounded.min(u64::from(layers))).unwrap_or(layers);
                    if req.moe_cache_mib.is_none() {
                        cfg.moe_cache_mib = 2048;
                    }
                    notes.push(format!(
                        "video memory is short ({} MiB free, about {} MiB needed): the first {} \
                         layers' experts are kept on the CPU (estimated minimum), with a 2 GiB \
                         GPU expert cache",
                        gpu.vram_free_mb, need_mb, cfg.n_cpu_moe
                    ));
                }
            }
        }
    }

    // CPU experts are the point of the fallback, and llama.cpp's default of
    // four threads leaves most of the host idle. Only fill in an unspecified
    // count; an explicit `threads` from the user still wins.
    if cfg.n_cpu_moe > 0 && cfg.n_threads.is_none() {
        if let Ok(hardware) = infer_core::hwprofile::probe() {
            let threads = i32::try_from(hardware.cpu_cores.max(1)).unwrap_or(i32::MAX);
            cfg.n_threads = Some(threads);
            if cfg.n_threads_batch.is_none() {
                cfg.n_threads_batch = Some(threads);
            }
            notes.push(format!("the CPU expert fallback uses {threads} threads"));
        }
    }

    // Drop any existing model with the same id before loading the new one.
    let old = {
        let mut guard = state.inner.lock().await;
        guard.models.remove(&id)
    };
    let _ = tokio::task::spawn_blocking(move || drop(old)).await;

    let path = cfg.model_path.clone();

    // One model per slot, where a slot is what a caller actually asks for. A
    // second chat model is wanted *instead of* the first, not beside it: two
    // 13 GB models do not share a 24 GB card, and the failure that produces is a
    // null result from deep inside the engine rather than anything the caller
    // can act on. Parked models keep their configuration in `dormant`, so the
    // next request that names one reloads it — the same path the idle reaper
    // uses, and nothing is lost if the load below fails.
    let incoming_slot = model_slot_for(&path, req.mmproj.as_deref().map(Path::new));
    if let Some(slot) = incoming_slot {
        let parked = park_models_in_slot(&state, &id, slot).await;
        if !parked.is_empty() {
            let names: Vec<String> = parked.iter().map(|m| m.id.clone()).collect();
            notes.push(format!(
                "released {} to make room (it reloads automatically when a request names it): {}",
                slot.label(),
                names.join(", ")
            ));
            let _ = tokio::task::spawn_blocking(move || drop(parked)).await;
        }
    }

    // The card, not the slot, is the real limit. A model loaded without its
    // projector and one loaded with it land in *different* slots — chat versus
    // vision — so both stay held: 23 GB beside 31 GB does not fit in 48. And
    // llama.cpp does not fail cleanly there: it fills the device, the first
    // decode (the warmup) aborts, and the process disappears, which the user
    // reads as "the service is not connected". Free whatever else is resident
    // before the attempt, not after it has already killed the daemon.
    if let Some(note) = free_the_card_for(&state, &id, &path, n_ctx).await {
        notes.push(note);
    }

    // Kept so the model can be loaded again if the idle reaper frees it.
    let config = cfg.clone();
    let log_id = id.clone();
    let engine = match spawn_engine(cfg.clone(), &log_id).await {
        Ok(engine) => engine,
        Err(first) => {
            // The slot rule above already released the model this one replaces,
            // so a failure here means the device itself is full. For a model the
            // caller is switching to, that is worth one retry with everything
            // else released — "switch to this model" should not require knowing
            // which other model is in the way. It is *not* worth it for an
            // encoder: those are small, and tearing down a chat model to make
            // room for 600 MB is a worse answer than saying what is missing.
            let may_release_all = matches!(
                incoming_slot,
                Some(ModelSlot::Chat) | Some(ModelSlot::Vision) | Some(ModelSlot::Audio)
            );
            let freed = if may_release_all {
                release_all_except(&state, &id).await
            } else {
                Vec::new()
            };
            if freed.is_empty() {
                let context = load_failure_context(&path, &state).await;
                return Err(ApiError::Model(format!("{first}{context}")));
            }
            let names: Vec<String> = freed.iter().map(|m| m.id.clone()).collect();
            notes.push(format!(
                "released {} and retried: the device was too full to load alongside them",
                names.join(", ")
            ));
            let _ = tokio::task::spawn_blocking(move || drop(freed)).await;
            match spawn_engine(cfg, &log_id).await {
                Ok(engine) => engine,
                Err(second) => {
                    let context = load_failure_context(&path, &state).await;
                    return Err(ApiError::Model(format!("{second}{context}")));
                }
            }
        }
    };

    let info = engine.info().clone();
    // A drafter that would not load is reported rather than failing the load:
    // the model is up and usable, just without speculative decoding.
    if let Some(reason) = &info.draft_error {
        notes.push(reason.clone());
    } else if req.draft_model.is_some() {
        notes.push(
            "a draft model is loaded; turn on speculative decoding per request to have it \
             draft"
                .into(),
        );
    } else if load_mtp {
        notes.push(
            "the model's bundled MTP head is loaded; turn on speculative decoding per \
             request to draft with it"
                .into(),
        );
    }
    let mut guard = state.inner.lock().await;
    if let Some(secs) = req.keep_alive_secs {
        guard.keep_alive = std::time::Duration::from_secs(secs);
    }
    let now = Instant::now();
    // `insert` hands back whatever it displaced. Dropping an `Engine` waits for
    // its worker thread to finish the reply it is decoding, which on this
    // thread would block the async runtime — so a concurrent load of the same
    // id could stall every other request for as long as a generation takes.
    let displaced = guard.models.insert(
        id.clone(),
        Loaded {
            id: id.clone(),
            path,
            engine,
            info: info.clone(),
            config,
            loaded_at: now,
            last_used: now,
            n_gpu_layers,
            n_ctx,
            load_mtp,
            mmproj: req.mmproj.clone(),
            draft_model: req.draft_model.clone(),
            thinking: req.thinking,
            loras: req.lora.clone().unwrap_or_default(),
            in_flight: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            stats: std::sync::Arc::new(std::sync::Mutex::new(RuntimeStats::default())),
        },
    );
    // It is live again, so it is no longer a candidate for reload.
    guard.dormant.remove(&id);
    if guard.default_model.is_none() || req.set_default.unwrap_or(false) {
        guard.default_model = Some(id.clone());
    }
    drop(guard);
    if let Some(old) = displaced {
        let _ = tokio::task::spawn_blocking(move || drop(old)).await;
    }

    Ok(Json(
        json!({ "status": "ok", "id": id, "info": info, "notes": notes, "fit": fit }),
    ))
}

/// Pick the audio projector that belongs to a TTS checkpoint.
///
/// The library passes the projector it paired, so this is only the fallback for
/// a direct API load. A repository ships `bf16` and `Q8_0` projectors side by
/// side; matching the weight quantisation is better than taking whichever name
/// sorts first, and smallest is the next-best guess when the names do not say.
fn auto_mmproj(weights: &Path) -> Option<std::path::PathBuf> {
    let dir = weights.parent()?;
    let mut candidates: Vec<(u64, std::path::PathBuf)> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if !is_gguf || !name.contains("mmproj") {
                return None;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
            Some((size, path))
        })
        .collect();
    candidates.sort();
    let weights_name = weights
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    for quant in ["q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0", "bf16", "f16"] {
        if !weights_name.contains(quant) {
            continue;
        }
        if let Some((_, path)) = candidates.iter().find(|(_, p)| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase().contains(quant))
                .unwrap_or(false)
        }) {
            return Some(path.clone());
        }
    }
    candidates.into_iter().next().map(|(_, path)| path)
}

/// Register a speech checkpoint without loading it into this process.
async fn register_speech(
    state: AppState,
    req: LoadRequest,
    mut cfg: LoadConfig,
    id: String,
    n_gpu_layers: u32,
) -> Result<Json<serde_json::Value>, ApiError> {
    // Speech synthesis has a fixed small context; an explicit chat context
    // (the advanced panel) must not inflate the worker.
    cfg.n_ctx = infer_core::fit::TTS_CTX;
    let weights = cfg.model_path.clone();
    let mut notes: Vec<String> = Vec::new();
    let mmproj = match cfg.mmproj.clone() {
        Some(path) => path,
        None => match auto_mmproj(&weights) {
            Some(path) => {
                notes.push(format!(
                    "paired the audio projector automatically: {}",
                    path.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.display().to_string())
                ));
                path
            }
            None => {
                return Err(ApiError::BadRequest(
                    "speech synthesis needs an audio projector (mmproj) beside the weights; \
                     download the mmproj from the same repository and load the two together"
                        .into(),
                ))
            }
        },
    };
    if !mmproj.is_file() {
        return Err(ApiError::NotFound(format!(
            "mmproj not found: {}",
            mmproj.display()
        )));
    }

    let name = weights
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| id.clone());
    let info = json!({
        "model_path": weights,
        "description": format!("{name} (speech synthesis)"),
        "n_ctx": cfg.n_ctx,
        "n_ctx_train": 0,
        "n_layer": 0,
        "n_vocab": 0,
        "n_params": 0,
        "model_size": std::fs::metadata(&weights).map(|m| m.len()).unwrap_or(0),
        "ftype": serde_json::Value::Null,
        "vision": false,
        "mmproj_path": mmproj,
        "model_class": "tts",
        "n_embd": 0,
        "pooling": "",
        "mtp": false,
    });

    let now = Instant::now();
    let worker_weights = weights.clone();
    let worker_mmproj = mmproj.clone();
    let worker_cfg = cfg.clone();
    let worker_configured = state.tts_worker.is_configured();
    let mut guard = state.inner.lock().await;
    if let Some(secs) = req.keep_alive_secs {
        guard.keep_alive = std::time::Duration::from_secs(secs);
    }
    // One speech model at a time, the same rule the chat slot follows. A TTS
    // checkpoint is a couple of gigabytes, and its resident worker holds the
    // weights until the model is unloaded.
    let replaced: Vec<String> = guard
        .tts
        .keys()
        .filter(|k| k.as_str() != id)
        .cloned()
        .collect();
    for old in &replaced {
        guard.tts.remove(old);
    }
    if !replaced.is_empty() {
        notes.push(format!(
            "replaced the previous speech model: {}",
            replaced.join(", ")
        ));
    }
    guard.tts.insert(
        id.clone(),
        TtsModel {
            id: id.clone(),
            path: weights,
            mmproj,
            config: cfg,
            n_gpu_layers,
            loaded_at: now,
            last_used: now,
        },
    );
    guard.dormant.remove(&id);
    drop(guard);

    if worker_configured {
        match state
            .tts_worker
            .start(id.clone(), worker_weights, worker_mmproj, &worker_cfg)
            .await
        {
            Ok(()) => notes.push(
                "the resident speech worker is loading the model; the first speech request waits \
                 for it to finish"
                    .into(),
            ),
            Err(e) => notes.push(format!(
                "the resident speech worker could not start ({e}); speech will use one llama-tts \
                 process per request"
            )),
        }
    } else {
        notes.push(
            "speech is ready: POST /v1/audio/speech with {\"input\": \"...\", \"language\": \"zh\"}"
                .into(),
        );
    }
    Ok(Json(json!({
        "status": "ok",
        "id": id,
        "info": info,
        "notes": notes,
        "fit": serde_json::Value::Null,
    })))
}

#[derive(Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    input: String,
    /// Reference voice. A path to a wav/mp3; the OpenAI name for this field.
    #[serde(default)]
    voice: Option<String>,
    /// The clearer spelling of the same thing, accepted as well.
    #[serde(default)]
    speaker_file: Option<String>,
    /// `zh`, `en`, … as llama-tts spells them.
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    /// Accepted for OpenAI compatibility. The sidecar does not resample.
    #[serde(default)]
    speed: Option<f32>,
}

/// Resolve a caller-supplied voice path without letting it wander the disk.
fn speech_voice(weights: &Path, voice: Option<&str>) -> ApiResult<Option<std::path::PathBuf>> {
    let Some(voice) = voice.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let direct = Path::new(voice);
    if direct.is_file() {
        return Ok(Some(direct.to_path_buf()));
    }
    if let Some(dir) = weights.parent() {
        let beside = dir.join(voice);
        if beside.is_file() {
            return Ok(Some(beside));
        }
    }
    Err(ApiError::NotFound(format!(
        "voice file not found: {voice} (pass a path to a wav or mp3 speaker reference)"
    )))
}

/// `POST /v1/audio/speech` — OpenAI-compatible speech synthesis.
///
/// The work happens in `llama-tts`, a sidecar that shares this backend's
/// llama.cpp DLLs. The port, the token and the lifecycle stay the daemon's;
/// only the audio generation lives outside the process.
/// `POST /v1/audio/transcriptions` — OpenAI-compatible speech recognition.
///
/// Runs in this process: an ASR bundle is an ordinary llama.cpp text model plus
/// an audio projector, so there is no sidecar to spawn and no second port to
/// expose. Audio is decoded and resampled by libmtmd (WAV, MP3, FLAC), which is
/// why the bytes are forwarded untouched.
async fn transcription(
    State(state): State<AppState>,
    mut form: axum::extract::Multipart,
) -> ApiResult<Response> {
    let mut audio: Option<Vec<u8>> = None;
    let mut requested: Option<String> = None;
    let mut language: Option<String> = None;
    let mut context: Option<String> = None;
    let mut format = String::from("json");

    while let Some(field) = form
        .next_field()
        .await
        .map_err(|e| ApiError::BadRequest(format!("multipart: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                if audio.is_some() {
                    return Err(ApiError::BadRequest(
                        "only one audio file per request".into(),
                    ));
                }
                audio = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|e| ApiError::BadRequest(format!("file: {e}")))?
                        .to_vec(),
                );
            }
            "model" => {
                requested = Some(
                    field
                        .text()
                        .await
                        .map_err(|e| ApiError::BadRequest(format!("model: {e}")))?,
                )
            }
            "language" => {
                let value = field
                    .text()
                    .await
                    .map_err(|e| ApiError::BadRequest(format!("language: {e}")))?;
                language = asr_language(&value);
            }
            "prompt" => {
                context = Some(
                    field
                        .text()
                        .await
                        .map_err(|e| ApiError::BadRequest(format!("prompt: {e}")))?,
                )
            }
            "response_format" => {
                format = field
                    .text()
                    .await
                    .map_err(|e| ApiError::BadRequest(format!("response_format: {e}")))?
                    .trim()
                    .to_ascii_lowercase()
            }
            // Greedy decoding is the right default for a transcript; the field
            // is accepted for client compatibility and deliberately ignored.
            "temperature" | "timestamp_granularities[]" => {
                let _ = field.bytes().await;
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let Some(audio) = audio.filter(|a| !a.is_empty()) else {
        return Err(ApiError::BadRequest(
            "file is required and must not be empty".into(),
        ));
    };
    if !matches!(format.as_str(), "json" | "text" | "verbose_json") {
        return Err(ApiError::BadRequest(format!(
            "response_format {format:?} needs timestamps this model does not produce; use json, text or verbose_json"
        )));
    }

    let (handle, id, _active) = {
        let mut guard = state.inner.lock().await;
        let id = match requested.filter(|m| !m.trim().is_empty()) {
            Some(name) => match guard.models.get(&name) {
                Some(l) if matches!(slot_of(&l.info), ModelSlot::Audio) => name,
                Some(_) => {
                    return Err(ApiError::BadRequest(format!(
                        "{name} is not a speech model; load an ASR bundle (weights plus an audio mmproj)"
                    )))
                }
                None => {
                    return Err(ApiError::NotFound(format!(
                        "{name:?} is not loaded; load an ASR bundle first"
                    )))
                }
            },
            None => guard
                .models
                .iter()
                .find(|(_, l)| matches!(slot_of(&l.info), ModelSlot::Audio))
                .map(|(k, _)| k.clone())
                .ok_or_else(|| {
                    ApiError::NotFound(
                        "no speech model is loaded; load an ASR bundle (weights plus an audio mmproj) first"
                            .into(),
                    )
                })?,
        };
        let handle = guard
            .models
            .get(&id)
            .ok_or(ApiError::NotLoaded)?
            .engine
            .handle();
        // A transcription can run longer than the idle timer; this keeps the
        // reaper from unloading the model underneath it.
        let active = guard.begin(&id).ok_or(ApiError::NotLoaded)?;
        (handle, id, active)
    };

    let opts = infer_core::AsrOptions {
        language,
        context,
        max_tokens: 0,
    };
    let result = tokio::task::spawn_blocking(move || handle.transcribe(audio, opts))
        .await
        .map_err(|e| ApiError::Model(format!("transcription task failed: {e}")))?
        .map_err(|e| ApiError::Model(e.to_string()))?;

    tracing::info!(
        model = %id,
        language = ?result.language,
        inferred = result.stats.generated_tokens,
        "transcribed audio"
    );

    Ok(match format.as_str() {
        "text" => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            result.text,
        )
            .into_response(),
        "verbose_json" => Json(json!({
            "task": "transcribe",
            "language": result.language,
            "text": result.text,
            "segments": [{
                "id": 0,
                "start": 0.0,
                "end": serde_json::Value::Null,
                "text": result.text,
            }],
            "usage": {
                "prompt_tokens": result.stats.prompt_tokens,
                "completion_tokens": result.stats.generated_tokens,
                "total_tokens": result.stats.prompt_tokens + result.stats.generated_tokens,
            },
        }))
        .into_response(),
        _ => Json(json!({ "text": result.text })).into_response(),
    })
}

/// Map OpenAI's `language` values onto the canonical names Qwen3-ASR expects.
///
/// The model is strict about the names (`Chinese`, not `zh`), and OpenAI clients
/// send ISO-639-1. An unknown value is passed through: a model that understands
/// it gets what the caller meant, and one that does not says so.
fn asr_language(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    let canonical = match t.to_ascii_lowercase().as_str() {
        "auto" | "none" => return None,
        "zh" | "chinese" | "cmn" => "Chinese",
        "en" | "english" => "English",
        "yue" | "cantonese" => "Cantonese",
        "ja" | "japanese" => "Japanese",
        "ko" | "korean" => "Korean",
        "de" | "german" => "German",
        "fr" | "french" => "French",
        "es" | "spanish" => "Spanish",
        "pt" | "portuguese" => "Portuguese",
        "ru" | "russian" => "Russian",
        "it" | "italian" => "Italian",
        "ar" | "arabic" => "Arabic",
        "th" | "thai" => "Thai",
        "vi" | "vietnamese" => "Vietnamese",
        "id" | "indonesian" => "Indonesian",
        "tr" | "turkish" => "Turkish",
        "hi" | "hindi" => "Hindi",
        "ms" | "malay" => "Malay",
        "nl" | "dutch" => "Dutch",
        "sv" | "swedish" => "Swedish",
        "da" | "danish" => "Danish",
        "fi" | "finnish" => "Finnish",
        "pl" | "polish" => "Polish",
        "cs" | "czech" => "Czech",
        "fil" | "filipino" => "Filipino",
        "fa" | "persian" => "Persian",
        "el" | "greek" => "Greek",
        "hu" | "hungarian" => "Hungarian",
        "mk" | "macedonian" => "Macedonian",
        "ro" | "romanian" => "Romanian",
        _ => return Some(t.to_string()),
    };
    Some(canonical.to_string())
}

async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> ApiResult<Response> {
    if req.input.trim().is_empty() {
        return Err(ApiError::BadRequest("input must not be empty".into()));
    }
    if let Some(format) = req.response_format.as_deref() {
        if !format.eq_ignore_ascii_case("wav") {
            return Err(ApiError::BadRequest(format!(
                "response_format {format:?} is not supported; this endpoint returns wav"
            )));
        }
    }
    let Some(bin) = state.tts_bin.clone() else {
        return Err(ApiError::Model(
            "speech synthesis needs llama-tts.exe, and this daemon was not told where it is".into(),
        ));
    };
    if !bin.is_file() && !state.tts_worker.is_configured() {
        return Err(ApiError::Model(format!(
            "llama-tts.exe was not found at {} — reinstall the backend, or pass --tts-bin",
            bin.display()
        )));
    }

    let (id, weights, mmproj, n_gpu_layers, cfg) = {
        let mut guard = state.inner.lock().await;
        let Some(id) = guard.resolve_class(req.model.as_deref(), "tts") else {
            return Err(ApiError::NotFound(match req.model.as_deref() {
                Some(name) => format!(
                    "{name:?} is not a loaded speech model; load a TTS model (class tts) first"
                ),
                None => "no speech model is loaded; load a TTS model (class tts) first".into(),
            }));
        };
        let t = guard.tts.get_mut(&id).ok_or(ApiError::NotLoaded)?;
        t.last_used = Instant::now();
        (
            id,
            t.path.clone(),
            t.mmproj.clone(),
            t.n_gpu_layers,
            t.config.clone(),
        )
    };

    let voice = speech_voice(
        &weights,
        req.voice.as_deref().or(req.speaker_file.as_deref()),
    )?;
    let language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .unwrap_or("en");
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out = std::env::temp_dir().join(format!("nexllama-tts-{}-{stamp}.wav", std::process::id()));

    // One synthesis at a time. The resident worker serialises itself too, but
    // this also covers the one-shot fallback and makes the two paths share the
    // same GPU queue.
    let _serial = state.tts_lock.lock().await;
    tracing::info!(%id, lang = language, "speech synthesis started");

    if state.tts_worker.is_configured() {
        // `start` is a no-op when this worker is already loading or ready for
        // this model, and restarts it after a failure. The first request after
        // Load therefore waits for the 70-second cold load; later ones do not.
        state
            .tts_worker
            .start(id.clone(), weights.clone(), mmproj.clone(), &cfg)
            .await
            .map_err(ApiError::Model)?;
        state
            .tts_worker
            .wait_ready(std::time::Duration::from_secs(300))
            .await
            .map_err(ApiError::Model)?;
        state
            .tts_worker
            .speak(&req.input, language, voice.as_deref(), &out, 512)
            .await
            .map_err(ApiError::Model)?;
    } else {
        let mut cmd = tokio::process::Command::new(&bin);
        cmd.arg("-m")
            .arg(&weights)
            .arg("-mm")
            .arg(&mmproj)
            .arg("-p")
            .arg(&req.input)
            .arg("--tts-lang")
            .arg(language)
            .arg("-o")
            .arg(&out)
            .arg("-ngl")
            .arg(n_gpu_layers.to_string())
            .arg("-c")
            .arg(infer_core::fit::TTS_CTX.to_string())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Some(path) = &voice {
            cmd.arg("--tts-speaker-file").arg(path);
        }
        if let Some(speed) = req.speed.filter(|s| *s > 0.0) {
            // llama-tts has no speed flag; documenting the accepted value here
            // keeps the API honest rather than silently changing the waveform.
            let _ = speed;
        }
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let output = tokio::time::timeout(std::time::Duration::from_secs(900), cmd.output())
            .await
            .map_err(|_| ApiError::Model("llama-tts timed out after 900 seconds".into()))?
            .map_err(|e| {
                ApiError::Model(format!(
                    "could not start llama-tts at {}: {e}",
                    bin.display()
                ))
            })?;
        if !output.status.success() {
            let _ = tokio::fs::remove_file(&out).await;
            let stderr = String::from_utf8_lossy(&output.stderr);
            let tail: String = stderr
                .chars()
                .rev()
                .take(2000)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let detail = if tail.trim().is_empty() {
                String::from_utf8_lossy(&output.stdout).to_string()
            } else {
                tail
            };
            return Err(ApiError::Model(format!(
                "llama-tts failed ({}): {detail}",
                output.status
            )));
        }
    }
    let bytes = tokio::fs::read(&out)
        .await
        .map_err(|e| ApiError::Model(format!("speech produced no audio: {e}")))?;
    let _ = tokio::fs::remove_file(&out).await;
    if bytes.is_empty() {
        return Err(ApiError::Model(
            "speech finished without producing any audio".into(),
        ));
    }
    tracing::info!(%id, bytes = bytes.len(), "speech synthesis finished");

    let mut response = Response::new(axum::body::Body::from(bytes));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    response.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("inline; filename=\"speech.wav\""),
    );
    Ok(response)
}

#[derive(Deserialize, Default)]
struct UnloadRequest {
    #[serde(default)]
    model: Option<String>,
}

async fn unload(
    State(state): State<AppState>,
    body: Option<Json<UnloadRequest>>,
) -> Json<serde_json::Value> {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let (removed, forgotten, speech): (Vec<Loaded>, Vec<String>, Vec<TtsModel>) = {
        let mut guard = state.inner.lock().await;
        match req.model.as_deref() {
            Some(id) => {
                let resident = guard.models.remove(id).into_iter().collect();
                let speech = guard.tts.remove(id).into_iter().collect();
                if guard.default_model.as_deref() == Some(id) {
                    guard.default_model = None;
                }
                // Unloading is the user saying "I am done with this model", so
                // it also forgets the parked copy. Keeping it would leave the
                // model in `/v1/models` and would let a later request reload it,
                // which is the opposite of what unloading means.
                let forgotten: Vec<String> = guard
                    .dormant
                    .remove(id)
                    .into_iter()
                    .map(|_| id.to_string())
                    .collect();
                (resident, forgotten, speech)
            }
            None => {
                let all: Vec<Loaded> = guard.models.drain().map(|(_, l)| l).collect();
                let speech: Vec<TtsModel> = guard.tts.drain().map(|(_, t)| t).collect();
                let forgotten: Vec<String> = guard.dormant.drain().map(|(id, _)| id).collect();
                guard.default_model = None;
                (all, forgotten, speech)
            }
        }
    };
    let n = removed.len() + forgotten.len() + speech.len();
    // A hosted llama-server answers the same unload: naming it (or asking for
    // everything) stops the child, which is what frees the card.
    let stopped_server = {
        let mut server = state.server.lock().await;
        let matches = match server.as_ref() {
            Some(p) => req.model.as_deref().is_none_or(|id| id == p.model_id),
            None => false,
        };
        if matches {
            *server = None;
            true
        } else {
            false
        }
    };
    let n = n + usize::from(stopped_server);
    // The worker owns the TTS weights; killing it is what frees that VRAM.
    if !speech.is_empty() {
        state.tts_worker.stop().await;
    }
    let _ = tokio::task::spawn_blocking(move || drop(removed)).await;
    Json(json!({ "status": "ok", "unloaded": n }))
}

/// Start a measured-tuning sweep.
///
/// Every resident model is unloaded first, not just the one being tuned: the
/// sweep loads the checkpoint itself, and anything else still holding VRAM —
/// the speech model left over from dictation, an embedding model, a TTS
/// worker — would shrink the room the candidates get and turn the report into
/// a measurement of contention. Holding the tuned checkpoint twice on one GPU
/// is how OOM happens. The dormant entries survive, so confirming a winner
/// afterwards is an ordinary load, and a request that arrives after the sweep
/// reloads from them too.
#[derive(Deserialize)]
struct TuneRequest {
    /// The resident model id to tune.
    model: String,
    /// Only `"quick"` exists so far. The field is read so a client asking for
    /// a `"detailed"` sweep gets a named refusal instead of a silent fallback.
    depth: Option<String>,
}

async fn tune_start(
    State(state): State<AppState>,
    Json(req): Json<TuneRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let depth = req.depth.as_deref().unwrap_or("quick");
    if depth != "quick" && depth != "deep" {
        return Err(ApiError::BadRequest(format!(
            "tune depth \"{depth}\" is not implemented; use \"quick\" or \"deep\""
        )));
    }
    let (base, caps, released, released_weights) = {
        let mut guard = state.inner.lock().await;
        if let Some(active) = state.tunes.running_model() {
            return Err(ApiError::BadRequest(format!(
                "a tuning sweep is already running for \"{active}\"; one sweep at a time, \
                 because each one measures the GPU on its own"
            )));
        }
        let loaded = guard.models.get(&req.model).ok_or(ApiError::NotLoaded)?;
        if loaded.info.model_class != "llm" {
            return Err(ApiError::BadRequest(format!(
                "model \"{}\" cannot be tuned for chat speed; only a chat model has a decode loop",
                req.model
            )));
        }
        // A speech bundle is an LLM by class, but the sweep would strip its
        // audio encoder (`base.mmproj = None`) and then measure text decoding
        // against a text prompt — numbers that describe nothing the model is
        // used for. Its cost is the encoder, and that needs its own protocol.
        if loaded.info.audio && !loaded.info.vision {
            return Err(ApiError::BadRequest(
                "speech-recognition models are not tuned by the chat-speed sweep; that sweep \
                 measures a text decode loop, and this model's work is audio encoding. A \
                 transcription benchmark (seconds of audio per second, first-text latency) is \
                 the measurement that applies."
                    .into(),
            ));
        }
        let mut base = loaded.config.clone();
        base.n_ctx = loaded.n_ctx;
        base.n_gpu_layers = loaded.n_gpu_layers;
        // The sweep only needs the chat model; an image projector would hold
        // memory without contributing to a text decode measurement.
        base.mmproj = None;
        let draft_model = loaded.draft_model.clone();
        let draft_label = draft_model
            .as_deref()
            .map(|p| {
                let n = p.to_ascii_lowercase();
                if n.contains("dflash") {
                    "DFlash2"
                } else if n.contains("eagle") {
                    "EAGLE-3"
                } else if n.contains("mtp") || n.contains("nextn") {
                    "MTP-file"
                } else {
                    "draft"
                }
            })
            .unwrap_or("draft")
            .to_string();
        let caps = infer_core::tune::TuneCapabilities {
            n_ctx: loaded.n_ctx,
            has_mtp: loaded.info.mtp,
            draft_model,
            draft_label,
            // Stage one measures with the cache width the model is already
            // using, so a drafter comparison is not secretly a cache
            // comparison; the cross stage tests the other width explicitly.
            // Flash attention off cannot carry a quantized V cache, so the
            // engine runs f16 there whatever the setting says — the report has
            // to name what was measured.
            kv: if loaded.config.flash_attn == infer_core::engine::FlashAttn::Off {
                infer_core::engine::KvCacheType::F16
            } else {
                loaded.config.cache_type_k
            },
        };
        // Free the GPU before the sweep claims it: everything, not only the
        // model under test. Each released model is parked in `dormant` first —
        // a successful load takes an id *out* of `dormant`, so dropping the
        // weights alone would forget the model instead of parking it, and the
        // next request would have nothing to reload from.
        let mut released: Vec<String> = Vec::new();
        let mut resident: Vec<Loaded> = Vec::new();
        if let Some(loaded) = guard.models.remove(&req.model) {
            guard
                .dormant
                .insert(loaded.id.clone(), Dormant::from_loaded(&loaded));
            resident.push(loaded);
        }
        let drained: Vec<(String, Loaded)> = guard.models.drain().collect();
        for (id, loaded) in drained {
            guard
                .dormant
                .insert(id.clone(), Dormant::from_loaded(&loaded));
            released.push(id);
            resident.push(loaded);
        }
        // The TTS worker owns its weights, so it is stopped (below) rather
        // than dropped; its parked entry stays dormant like the others.
        let speech: Vec<(String, TtsModel)> = guard.tts.drain().collect();
        released.extend(speech.iter().map(|(id, _)| id.clone()));
        if guard.default_model.as_deref() == Some(req.model.as_str()) {
            guard.default_model = None;
        }
        let speech: Vec<TtsModel> = speech.into_iter().map(|(_, t)| t).collect();
        (base, caps, released, (resident, speech))
    };
    let (resident, speech) = released_weights;
    if !speech.is_empty() {
        state.tts_worker.stop().await;
    }
    // Freeing weights is real work, so it stays off the async context, same
    // as in `unload`.
    let _ = tokio::task::spawn_blocking(move || drop(resident)).await;
    let plan = infer_core::tune::quick_plan(&caps);
    let planned = plan.len();
    let job = state.tunes.start(req.model.clone(), base, plan, depth);
    Ok(Json(json!({
        "id": job.id,
        "model": req.model,
        "depth": depth,
        "planned": planned,
        "released": released,
        "report": format!("GET /admin/tune/{}", job.id),
        "cancel": format!("POST /admin/tune/{}/cancel", job.id),
    })))
}

async fn tune_list(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({
        "jobs": state.tunes.list().iter().map(|j| j.to_json()).collect::<Vec<_>>()
    }))
}

async fn tune_status(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state
        .tunes
        .get(&id)
        .map(|j| Json(j.to_json()))
        .ok_or_else(|| ApiError::NotFound(format!("no tuning job \"{id}\"")))
}

async fn tune_cancel(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let job = state
        .tunes
        .get(&id)
        .ok_or_else(|| ApiError::NotFound(format!("no tuning job \"{id}\"")))?;
    // Idempotent: cancelling twice sets the same flag. The sweep finishes its
    // current candidate, then stops and reports what it measured — a partial
    // report is still a report.
    job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(Json(job.to_json()))
}

/// One message, with `content` either plain text or OpenAI-style parts.
///
/// ```json
/// {"role": "user", "content": "hi"}
/// {"role": "user", "content": [
///     {"type": "text", "text": "what is this?"},
///     {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
/// ]}
/// ```
#[derive(Deserialize)]
struct InMsg {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
struct InPart {
    #[serde(rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<InImage>,
}

#[derive(Deserialize)]
struct InImage {
    #[serde(default)]
    url: Option<String>,
}

/// Decode one `image_url` payload into raw bytes.
///
/// `data:` URLs are the only form accepted. An `http(s)` URL would turn every
/// request into an SSRF primitive against whatever the host can reach, and a bare
/// path would let a caller name files on this machine.
fn decode_image_url(url: &str) -> std::result::Result<Vec<u8>, String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| "image_url.url must be a data: URL".to_string())?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data: URL".to_string())?;
    if !meta.ends_with(";base64") {
        return Err("only base64 data: URLs are supported".into());
    }
    base64_decode(payload).ok_or_else(|| "image data is not valid base64".to_string())
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    fn sextet(b: u8) -> Option<u8> {
        Some(match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }

    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        // Data URLs in the wild arrive line-wrapped, so whitespace is skipped
        // rather than treated as corruption.
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let v = sextet(b)? as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<InMsg>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<i32>,
    #[serde(default)]
    repeat_freq: Option<f32>,
    #[serde(default)]
    repeat_present: Option<f32>,
    #[serde(default)]
    seed: Option<u32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    speculative: Option<bool>,
    #[serde(default)]
    ngram_n: Option<u16>,
    #[serde(default)]
    ngram_m: Option<u16>,
    /// Whether a reasoning model should think before answering. Omitted keeps
    /// the model's own default.
    #[serde(default)]
    thinking: Option<bool>,
    /// OpenAI `tools` array. Handed to the chat template so the model knows the
    /// tools exist and formats calls the way the template expects.
    #[serde(default)]
    tools: Option<serde_json::Value>,
    /// OpenAI `tool_choice` (`"auto"`, `"required"` or `"none"`).
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    /// OpenAI `response_format`: `text` (default), `json_object`, or
    /// `json_schema` with the schema under `json_schema.schema`. A constrained
    /// reply is enforced by a grammar, so the model cannot drift out of shape.
    #[serde(default)]
    response_format: Option<serde_json::Value>,
}

impl ChatRequest {
    fn sampler(&self) -> SamplerParams {
        let mut s = SamplerParams::default();
        if let Some(v) = self.temperature {
            s.temperature = v;
        }
        if let Some(v) = self.top_p {
            s.top_p = v;
        }
        if let Some(v) = self.top_k {
            s.top_k = v;
        }
        if let Some(v) = self.min_p {
            s.min_p = v;
        }
        if let Some(v) = self.repeat_penalty {
            s.repeat_penalty = v;
        }
        if let Some(v) = self.repeat_last_n {
            s.repeat_last_n = v;
        }
        if let Some(v) = self.repeat_freq {
            s.repeat_freq = v;
        }
        if let Some(v) = self.repeat_present {
            s.repeat_present = v;
        }
        if let Some(v) = self.seed {
            s.seed = v;
        }
        if let Some(v) = self.max_tokens {
            s.max_tokens = v;
        }
        if let Some(v) = self.speculative {
            s.speculative = v;
        }
        if let Some(v) = self.ngram_n {
            s.ngram_n = v;
        }
        if let Some(v) = self.ngram_m {
            s.ngram_m = v;
        }
        if let Some(v) = self.thinking {
            s.thinking = Some(v);
        }
        if let Some(tools) = &self.tools {
            if tools.as_array().is_some_and(|a| !a.is_empty()) {
                s.tools_json = Some(tools.to_string());
            }
        }
        // Only the string forms reach the parser; a named-function object is
        // left to the model's own judgement (the template still sees the tools).
        if let Some(serde_json::Value::String(choice)) = &self.tool_choice {
            s.tool_choice = Some(choice.clone());
        }
        if let Some(p) = self.parallel_tool_calls {
            s.parallel_tool_calls = p;
        }
        if let Some(rf) = &self.response_format {
            s.response_format_json = Some(rf.to_string());
        }
        s
    }

    /// Flatten the request into engine messages, pulling out any attached images.
    fn chat_msgs(&self) -> ApiResult<Vec<ChatMsg>> {
        self.messages
            .iter()
            .map(|m| {
                let (text, images) = flatten_content(&m.content)?;
                let mut msg = ChatMsg::new(m.role.clone(), text).with_images(images);
                if let Some(calls) = &m.tool_calls {
                    msg = msg.with_tool_calls(calls.clone());
                }
                if let Some(id) = &m.tool_call_id {
                    msg = msg.with_tool_call_id(id.clone());
                }
                Ok(msg)
            })
            .collect()
    }
}

/// Split a message's `content` into its text and its images.
fn flatten_content(content: &serde_json::Value) -> ApiResult<(String, Vec<Vec<u8>>)> {
    match content {
        serde_json::Value::String(s) => Ok((s.clone(), Vec::new())),
        serde_json::Value::Null => Ok((String::new(), Vec::new())),
        serde_json::Value::Array(raw) => {
            let parts: Vec<InPart> = serde_json::from_value(serde_json::Value::Array(raw.clone()))
                .map_err(|e| ApiError::NotFound(format!("malformed content parts: {e}")))?;
            let mut text = String::new();
            let mut images = Vec::new();
            for part in parts {
                match part.kind.as_deref() {
                    Some("text") => text.push_str(part.text.as_deref().unwrap_or_default()),
                    Some("image_url") | Some("input_image") => {
                        let url = part
                            .image_url
                            .as_ref()
                            .and_then(|i| i.url.as_deref())
                            .ok_or_else(|| {
                                ApiError::NotFound("image_url part has no url".into())
                            })?;
                        images.push(decode_image_url(url).map_err(ApiError::NotFound)?);
                    }
                    Some(other) => {
                        return Err(ApiError::NotFound(format!(
                            "unsupported content part type: {other}"
                        )));
                    }
                    // Tolerate a bare {"text": …} or {"image_url": …} part.
                    None => {
                        if let Some(t) = part.text.as_deref() {
                            text.push_str(t);
                        } else if let Some(url) =
                            part.image_url.as_ref().and_then(|i| i.url.as_deref())
                        {
                            images.push(decode_image_url(url).map_err(ApiError::NotFound)?);
                        }
                    }
                }
            }
            Ok((text, images))
        }
        _ => Err(ApiError::NotFound(
            "content must be a string or an array of parts".into(),
        )),
    }
}

#[derive(Deserialize)]
struct EmbedRequest {
    /// A single string or a list of them, as OpenAI's API accepts.
    input: serde_json::Value,
    #[serde(default)]
    model: Option<String>,
}

/// Resolve a model for generation, refusing anything that cannot generate.
/// Load a model back if the idle reaper freed it.
///
/// Returns immediately when the model is already loaded, or when the id is
/// unknown — the caller's own checks decide what an unknown id means. The first
/// request after a model was freed therefore blocks for its load, which is the
/// price of freeing VRAM while idle.
async fn ensure_ready(state: &AppState, id: &str) -> ApiResult<()> {
    let dormant = {
        let guard = state.inner.lock().await;
        if guard.models.contains_key(id) {
            return Ok(());
        }
        guard.dormant.get(id).cloned()
    };
    let Some(d) = dormant else {
        return Ok(());
    };

    tracing::info!(%id, "reloading a model freed while idle");
    // One model per slot applies here too: naming a released model is a request
    // to switch to it, and the device has no room to hold both.
    let parked = park_models_in_slot(state, id, slot_of(&d.info)).await;
    if !parked.is_empty() {
        let _ = tokio::task::spawn_blocking(move || drop(parked)).await;
    }
    let cfg = d.config.clone();
    let engine = tokio::task::spawn_blocking(move || Engine::load(cfg, |_| {}))
        .await
        .map_err(|e| ApiError::Model(format!("reload task failed: {e}")))?
        .map_err(|e| ApiError::Model(e.to_string()))?;
    let info = engine.info().clone();
    let now = Instant::now();

    let mut guard = state.inner.lock().await;
    // A racing request may have loaded it already; keep the live one.
    if guard.models.contains_key(id) {
        return Ok(());
    }
    guard.dormant.remove(id);
    guard.models.insert(
        id.to_string(),
        Loaded {
            id: id.to_string(),
            path: d.path,
            engine,
            info,
            config: d.config,
            loaded_at: now,
            last_used: now,
            n_gpu_layers: d.n_gpu_layers,
            n_ctx: d.n_ctx,
            load_mtp: d.load_mtp,
            mmproj: d.mmproj,
            draft_model: d.draft_model,
            thinking: d.thinking,
            loras: d.loras,
            in_flight: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            stats: std::sync::Arc::new(std::sync::Mutex::new(RuntimeStats::default())),
        },
    );
    Ok(())
}

async fn chat_engine(
    state: &AppState,
    requested: Option<&str>,
) -> ApiResult<(EngineHandle, String, InFlight, Option<bool>)> {
    let id = {
        let guard = state.inner.lock().await;
        require_model(&guard, requested, "llm")?
    };
    // Reject a model that is the wrong kind *before* loading it. Naming an
    // embedding model in a chat request should not pull it onto the card just
    // to be refused afterwards.
    {
        let guard = state.inner.lock().await;
        let info = guard
            .models
            .get(&id)
            .map(|l| &l.info)
            .or_else(|| guard.dormant.get(&id).map(|d| &d.info));
        if let Some(info) = info {
            // A speech-recognition bundle is an LLM, but its only useful input
            // is audio. Text chat through it produces invented transcripts, so
            // point the caller at the endpoint that does the job.
            if matches!(slot_of(info), ModelSlot::Audio) {
                return Err(ApiError::BadRequest(format!(
                    "{id} is a speech model; POST audio to /v1/audio/transcriptions instead"
                )));
            }
            if info.model_class != "llm" {
                return Err(ApiError::NotFound(format!(
                    "{id} is not a chat model (class {}) — it cannot generate text; load a chat \
                     model (class llm)",
                    info.model_class
                )));
            }
        }
    }
    ensure_ready(state, &id).await?;

    let mut guard = state.inner.lock().await;
    // The kind was checked before the model was loaded; this is the check that
    // the loaded instance agrees with it.
    let class = guard
        .models
        .get(&id)
        .map(|l| l.info.model_class.clone())
        .unwrap_or_default();
    if class != "llm" {
        return Err(ApiError::NotFound(format!(
            "{id} is not a chat model (class {class}) — it cannot generate text; load a chat model (class llm)",
        )));
    }
    let (engine, thinking) = {
        let loaded = guard.models.get(&id).ok_or(ApiError::NotLoaded)?;
        (loaded.engine.handle(), loaded.thinking)
    };
    let active = guard.begin(&id).ok_or(ApiError::NotLoaded)?;
    Ok((engine, id, active, thinking))
}

/// `YYYY-MM-DDThh:mm:ssZ` from the system clock.
///
/// Ollama stamps every streamed line, and clients parse it, so a real timestamp
/// is worth the twenty lines. Days-from-civil is Howard Hinnant's algorithm.
fn rfc3339_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// One NDJSON line per event, which is how Ollama streams.
fn ndjson(value: serde_json::Value) -> Result<axum::body::Bytes, Infallible> {
    let mut line = value.to_string();
    line.push('\n');
    Ok(axum::body::Bytes::from(line))
}

/// Two decimal places.
///
/// These are smoothed figures shown to a person, not measurements to act on:
/// the third decimal is noise, and printing it invites reading meaning into it.
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Map Ollama's `options` onto the sampler knobs we have.
fn sampler_from_options(
    base: &SamplerParams,
    options: Option<&serde_json::Value>,
) -> SamplerParams {
    let mut p = base.clone();
    let Some(o) = options else { return p };
    let num = |key: &str| {
        o.get(key)
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
    };
    if let Some(v) = num("temperature") {
        p.temperature = v;
    }
    if let Some(v) = num("top_k") {
        p.top_k = v as i32;
    }
    if let Some(v) = num("top_p") {
        p.top_p = v;
    }
    if let Some(v) = num("min_p") {
        p.min_p = v;
    }
    if let Some(v) = num("repeat_penalty") {
        p.repeat_penalty = v;
    }
    if let Some(v) = num("repeat_last_n") {
        p.repeat_last_n = v as i32;
    }
    // Ollama's limit on generated tokens.
    if let Some(v) = num("num_predict").map(|v| v as i64) {
        if v > 0 {
            p.max_tokens = v as usize;
        }
    }
    if let Some(v) = o.get("seed").and_then(serde_json::Value::as_u64) {
        p.seed = v as u32;
    }
    p
}

#[derive(Deserialize)]
struct OllamaMessage {
    role: String,
    #[serde(default)]
    content: String,
}

#[derive(Deserialize)]
struct OllamaChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<OllamaMessage>,
    #[serde(default = "default_true")]
    stream: bool,
    #[serde(default)]
    options: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct OllamaGenerateRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default = "default_true")]
    stream: bool,
    #[serde(default)]
    options: Option<serde_json::Value>,
}

fn default_true() -> bool {
    true
}

/// `POST /api/chat` — Ollama's chat route.
async fn ollama_chat(
    State(state): State<AppState>,
    Json(req): Json<OllamaChatRequest>,
) -> Result<Response, ApiError> {
    let (handle, model_id, active, thinking) = chat_engine(&state, req.model.as_deref()).await?;
    let msgs: Vec<ChatMsg> = req
        .messages
        .iter()
        .map(|m| ChatMsg::new(m.role.clone(), m.content.clone()))
        .collect();
    let mut params = sampler_from_options(&SamplerParams::default(), req.options.as_ref());
    // Ollama has no thinking option, so the model's own default always applies.
    params.thinking = thinking;
    // Taken before `model_id` is handed to the stream, which owns it from there.
    let perf = state.runtime_stats(&model_id).await;
    Ok(ollama_stream(
        handle, model_id, active, msgs, params, req.stream, true, perf,
    )
    .await)
}

/// `POST /api/generate` — Ollama's single-prompt route.
///
/// Ollama keeps it distinct from chat, so this wraps the prompt as one user turn
/// rather than routing it to `/api/chat`.
async fn ollama_generate(
    State(state): State<AppState>,
    Json(req): Json<OllamaGenerateRequest>,
) -> Result<Response, ApiError> {
    let (handle, model_id, active, thinking) = chat_engine(&state, req.model.as_deref()).await?;
    let mut msgs = Vec::new();
    if let Some(system) = req.system.filter(|s| !s.trim().is_empty()) {
        msgs.push(ChatMsg::new("system", system));
    }
    msgs.push(ChatMsg::new("user", req.prompt.clone()));
    let mut params = sampler_from_options(&SamplerParams::default(), req.options.as_ref());
    // Ollama has no thinking option, so the model's own default always applies.
    params.thinking = thinking;
    let perf = state.runtime_stats(&model_id).await;
    Ok(ollama_stream(
        handle, model_id, active, msgs, params, req.stream, false, perf,
    )
    .await)
}

/// Build one Ollama reply object. A present `stats` marks the final line.
fn ollama_reply(
    model_id: &str,
    chat: bool,
    content: &str,
    stats: Option<&infer_core::GenStats>,
) -> serde_json::Value {
    let mut v = json!({
        "model": model_id,
        "created_at": rfc3339_now(),
        "done": stats.is_some(),
    });
    if chat {
        v["message"] = json!({ "role": "assistant", "content": content });
    } else {
        v["response"] = json!(content);
    }
    if let Some(s) = stats {
        v["done_reason"] = json!("stop");
        v["prompt_eval_count"] = json!(s.prompt_tokens);
        v["eval_count"] = json!(s.generated_tokens);
    }
    v
}

/// Shared body for the two Ollama generation routes.
///
/// `chat` picks the message-shaped reply; otherwise the reply carries `response`,
/// which is what `/api/generate` clients read. Streaming here is newline-delimited
/// JSON rather than SSE — the one place Ollama and OpenAI genuinely differ.
#[allow(clippy::too_many_arguments)]
async fn ollama_stream(
    handle: EngineHandle,
    model_id: String,
    active: InFlight,
    msgs: Vec<ChatMsg>,
    params: SamplerParams,
    stream: bool,
    chat: bool,
    perf: Option<Arc<std::sync::Mutex<RuntimeStats>>>,
) -> Response {
    if !stream {
        let generated = tokio::task::spawn_blocking(move || {
            // Held until the reply is finished: the idle timer cannot be
            // allowed to unload this model while it is still generating.
            let _active = active;
            let mut out = String::new();
            let stats = handle.generate(&msgs, &params, |t| {
                out.push_str(t);
                true
            })?;
            Ok::<_, InferError>((out, stats))
        })
        .await;

        return match generated {
            Ok(Ok((content, stats))) => {
                record_stats(perf.as_ref(), &stats);
                Json(ollama_reply(&model_id, chat, &content, Some(&stats))).into_response()
            }
            Ok(Err(e)) => api_error(&e),
            Err(e) => api_error(&InferError::Decode(e.to_string())),
        };
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, Infallible>>(64);
    tokio::task::spawn_blocking(move || {
        // Held for as long as the stream runs, which outlives this handler by
        // however long the reply takes.
        let _active = active;
        let stream_tx = tx.clone();
        let result = handle.generate(&msgs, &params, |t| {
            // Returning `false` stops the generation. The send fails exactly
            // when the reader is gone, which is the moment carrying on would
            // cost the model's worker thread the rest of `max_tokens` for
            // nothing.
            stream_tx
                .blocking_send(ndjson(ollama_reply(&model_id, chat, t, None)))
                .is_ok()
        });
        // A reader that hung up is how a stream normally ends, not a failure.
        if matches!(result, Err(InferError::ClientGone | InferError::Cancelled)) {
            return;
        }
        let final_line = match result {
            Ok(stats) => {
                record_stats(perf.as_ref(), &stats);
                ndjson(ollama_reply(&model_id, chat, "", Some(&stats)))
            }
            Err(e) => ndjson(json!({ "error": e.to_string(), "done": true })),
        };
        let _ = tx.blocking_send(final_line);
    });

    // NDJSON, not the default `application/octet-stream`: Ollama clients — and
    // this project's own /docs page — branch on the content type to decide
    // whether to read the reply a line at a time or wait for all of it.
    (
        [(header::CONTENT_TYPE, "application/x-ndjson")],
        axum::body::Body::from_stream(ReceiverStream::new(rx)),
    )
        .into_response()
}

/// A fresh identifier for one streamed reply, as `chatcmpl-<n>`.
fn next_stream_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("chatcmpl-{n}")
}

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn api_error(e: &InferError) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": e.to_string() })),
    )
        .into_response()
}

/// Resolve the model a request named, refusing to guess.
///
/// There is deliberately no default: one machine can hold a chat model, an
/// embedder and a reranker at once, and silently picking one turns a typo or a
/// forgotten field into the wrong model answering. The error lists what is
/// loaded, so the fix is one line away.
/// Pick the model a request should run on, of the kind the route needs.
///
/// An exact name wins when it is that kind. A name that matches nothing — a
/// stale id held by an agent after the loaded model was swapped — falls back to
/// the only model of that kind, so a client does not have to be reconfigured
/// every time the desktop app changes models.
fn require_model(guard: &DaemonState, requested: Option<&str>, class: &str) -> ApiResult<String> {
    if let Some(id) = guard.resolve_class(requested, class) {
        return Ok(id);
    }
    // The caller named a model that exists but is not of this kind. Return it
    // anyway: every caller checks the class itself and can say what the model
    // is and where it belongs, which is more use than "not found" for a model
    // that is sitting right there.
    if let Some(id) = requested.filter(|id| !id.trim().is_empty()) {
        if guard.models.contains_key(id)
            || guard.dormant.contains_key(id)
            || guard.tts.contains_key(id)
        {
            return Ok(id.to_string());
        }
    }
    if guard.models.is_empty() && guard.dormant.is_empty() && guard.tts.is_empty() {
        return Err(ApiError::NotLoaded);
    }
    let mut known: Vec<&str> = guard
        .models
        .keys()
        .chain(guard.dormant.keys())
        .chain(guard.tts.keys())
        .map(String::as_str)
        .collect();
    known.sort_unstable();
    match requested.filter(|m| !m.trim().is_empty()) {
        // Several models of this kind are loaded and the name matched none:
        // naming one is the only way to choose.
        Some(id) => Err(ApiError::NotFound(format!(
            "model {id:?} not found and more than one {class} model is loaded: {}",
            known.join(", ")
        ))),
        None => Err(ApiError::NotFound(format!(
            "\"model\" is required; loaded: {}",
            known.join(", ")
        ))),
    }
}

/// OpenAI-shaped `/v1/embeddings`.
///
/// The model has to be an encoder: a chat model loaded here has embeddings
/// disabled, so the request fails with a message that says which to load.
async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbedRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let texts = embed_inputs(&req.input)?;
    let (handle, model_id, active) = embed_engine(&state, req.model.as_deref()).await?;

    let result = tokio::task::spawn_blocking(move || {
        let _active = active;
        handle.embed(&texts)
    })
    .await??;

    let data: Vec<serde_json::Value> = result
        .vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            json!({
                "object": "embedding",
                "index": i,
                "embedding": v,
            })
        })
        .collect();

    Ok(Json(json!({
        "object": "list",
        "model": model_id,
        "data": data,
        "usage": {
            "prompt_tokens": result.tokens,
            "total_tokens": result.tokens,
        },
    })))
}

/// Accept `input` as a string or an array of strings, which is all OpenAI allows.
fn embed_inputs(input: &serde_json::Value) -> Result<Vec<String>, ApiError> {
    match input {
        serde_json::Value::String(s) => Ok(vec![s.clone()]),
        serde_json::Value::Array(items) => items
            .iter()
            .map(|v| {
                v.as_str().map(str::to_string).ok_or_else(|| {
                    ApiError::NotFound("input array must contain only strings".into())
                })
            })
            .collect(),
        _ => Err(ApiError::NotFound(
            "input must be a string or an array of strings".into(),
        )),
    }
}

#[derive(Deserialize)]
struct RerankRequest {
    query: String,
    documents: Vec<String>,
    #[serde(default)]
    model: Option<String>,
    /// Keep only the best `top_n` results, as Cohere's API allows.
    #[serde(default)]
    top_n: Option<usize>,
}

/// Order documents by relevance, keeping submission order for ties.
///
/// A NaN score sorts last rather than first: `f32::total_cmp` puts NaN above
/// infinity, so a broken head would otherwise be reported as the best match. A
/// non-panicking comparator still matters — a panic here would take the server
/// down.
fn rank_order(scores: &[f32], top_n: Option<usize>) -> Vec<(usize, f32)> {
    let key = |s: f32| if s.is_nan() { f32::NEG_INFINITY } else { s };
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| key(b.1).total_cmp(&key(a.1)).then(a.0.cmp(&b.0)));
    if let Some(n) = top_n {
        ranked.truncate(n);
    }
    ranked
}

/// Cohere/Jina-shaped `/v1/rerank`.
async fn rerank(
    State(state): State<AppState>,
    Json(req): Json<RerankRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if req.documents.is_empty() {
        return Err(ApiError::NotFound("documents must not be empty".into()));
    }

    let id = {
        let guard = state.inner.lock().await;
        require_model(&guard, req.model.as_deref(), "rerank")?
    };
    // The kind is known before the model is loaded, and a model of another kind
    // should not be pulled onto the card only to be refused afterwards.
    {
        let guard = state.inner.lock().await;
        let class = guard
            .models
            .get(&id)
            .map(|l| l.info.model_class.clone())
            .or_else(|| guard.dormant.get(&id).map(|d| d.info.model_class.clone()))
            .unwrap_or_default();
        if class != "rerank" {
            return Err(ApiError::NotFound(format!(
                "{id} is not a reranker (class {class}) — load one (class rerank) to rank documents",
            )));
        }
    }
    ensure_ready(&state, &id).await?;

    let (handle, model_id, active) = {
        let mut guard = state.inner.lock().await;
        let class = guard
            .models
            .get(&id)
            .map(|l| l.info.model_class.clone())
            .unwrap_or_default();
        if class != "rerank" {
            return Err(ApiError::NotFound(format!(
                "{id} is not a reranker (class {class}) — load one (class rerank) to rank documents",
            )));
        }
        let handle = guard
            .models
            .get(&id)
            .ok_or(ApiError::NotLoaded)?
            .engine
            .handle();
        let active = guard.begin(&id).ok_or(ApiError::NotLoaded)?;
        (handle, id, active)
    };

    let query = req.query.clone();
    let documents = req.documents.clone();
    let result = tokio::task::spawn_blocking(move || {
        let _active = active;
        handle.rerank(&query, &documents)
    })
    .await??;

    let ranked = rank_order(&result.scores, req.top_n);

    let results: Vec<serde_json::Value> = ranked
        .iter()
        .map(|(index, score)| {
            json!({
                "index": index,
                "relevance_score": score,
                "document": req.documents.get(*index),
            })
        })
        .collect();

    Ok(Json(json!({
        "model": model_id,
        "results": results,
        "usage": { "total_tokens": result.tokens },
    })))
}

#[derive(Deserialize)]
struct OllamaEmbedRequest {
    #[serde(default)]
    model: Option<String>,
    /// Ollama takes a string or a list here, like OpenAI.
    input: serde_json::Value,
}

/// `POST /api/embed` — Ollama's current embeddings route.
async fn ollama_embed(
    State(state): State<AppState>,
    Json(req): Json<OllamaEmbedRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let texts = embed_inputs(&req.input)?;
    let (handle, model_id, active) = embed_engine(&state, req.model.as_deref()).await?;
    let result = tokio::task::spawn_blocking(move || {
        let _active = active;
        handle.embed(&texts)
    })
    .await??;
    Ok(Json(json!({
        "model": model_id,
        "embeddings": result.vectors,
        "prompt_eval_count": result.tokens,
    })))
}

#[derive(Deserialize)]
struct OllamaLegacyEmbedRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
}

/// `POST /api/embeddings` — the original single-prompt route Ollama still serves.
async fn ollama_embeddings_legacy(
    State(state): State<AppState>,
    Json(req): Json<OllamaLegacyEmbedRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (handle, _, active) = embed_engine(&state, req.model.as_deref()).await?;
    let texts = vec![req.prompt.clone()];
    let result = tokio::task::spawn_blocking(move || {
        let _active = active;
        handle.embed(&texts)
    })
    .await??;
    let embedding = result.vectors.into_iter().next().unwrap_or_default();
    Ok(Json(json!({ "embedding": embedding })))
}

/// Resolve a model for embedding, refusing anything that cannot embed.
async fn embed_engine(
    state: &AppState,
    requested: Option<&str>,
) -> ApiResult<(EngineHandle, String, InFlight)> {
    let id = {
        let guard = state.inner.lock().await;
        require_model(&guard, requested, "embedding")?
    };
    // Same as the reranker: a model of another kind is refused before it is
    // loaded, not after.
    {
        let guard = state.inner.lock().await;
        let class = guard
            .models
            .get(&id)
            .map(|l| l.info.model_class.clone())
            .or_else(|| guard.dormant.get(&id).map(|d| d.info.model_class.clone()))
            .unwrap_or_default();
        if class != "embedding" {
            return Err(ApiError::NotFound(format!(
                "{id} is not an embedding model (class {class}) — load one (class embedding) to embed",
            )));
        }
    }
    ensure_ready(state, &id).await?;

    let mut guard = state.inner.lock().await;
    let class = guard
        .models
        .get(&id)
        .map(|l| l.info.model_class.clone())
        .unwrap_or_default();
    if class != "embedding" {
        return Err(ApiError::NotFound(format!(
            "{id} is not an embedding model (class {class}) — load one (class embedding) to embed",
        )));
    }
    let engine = guard
        .models
        .get(&id)
        .ok_or(ApiError::NotLoaded)?
        .engine
        .handle();
    let active = guard.begin(&id).ok_or(ApiError::NotLoaded)?;
    Ok((engine, id, active))
}

/// Tag each tool call with its position, the way OpenAI's stream expects.
///
/// The non-streaming shape carries no `index`, but a client assembling a
/// streamed reply orders the calls by it.
fn stream_tool_calls(calls: &serde_json::Value) -> serde_json::Value {
    let indexed: Vec<serde_json::Value> = calls
        .as_array()
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut v = c.clone();
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert("index".into(), json!(i));
                    }
                    v
                })
                .collect()
        })
        .unwrap_or_default();
    serde_json::Value::Array(indexed)
}

async fn chat(
    State(state): State<AppState>,
    Json(mut body): Json<serde_json::Value>,
) -> Result<Response, ApiError> {
    // The `auto` alias names a policy, not a model; decide which concrete one it
    // means now. `route` records what happened so `auto` can fall back either
    // way — local to cloud when the local model cannot serve the request, and
    // cloud to local when the provider is unreachable.
    let route = expand_alias(&state, &mut body).await?;

    // A model named `<providerId>/<model>` is served by that cloud provider;
    // anything else is a local model. Decided here, before any local state is
    // touched, so a cloud request never contends with the model lock.
    let routed = {
        let providers = state
            .cloud
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cloud::route(
            providers.as_slice(),
            body.get("model").and_then(serde_json::Value::as_str),
        )
    };
    if let Some((provider, native)) = routed {
        match cloud::proxy_chat(&state.client, &provider, native, body.clone()).await {
            Ok(resp) => return Ok(resp),
            Err(e) if route.auto => {
                // Cloud-first `auto` (or an `auto` with no local model) could not
                // reach the provider. Fall back to the local model rather than
                // fail, which is the stability `auto` exists for.
                let local = {
                    let guard = state.inner.lock().await;
                    local_llm(&guard)
                };
                match local {
                    Some(id) => body["model"] = json!(id),
                    None => return Err(e),
                }
            }
            Err(e) => return Err(e),
        }
    }

    let req: ChatRequest = serde_json::from_value(body.clone())
        .map_err(|e| ApiError::BadRequest(format!("bad chat request: {e}")))?;
    let engine = chat_engine(&state, req.model.as_deref()).await;
    let (handle, model_id, active, thinking) = match engine {
        Ok(triple) => triple,
        Err(e) if route.local => {
            // `auto`'s local model could not take the request — not loaded,
            // context full, no vision — and no token has been produced yet, so
            // the cloud can answer it whole. Only `auto` does this; a concrete
            // local name that fails is the honest answer.
            let cloud = {
                let providers = state
                    .cloud
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                first_cloud(providers.as_slice())
                    .and_then(|cid| cloud::route(providers.as_slice(), Some(&cid)))
            };
            match cloud {
                Some((provider, native)) => {
                    body["model"] = json!(format!("{}/{}", provider.id, native));
                    return cloud::proxy_chat(&state.client, &provider, native, body).await;
                }
                None => return Err(e),
            }
        }
        Err(e) => return Err(e),
    };
    // Taken while `model_id` is still ours; the streaming branch moves it into
    // the blocking task that finishes the reply.
    let perf = state.runtime_stats(&model_id).await;

    let mut params = req.sampler();
    // A request that names no thinking mode inherits the model's own default,
    // set at load time.
    if params.thinking.is_none() {
        params.thinking = thinking;
    }
    let msgs = req.chat_msgs()?;

    if !req.stream {
        let (text, stats) = tokio::task::spawn_blocking(move || {
            let _active = active;
            let mut out = String::new();
            let stats = handle.generate(&msgs, &params, |t| {
                out.push_str(t);
                true
            })?;
            Ok::<_, InferError>((out, stats))
        })
        .await??;

        record_stats(perf.as_ref(), &stats);

        // A reply that asked for tools reports `tool_calls`, not `stop`: the
        // caller has to run them and send the results back.
        let mut message = json!({ "role": "assistant", "content": text });
        if let Some(calls) = &stats.tool_calls {
            message["tool_calls"] = calls.clone();
        }
        if let Some(reasoning) = &stats.reasoning_content {
            message["reasoning_content"] = json!(reasoning);
        }
        let finish_reason = if stats.tool_calls.is_some() {
            "tool_calls"
        } else if stats.hit_token_cap || stats.hit_context_cap {
            "length"
        } else {
            "stop"
        };

        return Ok(Json(json!({
            "object": "chat.completion",
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": message,
                // A reply cut off by `max_tokens` is not a finished reply, and
                // a client that stitches the pieces together has to be able to
                // tell the two apart.
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.generated_tokens,
            },
            "stats": stats,
        }))
        .into_response());
    }

    // OpenAI's stream shape carries these on every chunk, and clients read
    // them: an `id` to group the reply, `object` to recognise it, `created` to
    // order it, and `model` to know what answered.
    let chat_id = next_stream_id();
    let created = unix_secs();
    let stream_id = chat_id.clone();
    let stream_model = model_id.clone();

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::task::spawn_blocking(move || {
        // Held for as long as the stream runs, which outlives this handler by
        // however long the reply takes.
        let _active = active;
        let stream_tx = tx.clone();
        let mut first_chunk = true;
        let result = handle.generate(&msgs, &params, |t| {
            let mut delta = json!({ "content": t });
            if first_chunk {
                // The first chunk names the role, so a client assembling the
                // message knows who is speaking before any text arrives.
                delta["role"] = json!("assistant");
                first_chunk = false;
            }
            let ev = Event::default().data(
                json!({
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": stream_model,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
                })
                .to_string(),
            );
            // `false` stops the generation. The send fails precisely when the
            // reader is gone, which is the moment carrying on would hold the
            // model's worker thread — and every request queued behind it — for
            // the rest of `max_tokens`.
            stream_tx.blocking_send(Ok(ev)).is_ok()
        });
        // A reader that hung up is how a stream normally ends, not a failure.
        if matches!(result, Err(InferError::ClientGone | InferError::Cancelled)) {
            return;
        }
        let final_ev = match result {
            Ok(stats) => {
                record_stats(perf.as_ref(), &stats);
                // See the non-streaming path: a truncated reply reports itself,
                // and a reply that asked for tools reports `tool_calls`.
                let finish_reason = if stats.tool_calls.is_some() {
                    "tool_calls"
                } else if stats.hit_token_cap || stats.hit_context_cap {
                    "length"
                } else {
                    "stop"
                };
                let mut delta = json!({});
                if let Some(calls) = &stats.tool_calls {
                    // OpenAI's stream carries the calls in the last chunk, each
                    // tagged with its `index` so an assembling client can order
                    // them.
                    delta["tool_calls"] = stream_tool_calls(calls);
                }
                if let Some(reasoning) = &stats.reasoning_content {
                    delta["reasoning_content"] = json!(reasoning);
                }
                Event::default().data(
                    json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
                        "stats": stats,
                    })
                    .to_string(),
                )
            }
            // Still an `event: error`, but the body is JSON now: a plain-text
            // payload cannot be parsed by the reader that is waiting for
            // chunks, so the failure would arrive as silence.
            Err(e) => Event::default().event("error").data(
                json!({ "error": { "message": e.to_string(), "type": "server_error" } })
                    .to_string(),
            ),
        };
        let _ = tx.blocking_send(Ok(final_ev));
        // The terminator OpenAI clients wait for. Without it they read until
        // the socket closes and report the stream as truncated.
        let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
    });

    let stream = ReceiverStream::new(rx);
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

// ─────────────────────────────────────────────────────────────────────────────
// Hosted llama-server
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct ServerStartRequest {
    /// Checkpoint to serve.
    model: String,
    #[serde(default)]
    mmproj: Option<String>,
    /// Context for the whole pool; 0 or absent keeps the daemon's base config.
    #[serde(default)]
    n_ctx: Option<u32>,
    /// Slots to serve at once; absent uses `--server-parallel`.
    #[serde(default)]
    parallel: Option<u32>,
}

/// A port nothing is listening on, in the ephemeral range.
///
/// The child is told to bind it; the window between this check and the bind is
/// small, and the alternative — a fixed port — collides with whatever else the
/// machine runs.
pub(crate) fn free_port() -> Result<u16, ApiError> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| ApiError::Model(format!("could not reserve a port: {e}")))?;
    listener
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| ApiError::Model(format!("could not read the reserved port: {e}")))
}

async fn server_status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut guard = state.server.lock().await;
    let mut running = serde_json::Value::Null;
    if let Some(p) = guard.as_mut() {
        if p.is_alive() {
            running = json!({
                "id": p.model_id,
                "model": p.model_path.display().to_string(),
                "port": p.port(),
                "parallel": p.parallel,
                "n_ctx": p.n_ctx,
                "n_gpu_layers": p.n_gpu_layers,
                "base": p.base(),
            });
        } else {
            // A child that exited on its own is not "running"; drop it so the
            // next request is not forwarded to a dead port.
            *guard = None;
        }
    }
    Json(json!({
        "available": state.server_exe.is_some(),
        "exe": state.server_exe.as_ref().map(|p| p.display().to_string()),
        "parallel": state.server_parallel,
        "running": running,
    }))
}

async fn server_start(
    State(state): State<AppState>,
    Json(req): Json<ServerStartRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Some(exe) = state.server_exe.clone() else {
        return Err(ApiError::BadRequest(
            "this daemon was not started with --server-exe, so it cannot host a llama-server"
                .into(),
        ));
    };
    if !Path::new(&req.model).is_file() {
        return Err(ApiError::NotFound(format!(
            "model not found: {}",
            req.model
        )));
    }
    {
        let mut guard = state.server.lock().await;
        if let Some(p) = guard.as_mut() {
            if p.is_alive() {
                return Err(ApiError::BadRequest(
                    "a llama-server is already running; stop it first".into(),
                ));
            }
            *guard = None;
        }
    }

    let mut cfg = {
        let guard = state.inner.lock().await;
        guard.base_cfg.clone()
    };
    cfg.model_path = req.model.clone().into();
    cfg.mmproj = req.mmproj.map(Into::into);
    if let Some(ctx) = req.n_ctx.filter(|v| *v > 0) {
        cfg.n_ctx = ctx;
    }
    // `n_ctx = 0` means "size it from the machine", which this daemon does when
    // it builds a context. The server needs a number, so fall back to the
    // checkpoint's own training context capped at a sane pool.
    if cfg.n_ctx == 0 {
        cfg.n_ctx = 32768;
    }
    let parallel = req.parallel.unwrap_or(state.server_parallel).max(1);
    let id = Path::new(&req.model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let port = free_port()?;
    let proc = crate::server_mode::ServerProc::spawn(&exe, &cfg, id.clone(), port, parallel, None)
        .await
        .map_err(ApiError::Model)?;
    let out = json!({
        "id": proc.model_id,
        "model": proc.model_path.display().to_string(),
        "port": proc.port(),
        "parallel": proc.parallel,
        "n_ctx": proc.n_ctx,
        "n_gpu_layers": proc.n_gpu_layers,
        "base": proc.base(),
    });
    *state.server.lock().await = Some(proc);
    Ok(Json(json!({ "status": "ok", "server": out })))
}

async fn server_stop(State(state): State<AppState>) -> Json<serde_json::Value> {
    let stopped = state.server.lock().await.take().is_some();
    Json(json!({ "status": "ok", "stopped": stopped }))
}

/// Paths the hosted chat server answers.
///
/// Only the chat/generation endpoints move. Embedding, rerank, speech, audio
/// and model listing belong to this daemon, so a hosted chat model can run
/// beside a resident embedder or reranker without swallowing their requests.
fn is_server_chat_path(path: &str) -> bool {
    matches!(path, "/v1/chat/completions" | "/v1/completions")
}

/// Send chat generation to the hosted server while one is running.
///
/// The daemon keeps its own admin surface, embedding/rerank, speech, and UI;
/// only the inference endpoints move. Forwarding the raw request instead of
/// re-serialising a typed one keeps every field a client sends — including
/// ones this daemon does not model — intact.
async fn forward_to_server(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if !is_server_chat_path(req.uri().path()) {
        return next.run(req).await;
    }
    let base = {
        let mut guard = state.server.lock().await;
        let mut base = None;
        if let Some(p) = guard.as_mut() {
            if p.is_alive() {
                base = Some(p.base());
            }
        }
        base
    };
    let Some(base) = base else {
        return next.run(req).await;
    };
    match proxy_to(&state, req, &base).await {
        Ok(resp) => resp,
        Err(e) => (StatusCode::BAD_GATEWAY, format!("llama-server: {e}")).into_response(),
    }
}

/// Make a forwarded chat body mean the same thing to llama-server that it
/// means to this daemon.
///
/// In Nexllama `max_tokens: 0` is "unlimited" (the Chat page's default).
/// llama-server reads a numeric zero as a zero token budget: it still samples
/// the first token, then stops, so a reply that starts with `#` looks like a
/// one-character answer. Removing an unset/zero cap lets llama-server use its
/// own unlimited default.
fn normalize_server_chat_body(bytes: Vec<u8>) -> Vec<u8> {
    let Ok(mut body) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return bytes;
    };
    let Some(obj) = body.as_object_mut() else {
        return bytes;
    };
    let mut changed = false;
    for key in ["max_tokens", "n_predict"] {
        let unbounded = obj
            .get(key)
            .is_some_and(|v| v.is_null() || v.as_i64().is_some_and(|n| n <= 0));
        if unbounded {
            obj.remove(key);
            changed = true;
        }
    }
    if changed {
        serde_json::to_vec(&body).unwrap_or(bytes)
    } else {
        bytes
    }
}

async fn proxy_to(state: &AppState, req: Request, base: &str) -> Result<Response, String> {
    let (parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, limits::BODY_BYTES)
        .await
        .map_err(|e| e.to_string())?;
    let path = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or("/v1/models");
    let bytes = if is_server_chat_path(parts.uri.path()) {
        normalize_server_chat_body(bytes.to_vec())
    } else {
        bytes.to_vec()
    };
    let url = format!("{base}{path}");

    let mut outbound = state.client.request(parts.method.clone(), &url);
    for (name, value) in parts.headers.iter() {
        // Hop-by-hop headers describe the connection to *this* server.
        if matches!(
            name.as_str(),
            "host" | "content-length" | "connection" | "transfer-encoding"
        ) {
            continue;
        }
        outbound = outbound.header(name, value);
    }
    let resp = outbound
        .body(bytes)
        .send()
        .await
        .map_err(|e| e.to_string())?;

    let status = resp.status();
    let mut builder = Response::builder().status(status);
    for (name, value) in resp.headers().iter() {
        if matches!(
            name.as_str(),
            "content-length" | "transfer-encoding" | "connection"
        ) {
            continue;
        }
        builder = builder.header(name, value);
    }
    let stream = resp.bytes_stream();
    builder
        .body(axum::body::Body::from_stream(stream))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use http_body_util::BodyExt;
    use std::time::Duration;
    use tower::ServiceExt;

    type TestRequest = axum::http::Request<Body>;

    #[test]
    fn asr_language_maps_iso_codes_to_model_names() {
        assert_eq!(asr_language("zh").as_deref(), Some("Chinese"));
        assert_eq!(asr_language("EN").as_deref(), Some("English"));
        assert_eq!(asr_language(" yue ").as_deref(), Some("Cantonese"));
        // Auto-detection is the absence of a forced language, not a name.
        assert_eq!(asr_language("auto"), None);
        assert_eq!(asr_language("  "), None);
        // A name the table does not know is passed through untouched; the
        // model either understands it or reports that it does not.
        assert_eq!(asr_language("Klingon").as_deref(), Some("Klingon"));
    }

    fn app(key: Option<&str>) -> Router {
        let state = AppState::new(Duration::from_secs(0), LoadConfig::new(""));
        router(
            state,
            key.map(|k| Arc::new(k.to_string())),
            Vec::new(),
            None,
        )
    }

    /// The same server with a models folder and a UI directory, for the paths
    /// that only exist when they were pointed at one.
    fn app_with_dirs(
        key: Option<&str>,
        models: Option<&std::path::Path>,
        ui: Option<&std::path::Path>,
    ) -> Router {
        let mut state = AppState::new(Duration::from_secs(0), LoadConfig::new(""));
        state = state.with_models_dir(models.map(|p| p.to_path_buf()));
        router(
            state,
            key.map(|k| Arc::new(k.to_string())),
            Vec::new(),
            ui.map(|p| p.to_path_buf()),
        )
    }

    /// `get` would shadow `axum::routing::get`, so this is named `probe`.
    fn probe(path: &str, token: Option<&str>) -> TestRequest {
        let mut req = TestRequest::new(Body::empty());
        *req.uri_mut() = path.parse().expect("valid uri");
        if let Some(t) = token {
            let value = HeaderValue::from_str(&format!("Bearer {t}")).expect("valid header");
            req.headers_mut().insert(AUTHORIZATION, value);
        }
        req
    }

    async fn status_of(key: Option<&str>, path: &str, token: Option<&str>) -> StatusCode {
        app(key).oneshot(probe(path, token)).await.unwrap().status()
    }

    #[tokio::test]
    async fn protected_routes_reject_missing_and_wrong_token() {
        assert_eq!(
            status_of(Some("secret"), "/admin/status", None).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status_of(Some("secret"), "/admin/status", Some("nope")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status_of(Some("secret"), "/v1/models", None).await,
            StatusCode::UNAUTHORIZED
        );
    }

    /// Server mode must not be a hole in the token check.
    ///
    /// Forwarding `/v1/*` used to be the outermost layer, so it proxied to the
    /// hosted `llama-server` before `require_key` ran — a daemon listening on
    /// 0.0.0.0 answered anyone who could reach the port, which is exactly what
    /// the token exists to prevent. The stand-in upstream here answers 200 for
    /// every path, so a 401 can only come from the key check.
    #[tokio::test]
    async fn server_mode_still_requires_the_token() {
        use crate::server_mode::ServerProc;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind a stand-in upstream");
        let port = listener.local_addr().expect("addr").port();
        let upstream = Router::new().fallback(|| async { Json(json!({ "ok": true })) });
        tokio::spawn(async move {
            let _ = axum::serve(listener, upstream).await;
        });

        // Any child that stays alive for the length of the test will do: the
        // only thing the middleware asks is `is_alive()`.
        #[cfg(windows)]
        let child = std::process::Command::new("cmd")
            .args(["/c", "ping", "-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("dummy child");
        #[cfg(unix)]
        let child = std::process::Command::new("sleep")
            .arg("30")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("dummy child");

        let state = AppState::new(Duration::from_secs(0), LoadConfig::new(""));
        *state.server.lock().await = Some(ServerProc::for_test(child, port));
        let app = router(
            state,
            Some(Arc::new("secret".to_string())),
            Vec::new(),
            None,
        );

        let unauth = app
            .clone()
            .oneshot(probe("/v1/models", None))
            .await
            .unwrap()
            .status();
        assert_eq!(
            unauth,
            StatusCode::UNAUTHORIZED,
            "server mode must not bypass the token"
        );

        let authed = app
            .clone()
            .oneshot(probe("/v1/models", Some("secret")))
            .await
            .unwrap()
            .status();
        assert_eq!(
            authed,
            StatusCode::OK,
            "with the token, the request must still reach the hosted server"
        );
    }

    #[tokio::test]
    async fn protected_routes_accept_the_right_token() {
        assert_eq!(
            status_of(Some("secret"), "/admin/status", Some("secret")).await,
            StatusCode::OK
        );
        // A prefix of the token must not pass.
        assert_eq!(
            status_of(Some("secret"), "/admin/status", Some("sec")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status_of(Some("secret"), "/admin/status", Some("secretx")).await,
            StatusCode::UNAUTHORIZED
        );
    }

    #[tokio::test]
    async fn health_stays_open_for_probes() {
        assert_eq!(
            status_of(Some("secret"), "/health", None).await,
            StatusCode::OK
        );
    }

    fn app_with_auth(key: Option<&str>, require_local: bool) -> Router {
        let state = AppState::new(Duration::from_secs(0), LoadConfig::new(""))
            .with_require_token_local(require_local);
        router(
            state,
            key.map(|k| Arc::new(k.to_string())),
            Vec::new(),
            None,
        )
    }

    /// The same request with a peer address attached, the way `axum::serve`
    /// does it through `ConnectInfo`.
    fn probe_from(path: &str, token: Option<&str>, peer: &str) -> TestRequest {
        let mut req = probe(path, token);
        let addr: std::net::SocketAddr = peer.parse().expect("valid peer address");
        req.extensions_mut().insert(ConnectInfo(addr));
        req
    }

    /// A token guards the network, not the machine: a loopback caller is
    /// answered without it. `host.docker.internal` lands here as loopback —
    /// Docker Desktop proxies container traffic through one — so a container
    /// calling the host works without the token too.
    #[tokio::test]
    async fn loopback_callers_skip_the_token() {
        let app = app_with_auth(Some("secret"), false);

        for peer in ["127.0.0.1:5000", "[::1]:5000"] {
            let status = app
                .clone()
                .oneshot(probe_from("/v1/models", None, peer))
                .await
                .unwrap()
                .status();
            assert_eq!(status, StatusCode::OK, "{peer} is this machine");
        }

        // The network still has to present it.
        let status = app
            .clone()
            .oneshot(probe_from("/v1/models", None, "192.168.1.9:5000"))
            .await
            .unwrap()
            .status();
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let status = app
            .clone()
            .oneshot(probe_from("/v1/models", Some("secret"), "192.168.1.9:5000"))
            .await
            .unwrap()
            .status();
        assert_eq!(status, StatusCode::OK);
    }

    /// `--require-token-local` puts the machine behind the token as well.
    #[tokio::test]
    async fn require_token_local_checks_loopback_too() {
        let app = app_with_auth(Some("secret"), true);

        let unauth = app
            .clone()
            .oneshot(probe_from("/v1/models", None, "127.0.0.1:5000"))
            .await
            .unwrap()
            .status();
        assert_eq!(unauth, StatusCode::UNAUTHORIZED);

        let authed = app
            .clone()
            .oneshot(probe_from("/v1/models", Some("secret"), "127.0.0.1:5000"))
            .await
            .unwrap()
            .status();
        assert_eq!(authed, StatusCode::OK);
    }

    #[tokio::test]
    async fn no_token_means_no_auth() {
        assert_eq!(status_of(None, "/admin/status", None).await, StatusCode::OK);
        assert_eq!(
            status_of(None, "/admin/status", Some("anything")).await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn unauthorized_body_explains_itself() {
        let res = app(Some("secret"))
            .oneshot(probe("/admin/status", None))
            .await
            .unwrap();
        assert_eq!(
            res.headers().get(header::WWW_AUTHENTICATE).unwrap(),
            "Bearer realm=\"nexllama\""
        );
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains("bearer token"));
    }

    fn parts(json: serde_json::Value) -> ApiResult<(String, Vec<Vec<u8>>)> {
        flatten_content(&json)
    }

    #[test]
    fn plain_string_content_passes_through() {
        let (text, images) = parts(json!("hello")).unwrap();
        assert_eq!(text, "hello");
        assert!(images.is_empty());
    }

    #[test]
    fn text_and_image_parts_are_split() {
        // "hi" in base64 is a 3-byte payload.
        let (text, images) = parts(json!([
            { "type": "text", "text": "what is this?" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,aGk=" } },
        ]))
        .unwrap();
        assert_eq!(text, "what is this?");
        assert_eq!(images, vec![b"hi".to_vec()]);
    }

    #[test]
    fn several_images_keep_their_order() {
        let (_, images) = parts(json!([
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,YQ==" } },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,Yg==" } },
        ]))
        .unwrap();
        assert_eq!(images, vec![b"a".to_vec(), b"b".to_vec()]);
    }

    #[test]
    fn remote_and_local_urls_are_refused() {
        for url in [
            "http://169.254.169.254/latest/meta-data/",
            "https://example.com/cat.png",
            "file:///C:/Windows/win.ini",
            "C:\\Windows\\win.ini",
            "/etc/passwd",
        ] {
            let err = decode_image_url(url).unwrap_err();
            assert!(err.contains("data:"), "{url} should be refused: {err}");
        }
    }

    #[test]
    fn base64_decoding_handles_padding_and_whitespace() {
        assert_eq!(base64_decode("aGk=").unwrap(), b"hi");
        assert_eq!(base64_decode("aGk").unwrap(), b"hi");
        assert_eq!(base64_decode("aG\nk=").unwrap(), b"hi");
        assert_eq!(base64_decode("YQ==").unwrap(), b"a");
        assert!(base64_decode("!!").is_none());
    }

    #[test]
    fn unknown_part_types_are_named_in_the_error() {
        let err = parts(json!([{ "type": "video_url", "video_url": { "url": "x" } }])).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("video_url"), "{msg}");
    }

    #[test]
    fn embed_input_accepts_a_string_or_a_list() {
        assert_eq!(embed_inputs(&json!("hello")).unwrap(), vec!["hello"]);
        assert_eq!(
            embed_inputs(&json!(["a", "b"])).unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
        assert!(embed_inputs(&json!([])).unwrap().is_empty());
    }

    #[test]
    fn embed_input_refuses_anything_else() {
        for bad in [
            json!(12),
            json!({"a": 1}),
            json!([1, 2]),
            json!(["ok", 3]),
            json!(null),
        ] {
            assert!(embed_inputs(&bad).is_err(), "{bad} should be refused");
        }
    }

    #[test]
    fn rank_order_puts_the_best_document_first() {
        let order = rank_order(&[0.1, 0.9, 0.5], None);
        assert_eq!(order, vec![(1, 0.9), (2, 0.5), (0, 0.1)]);
    }

    #[test]
    fn rank_order_keeps_submission_order_for_ties() {
        assert_eq!(
            rank_order(&[0.5, 0.5, 0.5], None),
            vec![(0, 0.5), (1, 0.5), (2, 0.5)]
        );
    }

    #[test]
    fn rank_order_honours_top_n() {
        assert_eq!(
            rank_order(&[0.1, 0.9, 0.5], Some(2)),
            vec![(1, 0.9), (2, 0.5)]
        );
        assert!(rank_order(&[0.1, 0.9, 0.5], Some(0)).is_empty());
        // Asking for more than there is returns everything.
        assert_eq!(rank_order(&[0.1, 0.9], Some(99)).len(), 2);
    }

    #[test]
    fn rank_order_survives_a_nan_without_panicking() {
        let order = rank_order(&[f32::NAN, 0.4], None);
        assert_eq!(order.len(), 2);
        assert_eq!(order[0], (1, 0.4), "a NaN score must not top the list");
        assert!(order[1].1.is_nan());
    }

    #[test]
    fn timestamps_are_rfc3339_utc() {
        let now = rfc3339_now();
        // 2026-10-08T12:34:56Z
        assert_eq!(now.len(), 20, "{now}");
        assert!(now.ends_with('Z'), "{now}");
        assert_eq!(&now[4..5], "-", "{now}");
        assert_eq!(&now[10..11], "T", "{now}");
        let year: i32 = now[..4].parse().unwrap_or(0);
        assert!((2020..2100).contains(&year), "implausible year in {now}");
    }

    #[test]
    fn ollama_options_map_onto_the_sampler() {
        let base = SamplerParams::default();
        let options = json!({
            "temperature": 0.1,
            "top_k": 7,
            "num_predict": 33,
            "seed": 9,
            "ignored": "nope"
        });
        let p = sampler_from_options(&base, Some(&options));
        assert_eq!(p.temperature, 0.1);
        assert_eq!(p.top_k, 7);
        assert_eq!(p.max_tokens, 33);
        assert_eq!(p.seed, 9);
        // Untouched knobs keep their defaults.
        assert_eq!(p.top_p, base.top_p);
    }

    #[test]
    fn ollama_options_never_shrink_the_token_budget_to_nothing() {
        let base = SamplerParams::default();
        // Ollama treats num_predict <= 0 as "until it stops", and so does a
        // max_tokens of 0 here: neither is a literal zero-token budget.
        let p = sampler_from_options(&base, Some(&json!({ "num_predict": 0 })));
        assert_eq!(p.max_tokens, base.max_tokens);
        assert_eq!(p.token_cap(), usize::MAX);
        let p = sampler_from_options(&base, Some(&json!({ "num_predict": -1 })));
        assert_eq!(p.max_tokens, base.max_tokens);
        // No options at all is the base as-is.
        assert_eq!(
            sampler_from_options(&base, None).max_tokens,
            base.max_tokens
        );
    }

    #[test]
    fn tools_map_onto_the_sampler() {
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [
                { "type": "function", "function": { "name": "get_weather", "parameters": {} } }
            ],
            "tool_choice": "required",
            "parallel_tool_calls": true,
        }))
        .expect("chat request");
        let p = req.sampler();
        let tools = p.tools_json.expect("tools carried through");
        assert!(tools.contains("get_weather"));
        assert_eq!(p.tool_choice.as_deref(), Some("required"));
        assert!(p.parallel_tool_calls);
    }

    #[test]
    fn response_format_reaches_the_sampler_verbatim() {
        // The schema travels as text and is converted where the model lives, so
        // the request layer only guarantees it is not dropped.
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "describe a city" }],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "city",
                    "schema": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            },
        }))
        .expect("chat request");
        let rf = req.sampler().response_format_json.expect("carried through");
        assert!(rf.contains("\"city\""), "schema lost: {rf}");

        // Absent means unconstrained, exactly like a request without tools.
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
        }))
        .expect("chat request");
        assert!(req.sampler().response_format_json.is_none());
    }

    #[test]
    fn tools_absent_or_unnamed_leaves_the_sampler_plain() {
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [],
        }))
        .expect("chat request");
        assert!(req.sampler().tools_json.is_none());

        // A named-function object is not one of the string forms the template
        // understands, so it is dropped rather than mangled into a grammar.
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tool_choice": { "type": "function", "function": { "name": "f" } },
        }))
        .expect("chat request");
        assert!(req.sampler().tool_choice.is_none());
    }

    #[test]
    fn tool_messages_keep_their_calls_and_ids() {
        let req: ChatRequest = serde_json::from_value(json!({
            "messages": [
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "call_1", "type": "function",
                      "function": { "name": "f", "arguments": "{}" } }
                ] },
                { "role": "tool", "tool_call_id": "call_1", "content": "42" }
            ]
        }))
        .expect("chat request");
        let msgs = req.chat_msgs().expect("messages");
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].tool_calls.is_some());
        assert_eq!(msgs[1].tool_call_id.as_deref(), Some("call_1"));
    }

    fn spec() -> serde_json::Value {
        serde_json::from_str(include_str!("../openapi.json")).expect("openapi.json parses")
    }

    #[test]
    fn the_specification_is_valid_json_and_self_describing() {
        let s = spec();
        assert_eq!(s["openapi"], "3.1.0");
        assert_eq!(s["info"]["version"], env!("CARGO_PKG_VERSION"));
        assert!(s["paths"].as_object().is_some_and(|p| p.len() > 10));
        // Everything that references a schema must reference one that exists.
        let schemas = s["components"]["schemas"]
            .as_object()
            .expect("schemas")
            .keys()
            .cloned()
            .collect::<std::collections::HashSet<_>>();
        let raw = include_str!("../openapi.json");
        for part in raw.split("\"#/components/schemas/").skip(1) {
            let name = part.split('"').next().unwrap_or_default();
            assert!(schemas.contains(name), "dangling schema reference: {name}");
        }
    }

    /// Every documented route must actually be routed.
    ///
    /// Nothing introspects axum's router, so this walks the specification and
    /// checks each entry does not 404 — the failure that would otherwise ship a
    /// doc describing an endpoint that was renamed away.
    #[tokio::test]
    async fn every_documented_route_exists() {
        let s = spec();
        let paths = s["paths"].as_object().expect("paths").clone();
        let app = app(None);

        for (path, methods) in paths {
            for method in methods.as_object().expect("methods").keys() {
                let verb = match method.as_str() {
                    "get" => axum::http::Method::GET,
                    "post" => axum::http::Method::POST,
                    other => panic!("unexpected method {other}"),
                };
                let mut req = TestRequest::new(Body::empty());
                *req.method_mut() = verb;
                *req.uri_mut() = path.parse().expect("uri");
                req.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );

                let status = app.clone().oneshot(req).await.unwrap().status();
                assert_ne!(
                    status,
                    StatusCode::NOT_FOUND,
                    "{method} {path} is documented but not routed"
                );
            }
        }
    }

    #[tokio::test]
    async fn the_banner_and_spec_are_open_even_with_a_token_set() {
        // Clients bootstrap from these before they have the key.
        for path in ["/", "/openapi.json", "/docs", "/api/version", "/health"] {
            assert_eq!(
                status_of(Some("secret"), path, None).await,
                StatusCode::OK,
                "{path} should be open"
            );
        }
    }

    async fn post_status(path: &str, body: serde_json::Value) -> StatusCode {
        let mut req = TestRequest::new(Body::from(serde_json::to_vec(&body).expect("body")));
        *req.method_mut() = Method::POST;
        *req.uri_mut() = path.parse().expect("uri");
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        app(None).oneshot(req).await.unwrap().status()
    }

    /// The response body, for the cases where two different failures share one
    /// status code and only the message tells them apart.
    async fn post_error(path: &str, body: serde_json::Value) -> String {
        let mut req = TestRequest::new(Body::from(serde_json::to_vec(&body).expect("body")));
        *req.method_mut() = Method::POST;
        *req.uri_mut() = path.parse().expect("uri");
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let res = app(None).oneshot(req).await.unwrap();
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The provider list round-trips through the daemon, but the key never comes
    /// back out, and the configured models show up in `/v1/models`.
    #[tokio::test]
    async fn providers_round_trip_without_leaking_keys() {
        let router = app(None);

        let body = json!([{
            "id": "deepseek",
            "name": "DeepSeek",
            "base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-secret",
            "models": ["deepseek-chat"]
        }]);
        let mut req = TestRequest::new(Body::from(serde_json::to_vec(&body).expect("body")));
        *req.method_mut() = Method::POST;
        *req.uri_mut() = "/admin/providers".parse().expect("uri");
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        assert_eq!(
            router.clone().oneshot(req).await.unwrap().status(),
            StatusCode::OK
        );

        let res = router
            .clone()
            .oneshot(probe("/admin/providers", None))
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&res.into_body().collect().await.unwrap().to_bytes())
            .into_owned();
        assert!(text.contains("\"has_key\":true"), "{text}");
        assert!(!text.contains("sk-secret"), "key leaked: {text}");

        let res = router
            .clone()
            .oneshot(probe("/v1/models", None))
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&res.into_body().collect().await.unwrap().to_bytes())
            .into_owned();
        assert!(text.contains("deepseek/deepseek-chat"), "{text}");
        assert!(!text.contains("sk-secret"), "key leaked in models: {text}");

        // The chat client reads /admin/status, so cloud models must be there too.
        let res = router.oneshot(probe("/admin/status", None)).await.unwrap();
        let text = String::from_utf8_lossy(&res.into_body().collect().await.unwrap().to_bytes())
            .into_owned();
        assert!(text.contains("deepseek/deepseek-chat"), "{text}");
        assert!(text.contains("\"cloud\":true"), "{text}");
    }

    fn l() -> Option<String> {
        Some("local-model".to_string())
    }
    fn c() -> Option<String> {
        Some("deepseek/deepseek-chat".to_string())
    }

    #[test]
    fn auto_is_local_first_and_cloud_is_the_fallback() {
        // Local first with both available.
        assert_eq!(
            route_choice("local", l(), c(), false, false),
            Some("local-model".into())
        );
        // Cloud first when asked.
        assert_eq!(
            route_choice("cloud", l(), c(), false, false),
            Some("deepseek/deepseek-chat".into())
        );
        // No local: use cloud.
        assert_eq!(
            route_choice("local", None, c(), false, false),
            Some("deepseek/deepseek-chat".into())
        );
        // An image a non-vision local cannot read goes to the cloud.
        assert_eq!(
            route_choice("local", l(), c(), false, true),
            Some("deepseek/deepseek-chat".into())
        );
        // A vision local keeps it.
        assert_eq!(
            route_choice("local", l(), c(), true, true),
            Some("local-model".into())
        );
        // Nothing to route to.
        assert_eq!(route_choice("local", None, None, false, false), None);
    }

    #[test]
    fn image_detection_reads_content_parts() {
        assert!(!body_has_images(&json!({
            "messages": [{ "role": "user", "content": "hi" }]
        })));
        assert!(body_has_images(&json!({
            "messages": [{ "role": "user", "content": [
                { "type": "image_url", "image_url": { "url": "data:x" } }
            ] }]
        })));
    }

    #[test]
    fn server_chat_body_drops_zero_token_cap() {
        let body = br#"{"messages":[],"max_tokens":0}"#.to_vec();
        let out: serde_json::Value =
            serde_json::from_slice(&normalize_server_chat_body(body)).unwrap();
        assert!(out.get("max_tokens").is_none(), "{out}");

        let kept = br#"{"messages":[],"max_tokens":128}"#.to_vec();
        let out: serde_json::Value =
            serde_json::from_slice(&normalize_server_chat_body(kept)).unwrap();
        assert_eq!(out["max_tokens"], 128);
    }

    /// A size that cannot be allocated is refused here rather than handed to
    /// llama.cpp, where an oversized `n_ctx` is an allocation failure that
    /// takes the whole process down.
    #[tokio::test]
    async fn load_refuses_sizes_that_cannot_be_allocated() {
        for n_ctx in [limits::N_CTX + 1, u32::MAX] {
            assert_eq!(
                post_status("/admin/load", json!({ "model": "m.gguf", "n_ctx": n_ctx })).await,
                StatusCode::BAD_REQUEST,
                "n_ctx {n_ctx} must be refused"
            );
        }
        // `0` asks for an automatic size, so it is a valid request; the missing
        // file is what stops it. NotFound shares the 400 status, so the message
        // is what proves the context was not the reason.
        let body = post_error("/admin/load", json!({ "model": "m.gguf", "n_ctx": 0 })).await;
        assert!(
            body.contains("model file not found"),
            "an automatic context must be accepted, got: {body}"
        );
        assert_eq!(
            post_status(
                "/admin/load",
                json!({ "model": "m.gguf", "n_batch": 128, "n_ubatch": 512 })
            )
            .await,
            StatusCode::BAD_REQUEST,
            "a micro-batch larger than the batch must be refused"
        );
        assert_eq!(
            post_status("/admin/load", json!({ "model": "m.gguf", "threads": -1 })).await,
            StatusCode::BAD_REQUEST,
            "a negative thread count must be refused"
        );
    }

    /// The daemon comes up with `--load-mtp` for its startup model, so every
    /// later load inherits that flag through `base_cfg`. A load that brings its
    /// own drafter is choosing the other way to draft, and must not then be
    /// told it asked for both.
    #[test]
    fn a_draft_model_drops_an_inherited_mtp_head() {
        let mut cfg = LoadConfig::new("m.gguf");
        cfg.load_mtp = true;
        cfg.mtp_n_max = 4;
        cfg.draft_model = Some("d.gguf".into());
        drop_inherited_mtp(&mut cfg, false);
        assert!(!cfg.load_mtp, "the inherited head must be dropped");
        assert_eq!(cfg.mtp_n_max, 0);

        // Asked for both: keep them, so the engine reports the real conflict.
        let mut cfg = LoadConfig::new("m.gguf");
        cfg.load_mtp = true;
        cfg.draft_model = Some("d.gguf".into());
        drop_inherited_mtp(&mut cfg, true);
        assert!(cfg.load_mtp);

        // No drafter: nothing to conflict with, so the default survives.
        let mut cfg = LoadConfig::new("m.gguf");
        cfg.load_mtp = true;
        drop_inherited_mtp(&mut cfg, false);
        assert!(cfg.load_mtp);
    }

    /// A browser page from another site must not be able to drive this server,
    /// which is what `CorsLayer::permissive()` allowed.
    #[tokio::test]
    async fn cors_answers_only_known_origins() {
        let from = |origin: &str| {
            let mut req = TestRequest::new(Body::empty());
            *req.uri_mut() = "/v1/models".parse().expect("uri");
            req.headers_mut().insert(
                header::ORIGIN,
                HeaderValue::from_str(origin).expect("origin"),
            );
            req
        };

        let res = app(None)
            .oneshot(from("https://elsewhere.example"))
            .await
            .unwrap();
        assert!(
            res.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none(),
            "a site that is not this app gets no cross-origin grant"
        );

        let res = app(None)
            .oneshot(from("http://127.0.0.1:5173"))
            .await
            .unwrap();
        assert_eq!(
            res.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:5173"),
            "the dev server is one of ours"
        );
    }

    /// A scratch folder for these tests, named so parallel runs cannot collide.
    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nexllama-http-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    async fn body_of(res: axum::response::Response) -> Vec<u8> {
        axum::body::to_bytes(res.into_body(), 4 * 1024 * 1024)
            .await
            .expect("body")
            .to_vec()
    }

    /// A daemon given no folder answers "no library" rather than a 404 — the UI
    /// asks this on every open, and a 404 there would read as a broken server.
    #[tokio::test]
    async fn the_models_endpoint_answers_empty_without_a_folder() {
        let res = app(None)
            .oneshot(probe("/admin/models", None))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json: serde_json::Value = serde_json::from_slice(&body_of(res).await).expect("json");
        assert!(json["dir"].is_null());
        assert_eq!(json["models"].as_array().map(Vec::len), Some(0));
    }

    /// With a folder, the same endpoint lists it, and it is the same listing the
    /// desktop library would show: one row per model, projector and drafter
    /// paired with their weights.
    #[tokio::test]
    async fn the_models_endpoint_lists_the_folder_it_was_pointed_at() {
        let dir = scratch("models");
        let model = dir.join("my-model");
        std::fs::create_dir_all(&model).expect("model dir");
        std::fs::write(model.join("my-model.gguf"), b"gguf").expect("weights");
        std::fs::write(model.join("my-model-mmproj.gguf"), b"gguf").expect("projector");

        let res = app_with_dirs(None, Some(&dir), None)
            .oneshot(probe("/admin/models", None))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let json: serde_json::Value = serde_json::from_slice(&body_of(res).await).expect("json");
        assert_eq!(json["models"].as_array().map(Vec::len), Some(1));
        assert_eq!(json["models"][0]["name"], "my-model");
        assert_eq!(json["models"][0]["kind"], "vision");
        assert!(json["dir"]
            .as_str()
            .is_some_and(|d| std::path::Path::new(d) == dir));

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The folder lists models; it does not expose the files in it.
    #[tokio::test]
    async fn the_models_endpoint_needs_the_token_like_the_rest() {
        assert_eq!(
            status_of(Some("secret"), "/admin/models", None).await,
            StatusCode::UNAUTHORIZED
        );
    }

    /// With `--ui-dir`, `/` is the app and the API is still there — the point of
    /// serving both on one port.
    #[tokio::test]
    async fn a_ui_directory_replaces_the_banner_and_keeps_the_api() {
        let dir = scratch("ui");
        std::fs::write(
            dir.join("index.html"),
            "<!doctype html><title>Nexllama</title>",
        )
        .expect("index");
        std::fs::create_dir_all(dir.join("assets")).expect("assets");
        std::fs::write(dir.join("assets").join("app.js"), "console.log(1)").expect("asset");

        let app = app_with_dirs(None, None, Some(&dir));

        let res = app.clone().oneshot(probe("/", None)).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let html = String::from_utf8(body_of(res).await).expect("utf8");
        assert!(
            html.contains("<title>Nexllama</title>"),
            "`/` should be the app"
        );

        let res = app
            .clone()
            .oneshot(probe("/assets/app.js", None))
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            StatusCode::OK,
            "built assets are served as they are"
        );

        // A path that is not a file still opens the app, so a bookmark survives.
        let res = app.clone().oneshot(probe("/chat", None)).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        // And the engine is on the same port.
        let res = app.oneshot(probe("/health", None)).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        std::fs::remove_dir_all(&dir).ok();
    }
}
