use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use infer_core::{Engine, EngineInfo, GenStats, LoadConfig};
use tokio::sync::Mutex;

pub struct Loaded {
    pub id: String,
    pub path: PathBuf,
    pub engine: Engine,
    pub info: EngineInfo,
    /// How this model was loaded, kept so it can be loaded again after the idle
    /// reaper frees it (see [`Dormant`]).
    pub config: LoadConfig,
    pub loaded_at: Instant,
    pub last_used: Instant,
    pub n_gpu_layers: u32,
    pub n_ctx: u32,
    pub load_mtp: bool,
    pub mmproj: Option<String>,
    pub draft_model: Option<String>,
    /// Default reasoning mode for this model, from the load request.
    ///
    /// `None` keeps the model's own default. A chat request that does not name
    /// its own `thinking` inherits this, so "never think on this model" is set
    /// once, at load, rather than on every message.
    pub thinking: Option<bool>,
    pub loras: Vec<String>,
    /// Requests being served by this model right now.
    ///
    /// The idle timer alone used to decide when to unload, and `last_used` is
    /// only touched when a request *starts* — so a reply that ran longer than
    /// keep_alive had its model taken out from under it mid-generation.
    pub in_flight: Arc<AtomicUsize>,
    /// Running performance figures, updated after every reply.
    ///
    /// Kept behind a `std` mutex rather than reached through `DaemonState`
    /// because a reply finishes on a blocking thread, which can hold this but
    /// not the async lock guarding the model map.
    pub stats: Arc<std::sync::Mutex<RuntimeStats>>,
}

impl Loaded {
    /// Whether any request is being served by this model at this moment.
    pub fn is_busy(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) > 0
    }
}

/// A model the daemon can load again but is not holding right now.
///
/// The idle reaper moves a freed model here instead of forgetting it, so the
/// next request that names it is served by loading it back rather than failing
/// as unknown. Everything about the model except the engine itself is kept.
#[derive(Clone)]
pub struct Dormant {
    pub id: String,
    pub path: PathBuf,
    pub config: LoadConfig,
    pub info: EngineInfo,
    pub n_gpu_layers: u32,
    pub n_ctx: u32,
    pub load_mtp: bool,
    pub mmproj: Option<String>,
    pub draft_model: Option<String>,
    pub thinking: Option<bool>,
    pub loras: Vec<String>,
}

impl Dormant {
    /// Capture everything about a live model except the weights and contexts.
    pub fn from_loaded(l: &Loaded) -> Self {
        Self {
            id: l.id.clone(),
            path: l.path.clone(),
            config: l.config.clone(),
            info: l.info.clone(),
            n_gpu_layers: l.n_gpu_layers,
            n_ctx: l.n_ctx,
            load_mtp: l.load_mtp,
            mmproj: l.mmproj.clone(),
            draft_model: l.draft_model.clone(),
            thinking: l.thinking,
            loras: l.loras.clone(),
        }
    }
}

/// A speech-synthesis model, as registered by `llama-tts`.
///
/// It has no `Engine` on purpose: the chat engine cannot decode a TTS
/// checkpoint, and the sidecar loads its weights for the duration of one
/// request. What is kept here is the pairing (weights + audio projector) and
/// the settings the sidecar needs, so `/v1/audio/speech` can run it.
pub struct TtsModel {
    pub id: String,
    pub path: PathBuf,
    pub mmproj: PathBuf,
    /// How the model was loaded, so the resident worker can be restarted after
    /// an unload without asking the user to load it again.
    pub config: LoadConfig,
    pub n_gpu_layers: u32,
    pub loaded_at: Instant,
    pub last_used: Instant,
}

/// Keeps a model resident for as long as a request is running.
///
/// Handed out when a request starts and released when the reply is finished,
/// which is what stops the reaper from unloading a model that is busy. It is
/// cloneable because a streamed reply outlives the handler that started it.
pub struct InFlight(Arc<AtomicUsize>);

impl InFlight {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter.clone())
    }
}

impl Clone for InFlight {
    /// A clone is another holder, not another view of the same one: each has to
    /// be released, or the model reads as idle while a stream is still open.
    fn clone(&self) -> Self {
        Self::new(&self.0)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Weight of the newest sample once enough have arrived.
///
/// Low enough that one freak request cannot swing the answer, high enough that
/// a real change shows up within a handful of replies.
const EMA_ALPHA: f64 = 0.2;

/// How many samples to treat as unreliable, and so weight more heavily.
///
/// Applied as `1/n`, the usual bias correction: the first few replies are
/// mostly noise, and letting the very first one anchor the average would make
/// the figure wrong for longer than the warm-up lasts.
const EMA_WARMUP: u64 = 5;

/// One step of an exponential moving average.
fn ema(prev: f64, sample: f64, n: u64) -> f64 {
    let alpha = if n <= EMA_WARMUP {
        1.0 / n as f64
    } else {
        EMA_ALPHA
    };
    prev + alpha * (sample - prev)
}

/// How this model has actually been performing.
///
/// Averages rather than totals: what makes a model feel fast or slow is how it
/// is doing now, and a running total would let one enormous request dominate
/// the answer for the rest of the session.
#[derive(Debug, Clone, Default)]
pub struct RuntimeStats {
    /// Replies completed since this model was loaded.
    pub requests: u64,
    /// Tokens produced since this model was loaded.
    pub tokens: u64,
    /// Smoothed decode rate. Zero until a reply has been timed.
    pub tokens_per_second: f64,
    /// Smoothed time to first token, in milliseconds.
    pub first_token_ms: f64,
    /// Smoothed share of drafted tokens the model confirmed.
    ///
    /// `None` until a reply actually drafted something, which is the only
    /// honest answer for a model that has not tried.
    pub draft_acceptance: Option<f64>,
}

impl RuntimeStats {
    /// Fold one finished reply into the averages.
    pub fn record(&mut self, s: &GenStats) {
        self.requests += 1;
        self.tokens += s.generated_tokens as u64;

        // The first sample has nothing to average with, so it seeds rather than
        // easing up from zero; easing would report a model as slow for the
        // first few replies purely because it started at 0.
        if self.requests == 1 {
            self.tokens_per_second = s.tokens_per_second();
            self.first_token_ms = s.first_token_ms;
        } else {
            self.tokens_per_second =
                ema(self.tokens_per_second, s.tokens_per_second(), self.requests);
            self.first_token_ms = ema(self.first_token_ms, s.first_token_ms, self.requests);
        }

        // Drafting is decided per request. A reply that never proposed anything
        // must not drag the acceptance down as though it had proposed and lost.
        if let Some(rate) = s.draft_acceptance() {
            self.draft_acceptance = Some(match self.draft_acceptance {
                None => rate,
                Some(prev) => ema(prev, rate, self.requests),
            });
        }
    }
}

/// Fold a reply into a model's figures, if there is a slot for them.
///
/// A poisoned lock is dropped rather than propagated: a reply has already been
/// delivered by the time this runs, and failing it for the sake of a statistic
/// would be a worse outcome than not recording one.
pub fn record_stats(slot: Option<&Arc<std::sync::Mutex<RuntimeStats>>>, s: &GenStats) {
    if let Some(st) = slot {
        if let Ok(mut g) = st.lock() {
            g.record(s);
        }
    }
}

pub struct DaemonState {
    pub models: HashMap<String, Loaded>,
    /// Speech models registered for `llama-tts`. Separate from `models`
    /// because they have no chat engine to hold.
    pub tts: HashMap<String, TtsModel>,
    /// Models that were loaded and then freed, remembered so a later request can
    /// load them again rather than fail. Only the config and metadata survive.
    pub dormant: HashMap<String, Dormant>,
    pub default_model: Option<String>,
    /// Zero means keep every model resident until explicitly unloaded.
    pub keep_alive: Duration,
    pub base_cfg: LoadConfig,
}

impl DaemonState {
    /// Start serving a request: refresh the idle timer and hold the model.
    ///
    /// Returns `None` only if the model is gone, which the caller has already
    /// ruled out by resolving an id.
    pub fn begin(&mut self, id: &str) -> Option<InFlight> {
        let l = self.models.get_mut(id)?;
        l.last_used = Instant::now();
        Some(InFlight::new(&l.in_flight))
    }

    pub fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.models.keys().chain(self.tts.keys()).cloned().collect();
        ids.sort();
        ids
    }

    /// Resolve which model a request refers to, falling back to the only model
    /// of the wanted class.
    ///
    /// An exact name wins when it is loaded (or remembered) and is the right
    /// class. A name that matches nothing falls back to the sole model of that
    /// class, so a client holding a stale name — an agent configured before the
    /// desktop app swapped the loaded model — is still served rather than
    /// refused. Two or more models of the class make the choice ambiguous, and
    /// the caller is told to name one.
    pub fn resolve_class(&self, requested: Option<&str>, class: &str) -> Option<String> {
        let of_that_class = |id: &str| -> bool {
            self.models
                .get(id)
                .map(|l| l.info.model_class == class)
                .or_else(|| self.dormant.get(id).map(|d| d.info.model_class == class))
                .or_else(|| self.tts.get(id).map(|_| class == "tts"))
                .unwrap_or(false)
        };
        if let Some(id) = requested.filter(|m| !m.trim().is_empty()) {
            if of_that_class(id) {
                return Some(id.to_string());
            }
        }
        let mut matches: Vec<String> = self
            .models
            .iter()
            .filter(|(_, l)| l.info.model_class == class)
            .map(|(k, _)| k.clone())
            .chain(
                self.dormant
                    .iter()
                    .filter(|(_, d)| d.info.model_class == class)
                    .map(|(k, _)| k.clone()),
            )
            .collect();
        // TTS models are registered separately and never go dormant: the
        // sidecar keeps nothing resident, so there is nothing to release.
        if class == "tts" {
            matches.extend(self.tts.keys().cloned());
        }
        let mut matches = matches.into_iter();
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    }
}

/// The `auto` alias's policy, set by the app over loopback.
///
/// `auto` is a routing strategy, not a model: when `enabled`, a request naming
/// `auto` runs on the local model when it can and falls back to the cloud when
/// it cannot. When disabled, `auto` is neither listed nor resolved.
#[derive(Clone)]
pub struct Routing {
    pub enabled: bool,
    /// `"local"` (the default) or `"cloud"`.
    pub prefer: String,
}

impl Default for Routing {
    fn default() -> Self {
        Self {
            enabled: false,
            prefer: "local".to_string(),
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub inner: Arc<Mutex<DaemonState>>,
    /// Ids whose weights are being loaded right now.
    ///
    /// The daemon binds its port before it loads a startup model, so for minutes
    /// the library shows an empty service while a 33 GB checkpoint is coming up
    /// behind it — and a click on Load in that window would start a *second*
    /// copy. Two copies do not share weights, they share the card. Kept outside
    /// `inner` so the set can be read without the model lock, and released from
    /// a `Drop` so a failed or cancelled load cannot leave it stuck.
    pub loading: Arc<std::sync::Mutex<HashSet<String>>>,
    /// One load at a time.
    ///
    /// Two loads for different checkpoints — a startup model the daemon is
    /// bringing up, and a click on another row — both fit-check against the same
    /// free memory and both proceed, which puts 55 GB of weights on a 48 GB card
    /// and kills the process inside CUDA. Loads are minutes long and a machine
    /// has one card, so serialising them costs nothing and removes the race.
    pub load_lock: Arc<tokio::sync::Mutex<()>>,
    /// Configured cloud providers, with their keys. Independent of `inner` so a
    /// request that routes to a cloud provider never contends with (or holds)
    /// the model lock while its upstream call is in flight.
    pub cloud: crate::cloud::Registry,
    /// The `auto` alias's policy: whether it is on, and its preference
    /// (`"local"` or `"cloud"`). Set by the app over loopback.
    pub routing: Arc<std::sync::RwLock<Routing>>,
    /// Shared HTTP client for cloud proxying: one connection pool, reused.
    pub client: reqwest::Client,
    /// Folder `GET /admin/models` lists, when the daemon was pointed at one.
    ///
    /// Separate from the models that are *loaded* here: those arrive by path
    /// (`--model`, `POST /admin/load`) and are the engine's business. This is
    /// the library folder a browser UI or the desktop app browses, which is why
    /// it is optional — a daemon that was handed models by path has no folder to
    /// list and says so instead of inventing one.
    pub models_dir: Option<Arc<PathBuf>>,
    /// The `llama-tts` executable that serves `/v1/audio/speech`.
    ///
    /// `None` when it was not found beside the daemon: speech then answers with
    /// the path it looked for instead of pretending the model is the problem.
    pub tts_bin: Option<PathBuf>,
    /// The resident speech worker. Unlike `tts_bin`, this process loads the
    /// model once and keeps it until the TTS model is unloaded.
    pub tts_worker: Arc<crate::tts::TtsWorker>,
    /// Serialises speech runs. Each one loads the weights in the sidecar, and
    /// two at once on one GPU is slower than the queue, not faster.
    pub tts_lock: Arc<tokio::sync::Mutex<()>>,
    /// HuggingFace transfers started over HTTP, and their progress reports.
    pub hub: Arc<crate::hub::HubState>,
    /// Measured-tuning jobs. Outside `inner` because a sweep runs on its own
    /// thread and never touches the model lock; only its own status changes.
    pub tunes: Arc<crate::tune::TuneRegistry>,
    /// The `llama-server` executable this daemon may host, when it was given
    /// one. `None` means every request is answered by this process.
    pub server_exe: Option<PathBuf>,
    /// Slots the hosted server serves at once.
    pub server_parallel: u32,
    /// The hosted server, when one is running.
    ///
    /// Behind its own lock rather than `inner`: a chat request only needs to
    /// know *whether* it is up and where, and must not wait for a model load to
    /// find that out.
    pub server: Arc<tokio::sync::Mutex<Option<crate::server_mode::ServerProc>>>,
    /// Whether a loopback caller must present the token too.
    ///
    /// Off by default: the token exists to keep the *network* out, and a local
    /// process that can already read the model files is not the threat it
    /// guards against. `host.docker.internal` counts as local, because Docker
    /// Desktop proxies container traffic over loopback.
    pub require_token_local: bool,
}

impl AppState {
    pub fn new(keep_alive: Duration, base_cfg: LoadConfig) -> Self {
        Self {
            cloud: Arc::new(std::sync::RwLock::new(Vec::new())),
            routing: Arc::new(std::sync::RwLock::new(Routing::default())),
            // One pooled client for every upstream call: a reused connection
            // skips the TCP + TLS handshake that otherwise adds a beat to the
            // first token of each cloud reply. `tcp_nodelay` keeps small SSE
            // chunks from being held back by Nagle.
            client: reqwest::Client::builder()
                .tcp_nodelay(true)
                .tcp_keepalive(Duration::from_secs(60))
                .pool_max_idle_per_host(8)
                .pool_idle_timeout(Duration::from_secs(300))
                .build()
                .unwrap_or_default(),
            models_dir: None,
            tts_bin: None,
            tts_worker: Arc::new(crate::tts::TtsWorker::new(None)),
            tts_lock: Arc::new(tokio::sync::Mutex::new(())),
            hub: Arc::new(crate::hub::HubState::new()),
            tunes: Arc::new(crate::tune::TuneRegistry::default()),
            server_exe: None,
            server_parallel: 4,
            server: Arc::new(tokio::sync::Mutex::new(None)),
            require_token_local: false,
            loading: Arc::new(std::sync::Mutex::new(HashSet::new())),
            load_lock: Arc::new(tokio::sync::Mutex::new(())),
            inner: Arc::new(Mutex::new(DaemonState {
                models: HashMap::new(),
                tts: HashMap::new(),
                dormant: HashMap::new(),
                default_model: None,
                keep_alive,
                base_cfg,
            })),
        }
    }

    /// Point `GET /admin/models` at a folder. Left unset for a daemon given
    /// models by path.
    pub fn with_models_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.models_dir = dir.map(Arc::new);
        self
    }

    /// Point speech synthesis at a particular `llama-tts` executable.
    pub fn with_tts_bin(mut self, bin: Option<PathBuf>) -> Self {
        self.tts_bin = bin;
        self
    }

    /// Point the resident speech worker at a particular executable.
    pub fn with_tts_worker_bin(mut self, bin: Option<PathBuf>) -> Self {
        self.tts_worker = Arc::new(crate::tts::TtsWorker::new(bin));
        self
    }

    /// Allow hosting a `llama-server` child process for multi-user serving.
    ///
    /// `None` keeps every request on this process's own decode loop, which is
    /// the desktop shape: one caller at a time.
    pub fn with_server(mut self, exe: Option<PathBuf>, parallel: u32) -> Self {
        self.server_exe = exe;
        self.server_parallel = parallel.max(1);
        self
    }

    /// Make loopback callers present the token as well.
    pub fn with_require_token_local(mut self, required: bool) -> Self {
        self.require_token_local = required;
        self
    }

    /// Hand out a model's performance slot.
    ///
    /// Kept apart from [`DaemonState::begin`] because a caller may want the
    /// figures without starting a request, and because the caller that records
    /// them runs on a blocking thread — which can hold the returned `std`
    /// mutex, but not the async one this takes.
    pub async fn runtime_stats(&self, id: &str) -> Option<Arc<std::sync::Mutex<RuntimeStats>>> {
        let guard = self.inner.lock().await;
        guard.models.get(id).map(|l| l.stats.clone())
    }

    /// Claim the load slot for `id`, or `None` if it is already being loaded.
    ///
    /// The returned guard releases the slot when it goes out of scope, so every
    /// exit from a load — success, engine error, early refusal — frees it
    /// without a matching release call at each one.
    pub fn begin_load(&self, id: &str) -> Option<LoadSlot> {
        {
            let mut set = self.loading.lock().unwrap_or_else(|e| e.into_inner());
            if !set.insert(id.to_string()) {
                return None;
            }
        }
        Some(LoadSlot {
            set: self.loading.clone(),
            id: id.to_string(),
        })
    }

    /// Whether `id` is being loaded by someone else at this moment.
    pub fn is_loading(&self, id: &str) -> bool {
        self.loading
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(id)
    }

    /// Every id with a load in progress, sorted.
    ///
    /// Reported by `/health` so a caller — the desktop app, a script — can tell
    /// "nothing is loaded" from "something is still coming up".
    pub fn loading_now(&self) -> Vec<String> {
        let set = self.loading.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids: Vec<String> = set.iter().cloned().collect();
        ids.sort();
        ids
    }
}

/// The claim on an id's load slot, released when the load ends.
pub struct LoadSlot {
    set: Arc<std::sync::Mutex<HashSet<String>>>,
    id: String,
}

impl Drop for LoadSlot {
    fn drop(&mut self) {
        if let Ok(mut set) = self.set.lock() {
            set.remove(&self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(tokens: usize, gen_ms: f64, ttft: f64) -> GenStats {
        GenStats {
            generated_tokens: tokens,
            gen_ms,
            first_token_ms: ttft,
            ..Default::default()
        }
    }

    /// Two loads of one id must not both start: they would need two copies of
    /// the same weights on the same card. The slot also has to come back when a
    /// load ends, however it ends.
    #[test]
    fn a_load_slot_is_exclusive_and_released_on_drop() {
        let st = AppState::new(Duration::ZERO, LoadConfig::new(""));
        let first = st.begin_load("qwen").expect("first claim wins");
        assert!(st.is_loading("qwen"));
        assert_eq!(st.loading_now(), ["qwen"]);
        assert!(
            st.begin_load("qwen").is_none(),
            "a second load of the same id has to wait, not start"
        );
        drop(first);
        assert!(!st.is_loading("qwen"));
        assert!(st.begin_load("qwen").is_some(), "the slot is reusable");
    }

    #[test]
    fn the_first_reply_seeds_rather_than_easing_up_from_zero() {
        let mut s = RuntimeStats::default();
        s.record(&reply(100, 1000.0, 50.0));
        assert_eq!((s.requests, s.tokens), (1, 100));
        assert_eq!(s.tokens_per_second, 100.0);
        assert_eq!(s.first_token_ms, 50.0);
        // Nothing drafted, so there is no rate to report.
        assert_eq!(s.draft_acceptance, None);
    }

    #[test]
    fn a_reply_that_never_drafted_does_not_count_as_rejected() {
        let mut s = RuntimeStats::default();
        s.record(&reply(10, 100.0, 5.0));
        s.record(&reply(10, 100.0, 5.0));
        assert_eq!(s.requests, 2);
        // Reporting 0 here would claim every draft had been rejected, when in
        // fact no draft was ever proposed.
        assert_eq!(s.draft_acceptance, None);
    }

    #[test]
    fn acceptance_moves_toward_a_new_sample_without_jumping() {
        let mut s = RuntimeStats::default();
        // Every draft rejected.
        s.record(&GenStats {
            draft_tokens: 4,
            accepted_draft_tokens: 0,
            ..Default::default()
        });
        assert_eq!(s.draft_acceptance, Some(0.0));

        // Every draft confirmed. The average has to rise toward it, not become
        // it: one good reply does not erase a bad one.
        s.record(&GenStats {
            draft_tokens: 4,
            accepted_draft_tokens: 4,
            ..Default::default()
        });
        let rate = s
            .draft_acceptance
            .expect("acceptance set by a drafting reply");
        assert!(rate > 0.0 && rate < 1.0, "expected smoothing, got {rate}");
    }
}
