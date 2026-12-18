<script>
import { onMount, onDestroy } from 'svelte';
import { daemon, setDaemonPort } from '../lib/api.js';
import { t } from '../lib/i18n.js';
import { invoke, listen, hasTauri, pickFolder, openExternal } from '../lib/tauri.js';
import { CLOUD_CATALOG, catalogById } from '../lib/cloudCatalog.js';
import {
  startDaemon as daemonStart,
  stopDaemon as daemonStop,
  restartDaemon as daemonRestart,
} from '../lib/daemonctl.js';

// Load parameters. They are edited here because this is where they are used;
// on the desktop they are also written into the app settings, which is where
// the daemon picks them up from when it is spawned.
const advDefaults = {
  nGpuLayers: 999,
  // 0 = auto: the daemon sizes the context to the machine (llama.cpp's own fit)
  // and caps it at the model's training length, so it is not too small to hold a
  // prompt nor large enough to exhaust VRAM.
  nCtx: 0,
  nBatch: 2048,
  nUbatch: 512,
  mainGpu: 0,
  threads: 0,
  threadsBatch: 0,
  loadMode: 'auto',
  useMlock: false,
  flashAttn: 'auto',
  kvCache: 'q8_0',
  offloadKqv: true,
  ropeFreqBase: 0,
  ropeFreqScale: 0,
  // Reuse the KV of a shared prefix across turns. On by default (verified by
  // prefix_check); ignored while a drafter is loaded.
  prefixCache: true,
  // Reload a resident model by itself when a load setting changes and the model
  // is idle. Off by default: a reload stops the model for the better part of a
  // minute, so it is a choice, not a surprise.
  autoApplyLoad: false,
  // Let a reasoning model think before answering. On by default; off makes the
  // reply start on the answer. A per-model setting, applied to every chat with
  // this model unless a request names its own.
  thinking: true,
  // MTP draft tokens per round (llama.cpp's --spec-draft-n-max). 0 leaves the
  // engine default (2). Higher drafts further ahead at a lower acceptance rate;
  // worth raising for models where the head is accurate.
  draftNMax: 0,
};
const LOAD_KEY = 'nexllama.load';

let adv = $state({ ...advDefaults });
let status = $state({ models: [], default_model: null });
let error = $state('');
let notice = $state('');
let busy = $state('');
let loadingPath = $state('');
// Which drafter to load is a choice, because the engine takes exactly one: the
// bundled MTP head or a side-mounted draft file, never both. "auto" prefers the
// side-mounted file — a published DFlash/EAGLE checkpoint is the drafter
// someone made for this exact model — and falls back to the head.
let drafter = $state({});

// Whether to load the bundled MTP head. The engine takes exactly one drafter,
// so choosing the side-mounted file means *not* loading the head — returning
// `true` here for the "draft" choice is what made a DFlash selection load MTP.
function wantMtp(b) {
  const choice = drafter[b.name] ?? 'auto';
  if (choice === 'mtp') return b.mtp === true;
  if (choice === 'draft') return false;
  if (choice === 'none') return false;
  // Auto: prefer the bundled head when the side file is another MTP head — the
  // bundled one shares the target's own weights instead of re-reading a copy.
  // A side DFlash/EAGLE checkpoint is the better drafter, so it wins there.
  if (b.mtp && (b.draft == null || b.draft_kind === 'MTP')) return true;
  return false;
}

const draftLabel = (b) => b.draft_kind ?? 'draft';

// What to call the drafter a loaded model actually uses, from the draft file's
// name. `info.mtp` is a property of the GGUF — "ships a head" — and says
// nothing about which drafter a reply came from.
const kindOf = (p) => {
  const n = String(p).toLowerCase();
  return n.includes('dflash')
    ? 'DFlash'
    : n.includes('eagle')
      ? 'EAGLE-3'
      : n.includes('mtp') || n.includes('nextn')
        ? 'MTP'
        : 'draft';
};

let query = $state('');
// Restricting a search to one author is the difference between hundreds of
// repos of uneven quality and a list worth reading. Empty means "anywhere".
let author = $state('');
let authors = $state([]);
let searching = $state(false);
let results = $state([]);
// A long search once lived on screen until the next search replaced it; being
// able to fold it away is how the rest of the page gets its room back.
let resultsOpen = $state(true);
let activeRepo = $state('');
let files = $state([]);
let loadingFiles = $state(false);
let downloading = $state('');
// The repository the running download belongs to. The pause and cancel
// commands address a transfer by repository *and* filename, so this has to be
// remembered: `activeRepo` may have moved on to another search by the time the
// button is clicked.
let downloadingRepo = $state('');
let progress = $state({ downloaded: 0, total: 0 });
// Bytes already on disk that this transfer resumed from, or null when it began
// from zero. Read off the first progress event, and used to say so in the UI.
let resumedFrom = $state(null);
let lastDownloaded = $state('');
let localModels = $state([]);
// The inference service the models run on. It used to live on the Settings
// page, but starting it is the first thing this page needs, so it lives here.
let daemonInfo = $state({ running: false, port: 15656, backend: 'cpu' });
let daemonBusy = $state(false);

// Measured tuning. A sweep unloads the resident model and owns the GPU while
// it runs, so there is at most one job on screen at a time and the page polls
// it instead of holding a request open.
let tune = $state({ job: null, status: null, busy: false, error: '', applied: '' });
let tuneSort = $state('decode');
// One menu at a time, positioned in viewport coordinates. The model list has a
// capped height and its own scrollbar, so a menu rendered inside a row would be
// clipped exactly when the row is near the bottom.
let tuneMenu = $state(null);
const tuneOutcome = $derived(
  tune.status?.status?.outcome ?? tune.status?.status?.partial ?? null,
);
const tuneRows = $derived(tuneOutcome?.measurements ?? []);
const tuneSkipped = $derived(tuneOutcome?.skipped ?? []);
const tunePhase = $derived(tune.status?.status?.phase ?? '');

function tuneScore(r) {
  switch (tuneSort) {
    case 'prefill':
      return r.prefill_tokens_per_second;
    case 'acceptance':
      return r.draft_acceptance ?? 0;
    case 'balanced':
      return r.tokens_per_second + r.prefill_tokens_per_second / 200 + (r.draft_acceptance ?? 0) * 20;
    default:
      return r.tokens_per_second;
  }
}

const tuneRowsSorted = $derived([...tuneRows].sort((a, b) => tuneScore(b) - tuneScore(a)));

// Chat models first, then everything a user might keep for attachments later;
// the classes that cannot generate sit at the bottom where the Load button is
// clearly not for talking to.
const classRank = (b) =>
  ({ vision: 1, asr: 2, llm: 3, speculative: 4, tts: 5, embedding: 6, rerank: 7 }[b.kind] ??
    4);
const orderedModels = $derived([...localModels].sort((a, b) => classRank(a) - classRank(b)));

// Everything the service knows about, resident or not. A model that was
// released to make room for another of its kind is still listed here: it is one
// step away from running again, and hiding it would make the list claim fewer
// models than the user loaded.
const loadedModels = $derived(
  (status.models ?? []).filter((m) => !m.cloud && m.loaded !== false),
);

// A library row is one bundle; the daemon may know it by the main file's path
// or by its display name. Either match means "already in memory", so the
// library must not offer a second load of it.
function isBundleLoaded(b) {
  return (status.models ?? []).some(
    (m) =>
      m.loaded !== false &&
      !m.cloud &&
      (m.path === b.main || m.id === b.name),
  );
}
let modelsDir = $state('');

let hydrated = false;
async function loadAdv() {
  let stored = null;
  if (hasTauri) {
    try {
      stored = await invoke('get_settings');
    } catch {
      /* ignore */
    }
  } else {
    try {
      stored = JSON.parse(localStorage.getItem(LOAD_KEY) ?? 'null');
    } catch {
      /* ignore */
    }
  }
  if (!stored) return;
  const picked = {};
  for (const k of Object.keys(advDefaults)) {
    if (stored[k] !== undefined && stored[k] !== null) picked[k] = stored[k];
  }
  // The effect below may flush before or after this assignment depending on the
  // platform path; dropping the flag here makes the run it causes count as the
  // load rather than as an edit, either way round.
  hydrated = false;
  adv = { ...advDefaults, ...picked };
}

let saveTimer;
$effect(() => {
  JSON.stringify(adv); // touch every field, so a keystroke anywhere retriggers
  if (!hydrated) {
    // The first run is the initial state, and the run right after a load is
    // the load itself — neither is a user edit.
    hydrated = true;
    return;
  }
  clearTimeout(saveTimer);
  saveTimer = setTimeout(persistAdv, 400);
});

function persistAdv() {
  if (hasTauri) {
    // The daemon is spawned with whatever is in this file, so the two have to
    // agree. Re-read first: the settings file holds keys this page does not own.
    invoke('get_settings')
      .then((s) => invoke('set_settings', { settings: { ...(s ?? {}), ...adv } }))
      .catch(() => {});
  } else {
    localStorage.setItem(LOAD_KEY, JSON.stringify(adv));
  }
}

async function refreshModelsDir() {
  if (!hasTauri) return;
  try {
    modelsDir = await invoke('models_dir_cmd');
  } catch {
    /* ignore */
  }
}

async function openFolder() {
  try {
    await invoke('open_models_dir');
  } catch (e) {
    error = String(e);
  }
}

async function selectFolder() {
  const dir = await pickFolder($t('settings.selectFolder'));
  if (!dir) return;
  try {
    const s = await invoke('get_settings');
    await invoke('set_settings', { settings: { ...s, modelsDir: dir } });
    await refreshModelsDir();
    await loadLocal();
  } catch (e) {
    error = String(e);
  }
}

// A daemon that is not listening fails every call the same way, and the raw
// browser text for it says nothing about what to do. Everything else is worth
// showing verbatim, because the daemon writes real sentences into it.
function describeError(e) {
  // Our own timeout, from `api.js`: whichever call it was, the sentence says how
  // long it waited and that the wait is what failed.
  if (e?.timedOut) return $t('models.requestTimeout', { secs: e.timeoutSecs });
  if (e instanceof TypeError && String(e).includes('fetch')) {
    // The address is what separates "nothing is running" from "it is running
    // somewhere else": the sentence names the port the app expects, and this
    // names the one it actually tried.
    return `${$t('models.daemonDown')} (${daemon.base})`;
  }
  return String(e);
}

async function refresh() {
  try {
    status = await daemon.status();
    error = '';
  } catch (e) {
    // A poll that fails while a model is loading is a poll that timed out, not
    // a service that is down: the load itself has the port, and the panel would
    // otherwise report "not connected" over the top of a load that is about to
    // succeed. Only a quiet poll is worth telling the user about.
    if (!busy) error = describeError(e);
  }
}

async function refreshDaemon() {
  if (!hasTauri) return;
  try {
    daemonInfo = await invoke('daemon_status');
    // The daemon's own port, not the stored setting: see `setDaemonPort`.
    setDaemonPort(daemonInfo.running ? daemonInfo.port : null);
  } catch (e) {
    error = String(e);
  }
}

// Loading a model is a call to the daemon, so the service has to be up first.
// Starting it here is what makes Load work from a cold app; a start the app
// refuses — an exposed bind address with no access token — comes back as its
// own sentence rather than as a port nobody answers on.
async function ensureDaemon() {
  if (!hasTauri) return;
  await refreshDaemon();
  if (!daemonInfo.running) await daemonStart();
  await refreshDaemon();
}

// The header's Refresh covers the whole page: the loaded models and the service
// they run on. One button that refreshes everything beats two that differ by
// which card they sit in.
async function refreshAll() {
  await refresh();
  await refreshDaemon();
}

async function startDaemon() {
  daemonBusy = true;
  error = '';
  try {
    await daemonStart();
    await refreshDaemon();
    await refresh();
  } catch (e) {
    error = String(e);
  } finally {
    daemonBusy = false;
  }
}

async function stopDaemon() {
  daemonBusy = true;
  try {
    await daemonStop();
    await refreshDaemon();
    await refresh();
  } catch (e) {
    error = String(e);
  } finally {
    daemonBusy = false;
  }
}

async function restartDaemon() {
  daemonBusy = true;
  error = '';
  try {
    await daemonRestart();
    await refreshDaemon();
    await refresh();
  } catch (e) {
    error = String(e);
  } finally {
    daemonBusy = false;
  }
}

async function loadLocal() {
  // In a browser there is no folder picker and no local disk to read: the
  // library is whatever the daemon was pointed at with `--models-dir`, read with
  // the same `model-index` rules the app's own command uses. One code path for
  // "what is installed" is the point — two would drift.
  if (!hasTauri) {
    try {
      const listing = await daemon.localModels();
      localModels = listing?.models ?? [];
      modelsDir = listing?.dir ?? null;
      error = '';
    } catch (e) {
      localModels = [];
      error = describeError(e);
    }
    return;
  }
  try {
    localModels = await invoke('list_local_models');
  } catch (e) {
    // An empty library and a read failure look identical from the outside.
    // Saying nothing turns "no models yet" into "where did everything go".
    error = String(e);
  }
}

// Embedding, rerank, ASR and TTS pick their own small context on the daemon.
// The advanced panel's chat context must not be sent for them or shown as a
// pending change on their loaded rows.
function selfSizedContext(kind) {
  return kind === 'asr' || kind === 'tts' || kind === 'embedding' || kind === 'rerank';
}

function loadedKind(m) {
  const cls = m.info?.model_class;
  if (cls === 'tts' || cls === 'embedding' || cls === 'rerank' || cls === 'asr') return cls;
  if (m.info?.audio && !m.info?.vision) return 'asr';
  return m.info?.vision ? 'vision' : 'llm';
}

function loadBody(path, kind) {
  return {
    model: path,
    n_gpu_layers: Number(adv.nGpuLayers),
    n_ctx: selfSizedContext(kind) ? 0 : Number(adv.nCtx),
    n_batch: Number(adv.nBatch),
    n_ubatch: Number(adv.nUbatch),
    main_gpu: Number(adv.mainGpu),
    threads: Number(adv.threads),
    threads_batch: Number(adv.threadsBatch),
    load_mode: adv.loadMode,
    use_mlock: adv.useMlock,
    flash_attn: adv.flashAttn,
    cache_type_k: adv.kvCache,
    cache_type_v: adv.kvCache,
    offload_kqv: adv.offloadKqv,
    rope_freq_base: Number(adv.ropeFreqBase),
    rope_freq_scale: Number(adv.ropeFreqScale),
    prefix_cache: adv.prefixCache === true,
    thinking: adv.thinking !== false,
  };
}

// Smart Fit. The daemon measures the checkpoint against what llama.cpp reports
// about this machine — the same helper llama-cli uses — so these are not guesses
// about layer sizes. Nothing is applied to the form unless the user asks.
let fitReport = $state(null);
let fitBusy = $state('');

async function checkFit(b) {
  if (!b?.main || busy || fitBusy) return;
  fitBusy = b.main;
  error = '';
  try {
    await ensureDaemon();
    const r = await daemon.fit({
      model: b.main,
      n_ctx: selfSizedContext(b.kind) ? 0 : Number(adv.nCtx),
    });
    fitReport = { path: b.main, ...r };
  } catch (e) {
    error = describeError(e);
  } finally {
    fitBusy = '';
  }
}

function adoptFit() {
  if (!fitReport) return;
  if (fitReport.suggested_gpu_layers != null) {
    adv.nGpuLayers = String(fitReport.suggested_gpu_layers);
  }
  if (fitReport.suggested_ctx != null) {
    adv.nCtx = String(fitReport.suggested_ctx);
  }
  notice = $t('models.fitAdopted');
}

async function loadBundle(b) {
  if (!b?.main || busy) return;
  busy = 'load';
  loadingPath = b.main;
  error = '';
  notice = '';
  // Who is answering before the load, so a crash can be told from a refusal.
  const before = await daemon.health().catch(() => null);
  try {
    await ensureDaemon();
    const body = loadBody(b.main, b.kind);
    if (b.projector) body.mmproj = b.projector;
    if ((drafter[b.name] ?? 'auto') === 'none') {
      // Load the model alone: no head, no side file.
      body.load_mtp = false;
    } else if (wantMtp(b)) {
      body.load_mtp = true;
    } else {
      body.load_mtp = false;
      if (b.draft) body.draft_model = b.draft;
    }
    // Draft length, on whichever drafter this load uses: the bundled head reads
    // `mtp_n_max`, a side checkpoint reads `draft_n_max`. Sending `mtp_n_max` for
    // a side checkpoint would turn the bundled head on as well.
    const draftN = Number(adv.draftNMax);
    if (draftN > 0) {
      if (body.load_mtp) body.mtp_n_max = draftN;
      else if (body.draft_model) body.draft_n_max = draftN;
    }
    if (b.loras?.length) body.lora = b.loras;
    const res = await daemon.load(body);
    if (res?.notes?.length) notice = res.notes.join('; ');
    await refresh();
    await persistAutoLoad();
  } catch (e) {
    // A load that dies at the transport layer may have taken the process with
    // it: a native crash answers nothing at all, and the app brings the daemon
    // back, so the port answers again by the time the panel looks — a changed
    // pid is what is left of the crash. "Not connected" there sends the search
    // at ports and versions instead of at the model.
    const after = await daemon.health().catch(() => null);
    const replaced = before?.pid != null && after?.pid !== before.pid;
    error = replaced ? $t('models.crashedDuringLoad') : describeError(e);
  } finally {
    busy = '';
    loadingPath = '';
  }
}

// What a load bakes in. Everything else on this page is per request, so a
// change to it needs no reload.
const LOAD_FIELDS = [
  ['nGpuLayers', 'n_gpu_layers', Number],
  ['nCtx', 'n_ctx', Number],
  ['nBatch', 'n_batch', Number],
  ['nUbatch', 'n_ubatch', Number],
  ['mainGpu', 'main_gpu', Number],
  ['threads', 'n_threads', (v) => Number(v) || null],
  ['threadsBatch', 'n_threads_batch', (v) => Number(v) || null],
  ['loadMode', 'load_mode', String],
  ['useMlock', 'use_mlock', (v) => v === true],
  ['flashAttn', 'flash_attn', String],
  ['kvCache', 'cache_type_k', String],
  ['offloadKqv', 'offload_kqv', (v) => v !== false],
  ['ropeFreqBase', 'rope_freq_base', Number],
  ['ropeFreqScale', 'rope_freq_scale', Number],
  ['prefixCache', 'prefix_cache', (v) => v !== false],
];

// So the marker can name what is waiting instead of only counting it.
const LOAD_LABELS = {
  nGpuLayers: 'models.gpuLayers',
  nCtx: 'models.context',
  nBatch: 'settings.nBatch',
  nUbatch: 'settings.nUbatch',
  mainGpu: 'settings.mainGpu',
  threads: 'settings.threads',
  threadsBatch: 'settings.threadsBatch',
  loadMode: 'settings.loadMode',
  useMlock: 'settings.useMlock',
  flashAttn: 'settings.flashAttn',
  kvCache: 'settings.kvCache',
  offloadKqv: 'settings.offloadKqv',
  ropeFreqBase: 'settings.ropeFreqBase',
  ropeFreqScale: 'settings.ropeFreqScale',
  prefixCache: 'settings.prefixCache',
};

/// The settings that differ between this page and the running instance.
///
/// The daemon reports what it loaded; a change to any of these takes effect on
/// the next load only. Naming them on the card is what turns "I changed it and
/// nothing happened" into one click.
function pendingLoadChanges(m) {
  const cfg = m?.config;
  if (!cfg) return [];
  const out = [];
  for (const [ui, key, norm] of LOAD_FIELDS) {
    // 0 asks the daemon to size the context, so the value it resolved to is
    // not something the user changed. Encoders and speech are self-sized, so
    // the chat context never applies to them.
    if (ui === 'nCtx' && (!Number(adv.nCtx) || selfSizedContext(loadedKind(m)))) continue;
    const mine = norm(adv[ui]);
    const theirs = cfg[key];
    const differs =
      typeof mine === 'number' || typeof theirs === 'number'
        ? Number(mine) !== Number(theirs)
        : mine !== theirs;
    if (differs) out.push($t(LOAD_LABELS[ui]));
  }
  return out;
}

/// Reload a resident model with the settings currently on this page.
function reloadModel(m) {
  if (!m?.path) return;
  loadBundle({
    name: m.id,
    main: m.path,
    projector: m.mmproj ?? null,
    draft: m.draft_model ?? null,
    mtp: m.info?.mtp === true,
    kind: loadedKind(m),
  });
}

// Auto-apply, when the user asked for it.
//
// The rules are deliberately conservative: never while a reply is streaming,
// never while the page is busy with another load, and only once per distinct
// change set — a reload that fails (out of memory, say) must not turn into a
// loop that keeps trying.
let autoApplyTimer;
let autoApplied = '';

$effect(() => {
  if (adv.autoApplyLoad !== true) return;
  if (busy !== '' || tune.busy) return;
  for (const m of status.models ?? []) {
    if (m.cloud || m.loaded === false || !m.config) continue;
    const pending = pendingLoadChanges(m);
    if (pending.length === 0) continue;
    // A model that answered a request in the last few seconds is in use; a
    // reload would cut the next turn off mid-flight.
    if ((m.idle_secs ?? 0) < 5) return;
    const signature = `${m.id}:${pending.join(',')}`;
    if (signature === autoApplied) return;
    autoApplied = signature;
    clearTimeout(autoApplyTimer);
    autoApplyTimer = setTimeout(() => reloadModel(m), 1200);
    return;
  }
});

/// Remember the local models that are loaded, so a restart (or an update) brings
/// the same ones back up. Clearing the last one clears the list.
async function persistAutoLoad() {
  if (!hasTauri) return;
  try {
    const s = await invoke('get_settings');
    // Only a bundle's own weights are remembered. A companion file that was
    // once loaded as a model must not come back on the next launch beside the
    // real one.
    const mains = new Set(localModels.map((b) => b.main).filter(Boolean));
    const loaded = (status.models ?? [])
      .filter((m) => !m.cloud && m.loaded !== false && m.path)
      .map((m) => m.path)
      .filter((p) => mains.size === 0 || mains.has(p));
    // Never erase the list because nothing happens to be resident: a poll taken
    // during a restart, or a model that has been released to make room, would
    // otherwise leave the next launch with nothing to load.
    if (loaded.length === 0) return;
    s.autoLoad = loaded;
    await invoke('set_settings', { settings: s });
  } catch {
    /* remembering is best-effort; a failure must not disturb the load */
  }
}

const tuneSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/// Open the tuning launcher under its button, or above it when the list is
/// scrolled to the bottom of the window.
function toggleTuneMenu(e, m) {
  // The window click handler closes the menu; without stopping the click here
  // it would close the menu in the same tick it opened.
  e.stopPropagation();
  if (tuneMenu?.model?.id === m.id) {
    tuneMenu = null;
    return;
  }
  const r = e.currentTarget.getBoundingClientRect();
  const width = 300;
  const height = 150;
  const openUp = window.innerHeight - r.bottom < height + 16;
  const top = openUp ? r.top - height - 6 : r.bottom + 6;
  tuneMenu = {
    model: m,
    left: Math.max(12, Math.min(r.right - width, window.innerWidth - width - 12)),
    // A row can sit half past the fold; the menu still has to land somewhere
    // the user can see and click.
    top: Math.max(12, Math.min(top, window.innerHeight - height - 12)),
  };
}

function pickTune(m, depth) {
  tuneMenu = null;
  startTune(m, depth);
}

async function startTune(m, depth = 'quick') {
  if (tune.busy || busy) return;
  if (!window.confirm($t('models.tuneConfirm', { model: m.id }))) return;
  tune.busy = true;
  tune.error = '';
  tune.job = null;
  tune.status = null;
  tune.applied = '';
  try {
    await ensureDaemon();
    const job = await daemon.tuneStart(m.id, depth);
    tune.job = job;
    // The daemon released every resident model before the sweep started, so
    // the list now shows what is dormant rather than loaded.
    await refresh();
    await pollTune(job.id);
  } catch (e) {
    tune.error = describeError(e);
  } finally {
    tune.busy = false;
  }
}

async function pollTune(id) {
  while (tune.job?.id === id) {
    try {
      const status = await daemon.tuneStatus(id);
      tune.status = status;
      if (status?.status?.phase !== 'running') break;
    } catch (e) {
      // An HTTP error is the sweep's own answer. A missing status means the
      // daemon is not there at all — and a sweep lives in its memory, so the
      // job is gone with it. Saying that, then trying to start the service,
      // beats showing "port 15656 unreachable" as if the model were at fault.
      if (typeof e?.status === 'number') {
        tune.error = describeError(e);
      } else {
        tune.error = $t('models.tuneServiceLost');
        try {
          await daemonStart();
        } catch {
          /* the service panel reports why a start was refused */
        }
      }
      break;
    }
    await tuneSleep(2000);
  }
  await refresh();
}

async function cancelTune() {
  if (!tune.job) return;
  try {
    tune.status = await daemon.tuneCancel(tune.job.id);
  } catch (e) {
    tune.error = describeError(e);
  }
}

function applyTune(c) {
  // Context is not a tuning result; leave `nCtx` at 0 so the daemon keeps
  // deriving it from the device and the checkpoint.
  adv.nBatch = c.n_batch;
  adv.nUbatch = c.n_ubatch;
  adv.flashAttn = c.flash_attn ? 'on' : 'off';
  // The cache width is a measured result too: a sweep that found f16 faster
  // than q8_0 is worthless if adopting the row leaves the old width in place.
  if (c.kv) adv.kvCache = c.kv === 'f16' ? 'f16' : 'q8_0';
  adv.draftNMax = c.draft_n_max;
  const id = tune.job?.model;
  if (id) {
    drafter[id] =
      c.drafter === 'mtp' ? 'mtp' : c.drafter === 'draft' ? 'draft' : 'none';
  }
  persistAdv();
  tune.applied = c.label;
  notice = $t('models.tuneApplied', { label: c.label });
}

function closeTune() {
  tune.job = null;
  tune.status = null;
  tune.error = '';
  tune.applied = '';
}

function exportTune() {
  if (!tune.status?.status) return;
  const status = tune.status.status;
  const outcome = status.outcome ?? status.partial ?? null;
  // Export exactly what the table shows, in the order the table shows it. The
  // rows are rounded to the same precision as the cells, so a number copied out
  // of the JSON matches the screen instead of being a slightly different float.
  const rows = tuneRowsSorted.map((r, i) => ({
    rank: i + 1,
    ...r,
    decode_tokens_per_second: Number(r.tokens_per_second.toFixed(2)),
    prefill_tokens_per_second: Number(r.prefill_tokens_per_second.toFixed(2)),
    draft_acceptance: r.draft_acceptance == null ? null : Number(r.draft_acceptance.toFixed(4)),
    draft_acceptance_percent:
      r.draft_acceptance == null ? null : Number((r.draft_acceptance * 100).toFixed(1)),
  }));
  const payload = {
    model: tune.job?.model ?? '',
    depth: tune.job?.depth ?? 'quick',
    phase: status.phase,
    elapsed_secs: status.elapsed_secs ?? null,
    sort: tuneSort,
    applied: tune.applied || null,
    protocol: outcome?.protocol ?? null,
    measurements: rows,
    skipped: outcome?.skipped ?? [],
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `nexllama-tune-${tune.job?.id ?? 'report'}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

async function unload(id) {
  busy = id;
  try {
    await daemon.unload(id);
    await refresh();
    await persistAutoLoad();
  } catch (e) {
    error = describeError(e);
  } finally {
    busy = '';
  }
}

async function search() {
  if (!query.trim()) return;
  searching = true;
  error = '';
  results = [];
  files = [];
  activeRepo = '';
  resultsOpen = true;
  try {
    results = hasTauri
      ? await invoke('hub_search', {
          query: query.trim(),
          author: author || null,
          limit: 20,
        })
      : await daemon.hubSearch(query.trim(), author || null, 20);
  } catch (e) {
    error = String(e);
  } finally {
    searching = false;
  }
}

async function pickRepo(id) {
  // One listing at a time: two racing listings would pair one repo's files
  // with the other repo's name, and a download built from that pair asks for
  // a file that does not exist.
  if (loadingFiles) return;
  activeRepo = id;
  files = [];
  loadingFiles = true;
  error = '';
  try {
    const got = hasTauri
      ? await invoke('hub_list_gguf', { repo: id })
      : await daemon.hubFiles(id);
    // Another repo may have been picked while this one was in flight; a late
    // answer belongs to a request nobody is waiting for any more.
    if (activeRepo !== id) return;
    files = got;
  } catch (e) {
    if (activeRepo === id) error = String(e);
  } finally {
    if (activeRepo === id) loadingFiles = false;
  }
}

async function download(file) {
  const repo = activeRepo;
  downloading = file.filename;
  downloadingRepo = repo;
  progress = { downloaded: 0, total: file.size };
  resumedFrom = null;
  error = '';
  notice = '';
  try {
    // Checked *before* the transfer, not after: warning once several gigabytes
    // have already landed is not a warning, it is a receipt.
    if (file.size > 0) {
      try {
        await ensureDaemon();
        const r = await daemon.fit({ size_bytes: Number(file.size) });
        if (!r.fits) notice = r.reason;
      } catch {
        // A failed check must never block the download. It is advice, and
        // whoever is clicking may know this machine better than the probe does.
      }
    }
    if (hasTauri) {
      const r = await invoke('hub_download', { repo, filename: file.filename });
      if (r?.status === 'completed') {
        lastDownloaded = r.path;
        await loadLocal();
      } else if (r?.status === 'cancelled') {
        notice = $t('models.cancelled');
      } else {
        // Paused: the partial file is kept, so pressing download on the same
        // file again picks up where this left off rather than starting over.
        notice = $t('models.paused');
      }
      return;
    }

    // A browser has no Tauri event channel to receive progress on, so the
    // transfer runs in the daemon and this page polls the same state the
    // desktop command reports. The download itself is not tied to the tab.
    await daemon.hubDownload(repo, file.filename);
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, 700));
      const s = await daemon.hubDownloadStatus(repo, file.filename);
      progress = { downloaded: s.downloaded ?? 0, total: s.total ?? file.size };
      if (s.status === 'completed') {
        lastDownloaded = s.path;
        await loadLocal();
        break;
      }
      if (s.status === 'cancelled') {
        notice = $t('models.cancelled');
        break;
      }
      if (s.status === 'paused') {
        notice = $t('models.paused');
        break;
      }
      if (s.status === 'error') throw new Error(s.error || 'download failed');
    }
  } catch (e) {
    error = String(e);
  } finally {
    downloading = '';
    downloadingRepo = '';
    progress = { downloaded: 0, total: 0 };
    resumedFrom = null;
  }
}

// Ask the running transfer to stop and keep what it has, so it can be resumed.
async function pauseDownload() {
  if (!downloadingRepo || !downloading) return;
  try {
    if (hasTauri) {
      await invoke('hub_download_pause', { repo: downloadingRepo, filename: downloading });
    } else {
      await daemon.hubPause(downloadingRepo, downloading);
    }
  } catch (e) {
    error = String(e);
  }
}

// Ask the running transfer to stop and throw away what it has.
async function cancelDownload() {
  if (!downloadingRepo || !downloading) return;
  try {
    if (hasTauri) {
      await invoke('hub_download_cancel', { repo: downloadingRepo, filename: downloading });
    } else {
      await daemon.hubCancel(downloadingRepo, downloading);
    }
  } catch (e) {
    error = String(e);
  }
}

function fmt(bytes) {
  if (!bytes) return '?';
  return (bytes / 1e6).toFixed(1) + ' MB';
}

function pct() {
  if (!progress.total) return 0;
  return Math.min(100, (progress.downloaded / progress.total) * 100);
}

onMount(() => {
  let un1;
  let un2;
  listen('download://progress', (e) => {
    // Progress events carry the file they belong to; adopting whichever event
    // arrived last would show one download's numbers on another's bar. Both
    // repository and filename are matched: two repos can hold a same-named file.
    if (e.payload.filename !== downloading || e.payload.repo !== downloadingRepo) return;
    // The first event reports the bytes already on disk — non-zero only when a
    // previous attempt left a partial file — which is where this one resumes.
    if (resumedFrom === null && e.payload.downloaded > 0) resumedFrom = e.payload.downloaded;
    progress = { downloaded: e.payload.downloaded, total: e.payload.total ?? progress.total };
  }).then((f) => (un1 = f));
  listen('download://done', (e) => {
    lastDownloaded = e.payload.path;
    loadLocal();
  }).then((f) => (un2 = f));
  refresh();
  // Startup models load behind the listener, and a restart swaps the daemon
  // underneath this page; poll like the Chat page so a model that appeared
  // after the first status read still shows up in "Loaded".
  const poll = setInterval(refresh, 3000);
  loadLocal();
  loadAdv();
  loadCloud();
  refreshModelsDir();
  refreshDaemon();
  // The list of authors lives next to the search that uses it, so adding one
  // does not mean editing the UI twice.
  if (hasTauri) {
    invoke('hub_trusted_authors')
      .then((list) => (authors = list ?? []))
      .catch(() => (authors = []));
  } else {
    daemon
      .hubAuthors()
      .then((list) => (authors = list ?? []))
      .catch(() => (authors = []));
  }
  return () => {
    clearInterval(poll);
    un1?.();
    un2?.();
    tune.job = null;
  };
});

// ── 云端模型 ─────────────────────────────────────────────────────────────
// Providers are non-secret config (id/name/baseUrl/models) kept in settings; the
// key/token for each lives in the OS credential store via the app, never here.
let view = $state('local');
let autoEnabled = $state(false);
let autoPrefer = $state('local');
let cloud = $state([]);
let cloudKeys = $state([]);
let cloudPicks = $state('');
let cloudBusy = $state('');
let cloudNotice = $state('');
let cloudError = $state('');

async function loadCloud() {
  if (!hasTauri) return;
  try {
    const s = await invoke('get_settings');
    autoEnabled = s?.synergyEnabled === true;
    autoPrefer = s?.synergyPrefer === 'cloud' ? 'cloud' : 'local';
    cloud = (Array.isArray(s?.cloudProviders) ? s.cloudProviders : []).map((p) => ({
      ...p,
      _key: '',
      _available: [],
      _pick: (p.models ?? [])[0] ?? '',
      _saved: false,
    }));
    const ids = cloud.map((p) => p.id);
    cloudKeys = ids.length ? await invoke('cloud_key_present', { ids }) : [];
  } catch (e) {
    cloudError = String(e);
  }
}

function addProvider() {
  const c = catalogById(cloudPicks);
  if (!c || cloud.some((p) => p.id === c.id)) return;
  cloud = [
    ...cloud,
    {
      id: c.id,
      name: c.name,
      baseUrl: c.baseUrl,
      console: c.console,
      auth: c.auth,
      models: [],
      enabled: true,
      _key: '',
      _available: [],
      _pick: '',
      _saved: false,
    },
  ];
  cloudPicks = '';
}

function removeProvider(id) {
  if (cloudKeys.includes(id)) invoke('cloud_key_clear', { id }).catch(() => {});
  cloudKeys = cloudKeys.filter((x) => x !== id);
  cloud = cloud.filter((p) => p.id !== id);
  saveCloud(true);
}

const hasKey = (id) => cloudKeys.includes(id);

/// Turn `auto` routing on/off.
async function setAutoEnabled(on) {
  autoEnabled = !!on;
  cloudError = '';
  try {
    await invoke('set_routing', { enabled: autoEnabled });
  } catch (e) {
    cloudError = String(e);
  }
}

/// Persist and push the `auto` alias policy (local-first or cloud-first).
async function setAutoPrefer(next) {
  autoPrefer = next === 'cloud' ? 'cloud' : 'local';
  cloudError = '';
  try {
    await invoke('set_routing', { prefer: autoPrefer });
  } catch (e) {
    cloudError = String(e);
  }
}

/// Candidate models for the picker: what the provider listed plus whatever is
/// already enabled, so a saved choice still shows after a reload.
function candidates(p) {
  return [...new Set([...(p._available ?? []), ...(p.models ?? [])])];
}

/// Store a provider's key the moment the field is left, so it persists even if
/// the user never presses save. Only ids cross back, never the value.
async function persistKey(p) {
  if (!p._key) return;
  try {
    await invoke('cloud_key_set', { id: p.id, key: p._key });
    if (!cloudKeys.includes(p.id)) cloudKeys = [...cloudKeys, p.id];
  } catch (e) {
    cloudError = String(e);
  }
}

async function fetchModels(p) {
  cloudBusy = p.id;
  cloudError = '';
  cloudNotice = '';
  try {
    const r = await invoke('cloud_fetch_models', {
      probe: { baseUrl: p.baseUrl, key: p._key || '' },
    });
    const list = Array.isArray(r?.models) ? r.models : [];
    p._available = list;
    if (!p._pick || !list.includes(p._pick)) p._pick = list[0] ?? p._pick;
    cloudNotice = $t('cloud.fetched', { n: list.length });
  } catch (e) {
    cloudError = String(e);
  } finally {
    cloudBusy = '';
  }
}

/// Confirm this provider: use the chosen model, then save and push. The key
/// travels with the push, so it is stored and forwarded in one step.
async function confirmProvider(p) {
  cloudBusy = p.id;
  cloudError = '';
  cloudNotice = '';
  try {
    if (p._pick) p.models = [p._pick];
    p._saved = true;
    await saveCloud(true);
    if (!cloudError) cloudNotice = $t('cloud.confirmed', { name: p.name });
  } catch (e) {
    p._saved = false;
    cloudError = String(e);
  } finally {
    cloudBusy = '';
  }
}

async function saveCloud(silent) {
  if (!hasTauri) {
    if (!silent) cloudNotice = $t('cloud.saved');
    return;
  }
  try {
    const s = await invoke('get_settings');
    // Drop the transient input fields; only real config is persisted.
    const clean = cloud.map(({ _key, _available, _pick, ...p }) => p);
    s.cloudProviders = clean;
    await invoke('set_settings', { settings: s });
    // The keys ride along here: the app stores them and forwards them to the
    // daemon, so a key only just typed is in effect immediately.
    const pushed = await invoke('cloud_push_providers', {
      providers: cloud.map((p) => ({
        id: p.id,
        name: p.name,
        baseUrl: p.baseUrl,
        models: p.models ?? [],
        key: p._key || '',
      })),
    });
    const keyed = cloud.filter((p) => p._key).map((p) => p.id);
    if (keyed.length) cloudKeys = [...new Set([...cloudKeys, ...keyed])];
    cloud = clean.map((p) => ({ ...p, _key: '', _available: [], _pick: (p.models ?? [])[0] ?? '' }));
    if (!silent) cloudNotice = $t('cloud.saved');
    // Saved, but nothing reached the daemon with a key: name it and drop the
    // "saved" tick so the button does not claim success that did not happen.
    if ((pushed?.count ?? 0) > 0 && (pushed?.withKey ?? 0) === 0) {
      cloudError = $t('cloud.noKey');
      cloud = cloud.map((p) => ({ ...p, _saved: false }));
    }
  } catch (e) {
    cloudError = String(e);
  }
}
</script>

<svelte:window
  onclick={() => (tuneMenu = null)}
  onscrollcapture={() => (tuneMenu = null)}
  onresize={() => (tuneMenu = null)}
  onkeydown={(e) => {
    if (e.key === 'Escape') tuneMenu = null;
  }}
/>

<div class="page models">
  <header>
    <h2>{$t('models.title')}</h2>
    <div class="row">
      <button class="ghost" onclick={refreshAll} title={$t('models.refreshHint')}>
        {$t('models.refresh')}
      </button>
    </div>
  </header>

  <!-- 推理服务：模型跑在它上面，先有服务才有下面的一切 -->
  <section class="card">
    <h3>{$t('settings.daemon')}</h3>
    {#if hasTauri}
    <div class="daemon-status">
      <span class="daemon-dot" class:on={daemonInfo.running}></span>
      <div class="daemon-status-text">
        <strong class:on={daemonInfo.running}
          >{daemonInfo.running ? $t('settings.running') : $t('settings.stopped')}</strong
        >
        <span>{daemonInfo.running
            ? $t('settings.daemonRunningHint')
            : $t('settings.daemonStoppedHint')}</span>
      </div>
      <div class="daemon-actions">
        <button onclick={startDaemon} disabled={daemonBusy || !hasTauri || daemonInfo.running}>
          {$t('settings.start')}
        </button>
        <button class="ghost" onclick={stopDaemon} disabled={daemonBusy || !hasTauri || !daemonInfo.running}>
          {$t('settings.stop')}
        </button>
        <button
          class="ghost"
          onclick={restartDaemon}
          disabled={daemonBusy || !hasTauri || !daemonInfo.running}
          title={$t('settings.restartHint')}
        >
          {$t('settings.restart')}
        </button>
      </div>
    </div>
    {#if !daemonInfo.running && daemonInfo.last_error}
      <div class="error">{daemonInfo.last_error}</div>
    {/if}
    <dl class="daemon-facts">
      <div>
        <dt>{$t('settings.backend')}</dt>
        <dd>{daemonInfo.backend}</dd>
      </div>
      <div>
        <dt>{$t('settings.port')}</dt>
        <dd>{daemonInfo.port}</dd>
      </div>
    </dl>
    {#if daemonInfo.gpu_backend && daemonInfo.backend !== daemonInfo.gpu_backend}
      <p class="muted">{$t('models.gpuNotUsed', { gpu: daemonInfo.gpu_backend })}</p>
    {/if}
    {#if daemonInfo.active_backend && daemonInfo.active_backend !== daemonInfo.backend}
      <p class="muted">
        {$t('models.gpuFallback', {
          backend: daemonInfo.backend,
          active: daemonInfo.active_backend,
        })}
      </p>
    {/if}
    {:else}
      <p class="muted">{$t('models.daemonWeb')}</p>
    {/if}
    <h4 class="section-sub">{$t('models.available')}</h4>
    {#if (status.models ?? []).length === 0}
      <p class="muted">{$t('models.none')}</p>
    {:else}
      <ul class="model-list">
        {#each status.models as m (m.id)}
          <li>
            <span class="tag" class:cloud={m.cloud}>
              {m.cloud ? $t('models.badgeCloud') : $t('models.badgeLocal')}
            </span>
            <span class="file-name">{m.id}</span>
            {#if m.cloud}<span class="muted">{m.provider}</span>{/if}
            {#if !m.cloud && m.loaded === false}<span class="muted">· {$t('models.released')}</span>{/if}
          </li>
        {/each}
      </ul>
    {/if}
    {#if hasTauri}
    <div class="synergy">
      <div class="synergy-head">
        <span class="synergy-title">
          {$t('models.synergy')}
          <span class="info" title={$t('models.autoHint')}>ⓘ</span>
        </span>
        <label class="toggle routing" title={$t('models.synergy')}>
          <input type="checkbox" checked={autoEnabled} onchange={(e) => setAutoEnabled(e.target.checked)} />
          <span class="track"></span>
        </label>
      </div>
      {#if autoEnabled}
        <label class="field synergy-policy">
          <span>
            {$t('models.autoPolicy')}
            <span
              class="info"
              title={autoPrefer === 'cloud' ? $t('models.autoCloudHint') : $t('models.autoLocalHint')}>ⓘ</span
            >
          </span>
          <select value={autoPrefer} onchange={(e) => setAutoPrefer(e.target.value)}>
            <option value="local">{$t('models.autoLocalFirst')}</option>
            <option value="cloud">{$t('models.autoCloudFirst')}</option>
          </select>
        </label>
      {/if}
    </div>
    {/if}
  </section>

  <div class="seg">
    <button class:active={view === 'local'} onclick={() => (view = 'local')}>{$t('models.localTab')}</button>
    <button class:active={view === 'cloud'} onclick={() => (view = 'cloud')}>{$t('models.cloudTab')}</button>
  </div>

  {#if view === 'local'}
  <!-- 模型位置 -->
  <section class="card">
    <h3>{$t('models.dir')}</h3>
    <p class="muted"><code>{modelsDir || '—'}</code></p>
    <div class="row">
      <button onclick={selectFolder} disabled={!hasTauri}>{$t('settings.selectFolder')}</button>
      <button class="ghost" onclick={openFolder} disabled={!hasTauri}>{$t('settings.openFolder')}</button>
    </div>
  </section>

  <!-- 搜索并下载 -->
  <section class="card">
    <h3>{$t('models.download')}</h3>
    <div class="searchbar">
      <input
        bind:value={query}
        placeholder={$t('models.searchPlaceholder')}
        onkeydown={(e) => e.key === 'Enter' && search()}
      />
      <button onclick={search} disabled={searching}
        >{searching ? $t('models.searching') : $t('models.search')}</button
      >
    </div>

    {#if authors.length > 0}
      <div class="sources">
        <span class="sources-label">{$t('models.sources')}</span>
        <button class="chip" class:active={author === ''} onclick={() => (author = '')}>
          {$t('models.anyAuthor')}
        </button>
        {#each authors as a}
          <button class="chip" class:active={author === a} onclick={() => (author = a)}>{a}</button>
        {/each}
      </div>
    {/if}

    {#if results.length > 0 && resultsOpen}
      <div class="results-head">
        <span class="muted">{$t('models.results', { n: results.length })}</span>
        <button class="ghost" onclick={() => (resultsOpen = false)}>
          {$t('models.collapse')}
        </button>
      </div>
      <ul class="repo-list">
        {#each results as r}
          <li>
            <button class="repo" class:active={activeRepo === r.id} onclick={() => pickRepo(r.id)}>
              <span class="repo-id">{r.id}</span>
              <span class="repo-meta">{r.downloads.toLocaleString()} dl</span>
            </button>
          </li>
        {/each}
      </ul>
      {#if files.length > 0}
        <ul class="file-list">
          {#each files as f}
            <li>
              <span class="file-name">{f.filename}</span>
              <span class="file-size">{fmt(f.size)}</span>
              <button onclick={() => download(f)} disabled={downloading !== ''}>
                {downloading === f.filename ? $t('models.downloading') : $t('models.downloadBtn')}
              </button>
            </li>
          {/each}
        </ul>
      {/if}
    {/if}

    {#if downloading}
      <div class="progress"><div class="bar" style="width:{pct()}%"></div></div>
      <p class="muted">{downloading} — {pct().toFixed(1)}% ({fmt(progress.downloaded)}){#if resumedFrom}&nbsp;· {$t('models.resumed', { size: fmt(resumedFrom) })}{/if}</p>
      <p class="dl-actions">
        <button onclick={pauseDownload}>{$t('models.pause')}</button>
        <button onclick={cancelDownload}>{$t('models.cancel')}</button>
      </p>
    {/if}

    {#if lastDownloaded}
      <p class="ok">{$t('models.saved')}: <code>{lastDownloaded}</code></p>
    {/if}
  </section>

  <!-- 本地模型库 -->
  <section class="card">
    <h3>{$t('models.library')}</h3>
    <p class="muted">{$t('models.libraryHint')}</p>
    {#if localModels.length === 0}
      <p class="muted">{hasTauri ? $t('models.libraryEmpty') : $t('models.libraryEmptyWeb')}</p>
    {:else}
      <ul class="file-list">
        {#each orderedModels as b}
          <li>
            <span class="file-name">
              {b.name}
              {#if b.kind === 'vision'}<span class="badge">vision</span>{/if}
              {#if b.kind === 'asr'}<span class="badge api">ASR</span>{/if}
              {#if b.kind === 'speculative'}<span class="badge" title={b.draft}>spec</span>{/if}
              {#if b.mtp}<span class="badge">MTP</span>{/if}
              {#if b.class === 'tts'}<span class="badge api">TTS</span>{/if}
              {#if b.class === 'embedding' || b.class === 'rerank'}
                <span class="badge api">API · {b.class}</span>
              {/if}
            </span>
            <span class="file-size">
              {fmt(b.size)}{#if b.files.length > 1} · {b.files.length} {$t('models.files')}{/if}
            </span>
            {#if (b.mtp || b.draft) && b.kind !== 'asr'}
              <label class="checkline" title={$t('models.drafterHint')}>
                <select
                  value={drafter[b.name] ?? 'auto'}
                  onchange={(e) => (drafter[b.name] = e.target.value)}
                >
                  <option value="auto">{$t('models.drafterAuto')}</option>
                  <option value="none">{$t('models.drafterNone')}</option>
                  {#if b.mtp}<option value="mtp">{$t('models.drafterMtpHead')}</option>{/if}
                  {#if b.draft}
                    <option value="draft">
                      {draftLabel(b)}{#if b.mtp} · {$t('models.drafterFile')}{/if}
                    </option>
                  {/if}
                </select>
              </label>
            {/if}
            {#if b.class !== 'tts'}
            <button class="ghost" onclick={() => checkFit(b)} disabled={busy !== '' || fitBusy !== ''}>
              {fitBusy === b.main ? $t('models.fitting') : $t('models.fit')}
            </button>
            {/if}
            {#if isBundleLoaded(b)}
              <button class="ghost" disabled>{$t('models.loadedState')}</button>
            {:else}
              <button onclick={() => loadBundle(b)} disabled={busy !== ''}>
                {loadingPath === b.main ? $t('models.loading') : $t('models.load')}
              </button>
            {/if}
            {#if fitReport?.path === b.main}
              <div class="fit-report" class:warn={!fitReport.fits}>
                <span>{fitReport.reason}</span>
                {#if fitReport.needed_mb > 0}
                  <span class="file-size">{fitReport.needed_mb} / {fitReport.available_mb} MiB</span>
                {/if}
                {#if fitReport.suggested_gpu_layers != null || fitReport.suggested_ctx != null}
                  <button class="ghost" onclick={adoptFit}>{$t('models.fitAdopt')}</button>
                {/if}
              </div>
            {/if}
          </li>
        {/each}
      </ul>
    {/if}

    <details class="advanced">
      <summary>{$t('models.advanced')}</summary>
      <p class="muted">{$t('models.advancedHint')}</p>
      <div class="grid">
        <label class="field">
          <span>{$t('models.gpuLayers')}</span>
          <input type="number" min="0" bind:value={adv.nGpuLayers} />
        </label>
        <label class="field">
          <span>{$t('settings.mainGpu')}</span>
          <input type="number" min="0" bind:value={adv.mainGpu} />
        </label>
        <label class="field">
          <span>{$t('models.context')}</span>
          <input type="number" min="0" step="512" bind:value={adv.nCtx} />
        </label>
        <label class="field">
          <span>{$t('settings.nBatch')}</span>
          <input type="number" min="1" bind:value={adv.nBatch} />
        </label>
        <label class="field">
          <span>{$t('settings.nUbatch')}</span>
          <input type="number" min="1" bind:value={adv.nUbatch} />
        </label>
        <label class="field">
          <span>{$t('settings.threads')}</span>
          <input type="number" min="0" bind:value={adv.threads} />
        </label>
        <label class="field">
          <span>{$t('settings.threadsBatch')}</span>
          <input type="number" min="0" bind:value={adv.threadsBatch} />
        </label>
        <label class="field">
          <span>{$t('settings.loadMode')}</span>
          <select bind:value={adv.loadMode}>
            <option value="auto">auto</option>
            <option value="mmap">mmap</option>
            <option value="none">none</option>
            <option value="mlock">mlock</option>
            <option value="mmap_mlock">mmap_mlock</option>
            <option value="direct_io">dio</option>
          </select>
        </label>
        <label class="field">
          <span>{$t('settings.flashAttn')}</span>
          <select bind:value={adv.flashAttn}>
            <option value="auto">auto</option>
            <option value="on">on</option>
            <option value="off">off</option>
          </select>
        </label>
        <label class="field">
          <span>{$t('settings.kvCache')}</span>
          <select bind:value={adv.kvCache}>
            <option value="q8_0">q8_0 (默认)</option>
            <option value="f16">f16</option>
          </select>
        </label>
        <label class="field">
          <span>{$t('settings.ropeFreqBase')}</span>
          <input type="number" min="0" step="1000" bind:value={adv.ropeFreqBase} />
        </label>
        <label class="field">
          <span>{$t('settings.ropeFreqScale')}</span>
          <input type="number" min="0" step="0.1" bind:value={adv.ropeFreqScale} />
        </label>
        <label class="field">
          <span>{$t('models.thinking')}</span>
          <select bind:value={adv.thinking}>
            <option value={true}>{$t('models.thinkingOn')}</option>
            <option value={false}>{$t('models.thinkingOff')}</option>
          </select>
        </label>
        <label class="field">
          <span>{$t('models.draftNMax')}</span>
          <input type="number" min="0" max="16" bind:value={adv.draftNMax} />
        </label>
      </div>
      <div class="grid checks">
        <label class="checkline">
          <input type="checkbox" bind:checked={adv.useMlock} />
          <span>{$t('settings.useMlock')}</span>
        </label>
        <label class="checkline">
          <input type="checkbox" bind:checked={adv.offloadKqv} />
          <span>{$t('settings.offloadKqv')}</span>
        </label>
        <label class="checkline" title={$t('settings.prefixCacheHint')}>
          <input type="checkbox" bind:checked={adv.prefixCache} />
          <span>{$t('settings.prefixCache')}</span>
        </label>
        <label class="checkline" title={$t('models.autoApplyHint')}>
          <input type="checkbox" bind:checked={adv.autoApplyLoad} />
          <span>{$t('models.autoApply')}</span>
        </label>
      </div>
    </details>
  </section>

  <!-- 已加载（运行中） -->
  <section class="card">
    <h3>{$t('models.loaded')} ({loadedModels.length})</h3>
    {#if loadedModels.length === 0}
      <p class="muted">{$t('models.none')}</p>
    {:else}
      <ul class="file-list">
        {#each loadedModels as m}
          <li>
            <span class="file-name">
              {m.id}
              {#if m.info?.vision}<span class="badge">vision</span>{/if}
              {#if m.info?.audio || m.info?.model_class === 'asr'}<span class="badge api">ASR</span>{/if}
              {#if m.draft_model}
                <span class="badge" title={m.draft_model}>{kindOf(m.draft_model)}</span>
              {:else if m.load_mtp && m.info?.mtp}
                <span class="badge">MTP</span>
              {/if}
              {#if m.mmproj}<span class="badge" title={m.mmproj}>mmproj</span>{/if}
              {#if m.server}
                <span class="badge api" title={m.server.base}>
                  {$t('models.serverBadge')} :{m.server.port} × {m.server.parallel}
                </span>
              {/if}
              {#if m.prefix_cache === false}
                <span class="badge warn" title={$t('models.prefixOffHint')}>
                  {$t('models.prefixOff')}
                </span>
              {/if}
              {#if pendingLoadChanges(m).length > 0}
                <span class="badge warn" title={pendingLoadChanges(m).join(' · ')}>
                  {$t('models.pendingApply')}
                </span>
              {/if}
              {#if m.n_cpu_moe > 0}
                <span class="badge" title={$t('models.cpuExperts', { n: m.n_cpu_moe })}>
                  CPU {m.n_cpu_moe}L
                </span>
              {/if}
              {#if m.info?.model_class === 'tts'}
                <span class="badge api">TTS</span>
                {#if m.worker && m.worker !== 'ready'}
                  <span class="badge" title={m.worker_error ?? ''}>{m.worker}</span>
                {/if}
              {:else if m.info?.model_class === 'embedding' || m.info?.model_class === 'rerank'}
                <span class="badge api">API · {m.info.model_class}</span>
              {/if}
              {#if m.id === status.default_model}<span class="badge">{$t('models.default')}</span>{/if}
            </span>
            <span class="file-size">
              {#if m.info?.model_class === 'tts'}
                {$t('models.speech')} · GPU {m.n_gpu_layers}
              {:else}
                ctx {m.n_ctx} · GPU {m.n_gpu_layers} · {$t('models.idle')} {m.idle_secs}s
              {/if}
            </span>
            {#if pendingLoadChanges(m).length > 0}
              <button class="ghost" onclick={() => reloadModel(m)} disabled={busy !== ''}>
                {$t('models.reload')}
              </button>
            {/if}
            {#if m.info?.model_class === 'llm' && !(m.info?.audio && !m.info?.vision) && !m.server}
              <button
                class="ghost"
                onclick={(e) => toggleTuneMenu(e, m)}
                disabled={busy !== '' || tune.busy}
                aria-haspopup="menu"
                aria-expanded={tuneMenu?.model?.id === m.id}
              >
                {$t('models.tune')} ▾
              </button>
            {/if}
            <button class="ghost" onclick={() => unload(m.id)} disabled={busy !== ''}>{$t('models.unload')}</button>
          </li>
        {/each}
      </ul>
    {/if}
  </section>

  {#if tuneMenu}
    <div
      class="tune-menu"
      role="menu"
      tabindex="-1"
      style="left: {tuneMenu.left}px; top: {tuneMenu.top}px"
    >
      <button
        type="button"
        role="menuitem"
        onclick={(e) => {
          e.stopPropagation();
          pickTune(tuneMenu.model, 'quick');
        }}
      >
        <strong>{$t('models.tuneQuick')}</strong>
        <span>{$t('models.tuneQuickHint')}</span>
      </button>
      <button
        type="button"
        role="menuitem"
        onclick={(e) => {
          e.stopPropagation();
          pickTune(tuneMenu.model, 'deep');
        }}
      >
        <strong>{$t('models.tuneDeep')}</strong>
        <span>{$t('models.tuneDeepHint')}</span>
      </button>
    </div>
  {/if}

  {#if tune.job || tune.error}
    <section class="card tune-card">
      <div class="tune-head">
        <h3>{$t('models.tuneTitle')}</h3>
        <div class="tune-actions">
          {#if tuneRows.length > 0}
            <label class="checkline">
              {$t('models.tuneSort')}
              <select bind:value={tuneSort}>
                <option value="decode">{$t('models.tuneSortDecode')}</option>
                <option value="prefill">{$t('models.tuneSortPrefill')}</option>
                <option value="acceptance">{$t('models.tuneSortAccept')}</option>
                <option value="balanced">{$t('models.tuneSortBalanced')}</option>
              </select>
            </label>
          {/if}
          {#if tunePhase === 'running'}
            <button class="ghost" onclick={cancelTune}>{$t('models.tuneCancel')}</button>
          {:else}
            {#if tuneRows.length > 0}
              <button class="ghost" onclick={exportTune}>{$t('models.tuneExport')}</button>
            {/if}
            <button class="ghost" onclick={closeTune}>{$t('models.tuneClose')}</button>
          {/if}
        </div>
      </div>
      <p class="muted">
        {tune.job?.model ?? ''}
        {#if tunePhase === 'running'}
          · {$t('models.tuneRunning')}
          {Math.min((tune.status?.status?.index ?? 0) + 1, tune.status?.status?.total ?? 0)}/{tune.status?.status?.total ?? 0}
          {#if tune.status?.status?.label}· {tune.status.status.label}{/if}
        {:else if tunePhase === 'done'}
          · {$t('models.tuneDone')}
        {:else if tunePhase === 'cancelled'}
          · {$t('models.tuneCancelled')}
        {:else if tunePhase === 'failed'}
          · {$t('models.tuneFailed')}: {tune.status?.status?.reason ?? ''}
        {/if}
      </p>
      {#if tune.error}<p class="error">{tune.error}</p>{/if}
      {#if tuneOutcome?.protocol}
        <p class="muted tune-protocol">
          {$t('models.tuneProtocol', {
            prompt: tuneOutcome.protocol.prompt_tokens,
            gen: tuneOutcome.protocol.gen_tokens,
            reps: tuneOutcome.protocol.reps,
          })}
        </p>
      {/if}
      {#if tuneRows.length > 0}
        <p class="muted tune-ctx">
          {$t('models.tuneCtxAuto', { n: tuneRows[0].candidate.n_ctx })}
        </p>
        <table class="tune-table">
          <thead>
            <tr>
              <th>{$t('models.tuneConfig')}</th>
              <th class="num">{$t('models.tuneTok')}</th>
              <th class="num">{$t('models.tuneAccept')}</th>
              <th class="num">{$t('models.tunePrefill')}</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {#each tuneRowsSorted as r}
              <tr class:selected={tune.applied === r.candidate.label}>
                <td><code>{r.candidate.label}</code></td>
                <td class="num">{r.tokens_per_second.toFixed(2)} tok/s</td>
                <td class="num">
                  {r.draft_acceptance == null ? '—' : (r.draft_acceptance * 100).toFixed(1) + '%'}
                </td>
                <td class="num">{Math.round(r.prefill_tokens_per_second)} tok/s</td>
                <td>
                  <button
                    class="ghost"
                    onclick={() => applyTune(r.candidate)}
                    disabled={tune.applied === r.candidate.label}
                  >
                    {tune.applied === r.candidate.label
                      ? $t('models.tuneAppliedState')
                      : $t('models.tuneApply')}
                  </button>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      {:else if tunePhase === 'done' || tunePhase === 'cancelled'}
        <p class="muted">{$t('models.tuneNoResult')}</p>
      {/if}
      {#if tuneSkipped.length > 0}
        <p class="muted tune-skipped">
          {$t('models.tuneSkipped')}:
          {#each tuneSkipped as s, i}{i ? '; ' : ''}{s.candidate.label} — {s.reason}{/each}
        </p>
      {/if}
      <p class="muted tune-hint">{$t('models.tuneHint')}</p>
    </section>
  {/if}

  {:else}
  <!-- 云端模型：厂商配置 + 密钥 + 模型选择 -->
  <section class="card">
    <h3>{$t('models.cloud')}</h3>
    <p class="muted">{$t('models.cloudHint')}</p>
    <div class="row">
      <select bind:value={cloudPicks}>
        <option value="">{$t('models.cloudAdd')}</option>
        {#each CLOUD_CATALOG as c}
          <option value={c.id} disabled={cloud.some((p) => p.id === c.id)}>{c.name}</option>
        {/each}
      </select>
      <button onclick={addProvider} disabled={!cloudPicks}>{$t('models.cloudAddBtn')}</button>
    </div>
  </section>

  {#each cloud as p (p.id)}
    <section class="card">
      <div class="row space">
        <h3>{p.name}</h3>
        <button class="ghost" onclick={() => removeProvider(p.id)}>{$t('models.remove')}</button>
      </div>
      <div class="cloud-form">
        <label>{$t('models.cloudBaseUrl')}</label>
        <input bind:value={p.baseUrl} oninput={() => (p._saved = false)} />
        <button class="ghost" onclick={() => openExternal(p.console)}>{$t('models.getKey')} ↗</button>

        <label>
          {$t('models.cloudKey')}
          <span class="key-status" class:set={hasKey(p.id)}>
            {hasKey(p.id) ? $t('models.keySet') : $t('models.keyUnset')}
          </span>
        </label>
        <input
          type="password"
          bind:value={p._key}
          placeholder={hasKey(p.id) ? '••••••••' : ''}
          oninput={() => (p._saved = false)}
          onchange={() => persistKey(p)}
        />
        <button class="ghost" onclick={() => fetchModels(p)} disabled={cloudBusy === p.id}>
          {$t('models.fetchModels')}
        </button>

        <label>{$t('models.modelList')}</label>
        <select bind:value={p._pick} onchange={() => (p._saved = false)}>
          <option value="">{$t('models.modelPick')}</option>
          {#each candidates(p) as m}
            <option value={m}>{m}</option>
          {/each}
        </select>
        <button
          class="ghost"
          title={$t('models.confirm')}
          onclick={() => confirmProvider(p)}
          disabled={cloudBusy === p.id}
        >
          {p._saved ? $t('models.saved') : $t('models.confirm')}
        </button>
      </div>
    </section>
  {/each}

  {#if cloudNotice}<div class="notice">{cloudNotice}</div>{/if}
  {#if cloudError}<div class="error">{cloudError}</div>{/if}
  {/if}

  {#if notice}<div class="notice">{notice}</div>{/if}
  {#if error}<div class="error">{error}</div>{/if}
</div>
