//! Which GGUF files belong together.
//!
//! The desktop library and the daemon's `GET /admin/models` ask the same
//! question — a folder of weights with a projector and a drafter beside them is
//! one model, a folder of unrelated files is several — and they have to answer
//! it identically. The rules live here so they are written once, and so a head
//! that reads the models folder without a GUI (a container, a test) gets the
//! same list the app shows.
//!
//! Every row is a `serde_json::Value`: these are shapes the frontend reads, and
//! renaming a field is an API change rather than a refactor.

use std::path::{Path, PathBuf};

/// The role a file plays in its folder, from its name alone.
pub fn role_of(filename: &str) -> &'static str {
    let n = filename.to_ascii_lowercase();
    if n.contains("mmproj") || n.contains("projector") {
        "projector"
    } else if n.contains("draft")
        || n.contains("eagle")
        || n.contains("mtp")
        || n.contains("dflash")
    {
        "draft"
    } else if n.contains("lora") || n.contains("adapter") {
        "lora"
    } else if n.contains("vocoder") {
        "vocoder"
    } else {
        "main"
    }
}

/// A short label for the drafter a side-mounted file implements, from its name.
///
/// The engine makes the same call from the checkpoint header when it loads;
/// this is the list's guess from the filename, so the choice is readable
/// before anything has been loaded.
pub fn draft_kind_label(filename: &str) -> &'static str {
    let n = filename.to_ascii_lowercase();
    if n.contains("dflash") {
        "DFlash"
    } else if n.contains("eagle") {
        "EAGLE-3"
    } else if n.contains("mtp") || n.contains("nextn") {
        "MTP"
    } else {
        "draft"
    }
}

/// Whether a directory name marks it as a drafter's folder.
///
/// Only the short names a drafter is actually stored under count — `MTP/`,
/// `EAGLE/`, `DFlash/`. A *model* repository can be called `…-MTP-GGUF` because
/// it ships an MTP head beside its weights, and matching that made every file in
/// the folder a draft: the weights lost their place as the model, and the
/// projector beside them surfaced as a model of its own.
pub fn is_drafter_dir(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    const KEYS: [&str; 7] = [
        "mtp", "nextn", "eagle", "dflash", "draft", "drafter", "spec",
    ];
    for key in KEYS {
        if n == key {
            return true;
        }
        // A versioned container name — `DFlash2`, `EAGLE-3`, `draft-v2` — counts
        // as the same thing. It has to *start* with the name, so a model
        // repository that merely mentions the head it ships (`…-MTP-GGUF`) does
        // not qualify.
        if let Some(rest) = n.strip_prefix(key) {
            if !rest.is_empty() && rest.chars().all(|c| !c.is_ascii_alphabetic() || c == 'v') {
                return true;
            }
        }
    }
    false
}

/// The row's name is what a file is called without its extension.
pub fn stem_of(filename: Option<&str>) -> String {
    let filename = filename.unwrap_or("model");
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    split_stem(stem).to_string()
}

/// The shard a split GGUF names: `model-00002-of-00003.gguf` -> (2, 3).
///
/// llama.cpp splits a checkpoint whose tensors do not fit in one file. Only the
/// first shard carries the metadata, and the loader opens the rest itself; a
/// later shard is a fragment, not a model.
pub fn shard_of(filename: &str) -> Option<(u32, u32)> {
    let stem = Path::new(filename).file_stem()?.to_str()?;
    let (head, tail) = stem.rsplit_once("-of-")?;
    let index = head.rsplit_once('-')?.1.parse::<u32>().ok()?;
    let total = tail.parse::<u32>().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    Some((index, total))
}

/// True for a shard that is not the first: never listed as its own model.
pub fn is_later_shard(filename: &str) -> bool {
    matches!(shard_of(filename), Some((n, _)) if n > 1)
}

/// A split model's name without its `-00001-of-00003` suffix.
pub fn split_stem(stem: &str) -> &str {
    let Some((head, tail)) = stem.rsplit_once("-of-") else {
        return stem;
    };
    if !tail.chars().all(|c| c.is_ascii_digit()) {
        return stem;
    }
    match head.rsplit_once('-') {
        Some((prefix, index)) if index.len() == 5 && index.chars().all(|c| c.is_ascii_digit()) => {
            prefix
        }
        _ => stem,
    }
}

/// The first shard of a split model, when `path` names a later one.
///
/// Loading a later shard can only fail, and llama.cpp's first complaint about it
/// ("device memory query failed") names the wrong problem, so callers redirect
/// here before measuring or loading.
pub fn first_shard(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let (index, total) = shard_of(name)?;
    if index == 1 {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    let (head, _) = stem.rsplit_once("-of-")?;
    let prefix = head.rsplit_once('-')?.0;
    let candidate = path.with_file_name(format!("{prefix}-00001-of-{total:05}.gguf"));
    candidate.is_file().then_some(candidate)
}

/// Sorting by filename rather than by whatever `read_dir` felt like, so the
/// same folder keeps yielding the same list.
pub fn sort_files(files: &mut [serde_json::Value]) {
    files.sort_by(|a, b| {
        a["filename"]
            .as_str()
            .unwrap_or("")
            .cmp(b["filename"].as_str().unwrap_or(""))
    });
}

/// The GGUF files sitting directly in `dir`.
///
/// Deliberately one level. A model folder is a model: weights with its
/// projector and draft beside them, and nothing else. Descending further makes a
/// library whose entries cannot be told apart — two folders of files from
/// different repos merge into one list, and a stray backup copy becomes another
/// candidate for loading. A file in a subfolder is reached by opening that
/// folder instead.
pub fn collect_gguf_files(dir: &Path, base: &Path, out: &mut Vec<serde_json::Value>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            // The one exception, and it is a naming convention rather than a
            // nesting level: a folder called `MTP/` beside the weights holds
            // that model's drafter, not a model of its own.
            let is_drafter = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_drafter_dir);
            if is_drafter {
                collect_gguf_files(&path, base, out);
            }
            continue;
        }
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false);
        if !is_gguf {
            continue;
        }
        let rel = path.strip_prefix(base).unwrap_or(&path);
        let filename = rel.to_string_lossy().to_string();
        // A split model is one model. Only the first shard carries the metadata
        // and llama.cpp opens the rest itself, so listing the others offers a
        // load that can only fail.
        if is_later_shard(&filename) {
            continue;
        }
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        out.push(serde_json::json!({
            "filename": filename,
            "role": role_of(&filename),
            "size": size,
            "path": path.to_string_lossy(),
        }));
    }
}

/// One row in the library: a name, the files that belong to it, and the picks
/// the load button needs (main weights, projector, draft, LoRAs).
pub fn bundle(name: &str, dir: &str, files: Vec<serde_json::Value>) -> serde_json::Value {
    let pick = |role: &str| {
        files
            .iter()
            .find(|f| f["role"] == role)
            .map(|f| f["path"].clone())
    };
    // The weights, and only the weights. A drafter's file can be named after the
    // family it serves and can carry a readable header, so "the largest file
    // whose header can be read" picked a 1 GB MTP head over a 10 MB first shard
    // — and a head has no trunk, so loading it as the model dereferences tensors
    // that are not there and ends the process. A drafter is the main file only
    // when the folder holds nothing else: a bundle of one drafter is still worth
    // showing, and better than an empty row.
    let largest_readable = |role: &str| -> Option<serde_json::Value> {
        let mut candidates: Vec<&serde_json::Value> =
            files.iter().filter(|f| f["role"] == role).collect();
        candidates.sort_by_key(|f| std::cmp::Reverse(f["size"].as_u64().unwrap_or(0)));
        candidates
            .iter()
            .find(|f| {
                f["path"]
                    .as_str()
                    .map(|p| gguf_probe::probe(p).is_ok())
                    .unwrap_or(false)
            })
            // Nothing could be read — a listing taken before the files existed,
            // or unreadable headers. Fall back to the largest file with that
            // role so a bundle still names a model rather than none.
            .or_else(|| candidates.first())
            .map(|f| f["path"].clone())
    };
    let main = largest_readable("main").or_else(|| largest_readable("draft"));
    let loras: Vec<serde_json::Value> = files
        .iter()
        .filter(|f| f["role"] == "lora")
        .map(|f| f["path"].clone())
        .collect();
    let size: u64 = files.iter().filter_map(|f| f["size"].as_u64()).sum();
    // Read the family out of the main file's header so the library can group it
    // and chat can refuse the models that cannot chat.
    let probe = main
        .as_ref()
        .and_then(|p| p.as_str())
        .and_then(|p| gguf_probe::probe(p).ok());
    let class = probe
        .as_ref()
        .map(|p| p.classify().as_str().to_string())
        .unwrap_or_else(|| gguf_probe::ModelClass::Llm.as_str().to_string());
    let mtp = probe.as_ref().is_some_and(gguf_probe::Probe::has_mtp);
    // The projector is what says whether a bundle can hear, see, or both. An
    // ASR bundle's text weights are an ordinary LLM, so the main header alone
    // would file it under chat and invite the wrong load.
    let projector = pick("projector");
    let projector_probe = projector
        .as_ref()
        .and_then(|p| p.as_str())
        .and_then(|p| gguf_probe::probe(p).ok());
    let audio = projector_probe.as_ref().is_some_and(|p| p.audio_encoder);
    let vision = projector_probe.as_ref().is_some_and(|p| p.vision_encoder);
    let kind = if class == "tts" {
        // A TTS bundle also has a projector, but it is an audio encoder, not a
        // vision one: calling it "vision" would put it in the wrong group and
        // invite a chat load.
        "tts"
    } else if audio && !vision {
        "asr"
    } else if projector.is_some() {
        // A projector that cannot be read is still a projector; the common case
        // is vision, and mislabelling it "llm" would offer it for plain chat.
        "vision"
    } else if pick("draft").is_some() {
        "speculative"
    } else {
        class.as_str()
    };
    serde_json::json!({
        "name": name,
        "dir": dir,
        "size": size,
        "main": main,
        "projector": projector,
        "draft": pick("draft"),
        "loras": loras,
        "class": class,
        "mtp": mtp,
        "draft_kind": pick("draft").and_then(|d| d.as_str().map(draft_kind_label)),
        "kind": kind,
        "audio": audio,
        "files": files,
    })
}

/// Turns the loose `.gguf` files sitting in the models folder itself into rows.
///
/// Exactly one of them being the main file means the rest are that model's own
/// files, so they belong in one row. Two or more main files means a folder of
/// unrelated models with no way to tell whose projector is whose, so each file
/// keeps a row of its own.
pub fn root_bundles(files: Vec<serde_json::Value>) -> Vec<serde_json::Value> {
    let mut mains = files.iter().filter(|f| f["role"] == "main");
    let (Some(main), None) = (mains.next(), mains.next()) else {
        return files
            .into_iter()
            .map(|f| {
                let name = stem_of(f["filename"].as_str());
                bundle(&name, "", vec![f])
            })
            .collect();
    };
    let name = stem_of(main["filename"].as_str());
    vec![bundle(&name, "", files)]
}

/// The models in `dir`, one row per model, sorted by name.
///
/// Unreadable folders are skipped (a library of what can be read beats a
/// failure that shows nothing); an unreadable `dir` itself is an error, because
/// that is the configuration being wrong rather than a stray file in it.
pub fn scan(dir: &Path) -> Result<Vec<serde_json::Value>, String> {
    let mut bundles = Vec::new();
    let mut loose: Vec<serde_json::Value> = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if path.is_dir() {
            let mut files = Vec::new();
            collect_gguf_files(&path, &path, &mut files);
            sort_files(&mut files);
            if files.is_empty() {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
                .to_string();
            // A folder named for a drafter — `MTP/`, where a HuggingFace
            // download drops a model's MTP head — is that model's drafter, not
            // a model of its own. Its files join the root so they pair with the
            // weights sitting beside the folder, instead of showing up as a
            // second thing to "load".
            if is_drafter_dir(&name) {
                for mut f in files {
                    // The drafter's own checkpoint is a "main" file in its own
                    // folder; anything else in there keeps its role, so a
                    // projector that was downloaded next to the head is still a
                    // projector and not a second drafter.
                    if f["role"] == "main" {
                        f["role"] = serde_json::json!("draft");
                    }
                    loose.push(f);
                }
            } else {
                bundles.push(bundle(&name, &name, files));
            }
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            let filename = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
                .to_string();
            // Same rule as inside a folder: a split model is one model, and the
            // shards after the first are fragments. Without this, pointing the
            // library at a split model's own folder offered three "models" that
            // differed only by shard number.
            if is_later_shard(&filename) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            loose.push(serde_json::json!({
                "filename": filename,
                "role": role_of(&filename),
                "size": size,
                "path": path.to_string_lossy(),
            }));
        }
    }
    // The folder the user pointed the app at is often a single model's own
    // folder — projector, draft checkpoint and bundled head beside the weights.
    // Listing those as five separate models asked which one to load, and every
    // answer except the weights was wrong.
    sort_files(&mut loose);

    // A projector or a drafter often sits beside the model's folder rather than
    // inside it — the usual HuggingFace layout is weights in a subfolder and
    // `mmproj` at the repo root — and that file belongs to the model, not to a
    // row of its own. Attach it when exactly one bundle is missing that file;
    // two candidates on either side means it cannot be known whose it is, and a
    // wrong attachment is worse than an extra row.
    let mut companions = Vec::new();
    let mut standalone = Vec::new();
    for file in loose {
        match file["role"].as_str() {
            Some("projector") | Some("draft") => companions.push(file),
            _ => standalone.push(file),
        }
    }

    let mut rows = bundles;
    rows.extend(root_bundles(standalone));
    for file in companions {
        let role = file["role"].as_str().unwrap_or_default().to_string();
        // Its own level first: an `MTP/` folder beside a checkpoint at the root
        // is that checkpoint's drafter, not the drafter of an unrelated model in
        // a subfolder. Only when nothing at this level can take it does the
        // single-model fallback apply, which is the HuggingFace layout of
        // weights in a subfolder and `mmproj` at the root.
        let mut targets: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b["main"].is_string()
                    && b[role.as_str()].is_null()
                    && b["dir"].as_str().unwrap_or("").is_empty()
            })
            .map(|(i, _)| i)
            .collect();
        if targets.is_empty() {
            targets = rows
                .iter()
                .enumerate()
                .filter(|(_, b)| b["main"].is_string() && b[role.as_str()].is_null())
                .map(|(i, _)| i)
                .collect();
        }
        match targets.as_slice() {
            [only] => {
                let mut files = rows[*only]["files"].as_array().cloned().unwrap_or_default();
                files.push(file.clone());
                let name = rows[*only]["name"].as_str().unwrap_or("model").to_string();
                let dir = rows[*only]["dir"].as_str().unwrap_or("").to_string();
                rows[*only] = bundle(&name, &dir, files);
            }
            _ => rows.push(bundle(&stem_of(file["filename"].as_str()), "", vec![file])),
        }
    }
    rows.sort_by(|a, b| {
        a["name"]
            .as_str()
            .unwrap_or("")
            .cmp(b["name"].as_str().unwrap_or(""))
    });
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A split checkpoint is one model: the shard suffix is not part of its name,
    /// the later shards are not models, and any shard resolves to the first one.
    #[test]
    fn split_gguf_shards_are_one_model() {
        assert_eq!(
            shard_of("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"),
            Some((2, 3))
        );
        assert_eq!(
            shard_of("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
            Some((1, 3))
        );
        assert_eq!(shard_of("model.gguf"), None);
        // Not a split name: the digits must sit where llama.cpp puts them.
        assert_eq!(shard_of("model-2-of-3.gguf"), Some((2, 3)));
        assert_eq!(shard_of("model-00000-of-00003.gguf"), None);

        assert!(is_later_shard("model-00002-of-00003.gguf"));
        assert!(!is_later_shard("model-00001-of-00003.gguf"));
        assert!(!is_later_shard("model.gguf"));

        assert_eq!(
            split_stem("Qwen4-35B-A3B-Q4_K_M-00001-of-00003"),
            "Qwen4-35B-A3B-Q4_K_M"
        );
        assert_eq!(split_stem("Qwen4-35B-A3B-Q4_K_M"), "Qwen4-35B-A3B-Q4_K_M");
        assert_eq!(
            stem_of(Some("a/b/Qwen4-Q4-00003-of-00004.gguf")),
            "Qwen4-Q4"
        );
    }

    #[test]
    fn drafter_folder_names_are_recognised() {
        for name in ["MTP", "mtp", "draft", "EAGLE", "dflash", "DFlash2"] {
            assert!(
                is_drafter_dir(name),
                "{name} should read as a drafter folder"
            );
        }
        for name in ["models", "Qwen3.8-27B", "bge-m3"] {
            assert!(!is_drafter_dir(name), "{name} should not read as a drafter");
        }
    }

    /// One model plus its own files is one row in the library; a folder of
    /// unrelated models keeps one row each.
    #[test]
    fn loose_files_in_the_models_folder_form_one_row() {
        let entry = |filename: &str| {
            serde_json::json!({
                "filename": filename,
                "role": role_of(filename),
                "size": 1u64,
                "path": format!("C:/models/{filename}"),
            })
        };

        let one = root_bundles(vec![
            entry("mmproj-x.gguf"),
            entry("base-model.gguf"),
            entry("dflash-x.gguf"),
        ]);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0]["name"], "base-model");
        assert_eq!(
            one[0]["main"].as_str().and_then(|p| p.rsplit('/').next()),
            Some("base-model.gguf")
        );
        assert!(one[0]["projector"].is_string());
        assert!(one[0]["draft"].is_string());
        assert_eq!(one[0]["files"].as_array().map(Vec::len), Some(3));

        let many = root_bundles(vec![entry("a-model.gguf"), entry("b-model.gguf")]);
        assert_eq!(many.len(), 2);
        assert_eq!(many[0]["name"], "a-model");
        assert_eq!(many[1]["name"], "b-model");
    }

    /// A subfolder named for a drafter is scanned as part of the models next to
    /// it; a subfolder of another model is not.
    #[test]
    fn scan_pairs_a_drafter_folder_with_the_root() {
        let root = std::env::temp_dir().join(format!("nexllama-scan-{}", std::process::id()));
        let mtp = root.join("MTP");
        let other = root.join("other-model");
        std::fs::create_dir_all(&mtp).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(root.join("weights.gguf"), b"not a gguf").unwrap();
        std::fs::write(mtp.join("mtp-head.gguf"), b"not a gguf").unwrap();
        std::fs::write(other.join("other.gguf"), b"not a gguf").unwrap();

        let rows = scan(&root).unwrap();
        assert_eq!(
            rows.len(),
            2,
            "the drafter folder is not a model of its own"
        );
        let names: Vec<&str> = rows.iter().filter_map(|r| r["name"].as_str()).collect();
        assert_eq!(names, ["other-model", "weights"]);
        let weights = &rows[1];
        assert_eq!(
            weights["draft"]
                .as_str()
                .and_then(|p| p.rsplit(['/', '\\']).next()),
            Some("mtp-head.gguf")
        );

        std::fs::remove_dir_all(&root).ok();
    }

    /// A repository named for the head it ships is still a model: unsloth's
    /// `…-MTP-GGUF` holds the weights, and the projector beside them belongs to
    /// that model. Matching "mtp" anywhere in the folder name turned every file
    /// in it into a drafter and surfaced the projector as a model of its own.
    #[test]
    fn a_model_repository_named_for_its_head_is_not_a_drafter_folder() {
        assert!(!is_drafter_dir("unslothQwen3.6-35B-A3B-MTP-GGUF"));
        assert!(!is_drafter_dir("Qwen4-35B-A3B-MTP"));
        assert!(!is_drafter_dir("ggml-orgQwen4-35B-A3B-GGUF"));
        assert!(is_drafter_dir("MTP"));
        assert!(is_drafter_dir("mtp"));
        assert!(is_drafter_dir(" MTP "));
        assert!(is_drafter_dir("EAGLE"));
        assert!(is_drafter_dir("DFlash"));
    }

    #[test]
    fn a_projector_beside_the_weights_in_an_mtp_repo_folder_is_attached() {
        let root = std::env::temp_dir().join(format!("nexllama-mtp-{}", std::process::id()));
        let dir = root.join("unslothQwen3.6-35B-A3B-MTP-GGUF");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"), b"not a gguf").unwrap();
        std::fs::write(dir.join("mmproj-F16.gguf"), b"not a gguf").unwrap();

        let rows = scan(&root).unwrap();
        assert_eq!(rows.len(), 1, "one model, listed once");
        assert_eq!(
            rows[0]["projector"]
                .as_str()
                .and_then(|p| p.rsplit(['/', '\\']).next()),
            Some("mmproj-F16.gguf")
        );
        assert_eq!(
            rows[0]["main"]
                .as_str()
                .and_then(|p| p.rsplit(['/', '\\']).next()),
            Some("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
        );

        std::fs::remove_dir_all(&root).ok();
    }

    /// A sidecar head can be the biggest GGUF with a readable header in its own
    /// folder. It must still never be the model: a head has no trunk, and
    /// loading one as the model is what took the daemon down with an access
    /// violation inside `ggml_can_repeat`.
    #[test]
    fn a_drafter_sidecar_is_never_the_main_weights() {
        let root = std::env::temp_dir().join(format!("nexllama-sidecar-{}", std::process::id()));
        let dir = root.join("ggml-orgQwen4-35B-A3B-GGUF");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
            b"not a gguf",
        )
        .unwrap();
        std::fs::write(dir.join("mmproj-Qwen4-35B-A3B-Q8_0.gguf"), b"not a gguf").unwrap();
        // A minimal, *readable* GGUF header: magic, version, no tensors, no kv.
        let mut head = Vec::new();
        head.extend_from_slice(b"GGUF");
        head.extend_from_slice(&3u32.to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes());
        let mtp = dir.join("mtp-Qwen4-35B-A3B-Q4_0.gguf");
        std::fs::write(&mtp, &head).unwrap();
        assert!(
            gguf_probe::probe(&mtp).is_ok(),
            "the fixture's head has to be readable, or this test proves nothing"
        );

        let rows = scan(&root).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0]["main"]
                .as_str()
                .and_then(|p| p.rsplit(['/', '\\']).next()),
            Some("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        );

        std::fs::remove_dir_all(&root).ok();
    }
}
