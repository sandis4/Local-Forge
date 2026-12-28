//! Модели из других приложений: LM Studio и Ollama.
//!
//! LM Studio хранит обычные GGUF-файлы; Ollama — GGUF-блобы с именами
//! `sha256-*`, на которые ссылаются manifest-файлы.  Модуль находит эти
//! папки, считает модели и отдаёт их для списка моделей Local Forge.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub struct Source {
    pub app: &'static str,
    pub path: PathBuf,
    pub count: usize,
}

pub struct ExtraModel {
    pub label: String,
    pub path: PathBuf,
    pub size_mb: f64,
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

fn expand_home(value: &str) -> Option<PathBuf> {
    let text = value.trim();
    if text.is_empty() {
        return None;
    }
    if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\")) {
        return home_dir().map(|h| h.join(rest));
    }
    Some(PathBuf::from(text))
}

/// Папка моделей LM Studio. Сначала читаем её собственные настройки
/// (`downloadsFolder`), потом проверяем стандартные пути.
pub fn lmstudio_dir() -> Option<PathBuf> {
    let home = home_dir()?;
    let settings = home.join(".lmstudio").join("settings.json");
    if let Ok(text) = fs::read_to_string(&settings) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(folder) = v.get("downloadsFolder").and_then(|x| x.as_str()) {
                if let Some(path) = expand_home(folder) {
                    if path.is_dir() {
                        return Some(path);
                    }
                }
            }
        }
    }
    for rel in [".lmstudio/models", ".cache/lm-studio/models", ".cache/LM-Studio/models"] {
        let path = home.join(rel);
        if path.is_dir() {
            return Some(path);
        }
    }
    None
}

/// Папка моделей Ollama: `OLLAMA_MODELS` или `~/.ollama/models`.
pub fn ollama_dir() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os("OLLAMA_MODELS") {
        let path = PathBuf::from(value);
        if path.is_dir() {
            return Some(path);
        }
    }
    let home = home_dir()?;
    let path = home.join(".ollama").join("models");
    if path.is_dir() {
        Some(path)
    } else {
        None
    }
}

fn is_ollama_root(dir: &Path) -> bool {
    dir.join("manifests").is_dir() && dir.join("blobs").is_dir()
}

fn split_shard(name: &str) -> Option<(String, u32, u32)> {
    let lower = name.to_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let (left, right) = stem.rsplit_once("-of-")?;
    let total: u32 = right.parse().ok()?;
    let (base, part) = left.rsplit_once('-')?;
    let part: u32 = part.parse().ok()?;
    if total < 2 || part == 0 || part > total {
        return None;
    }
    Some((base.to_string(), part, total))
}

fn is_aux_gguf(name: &str) -> bool {
    let low = name.to_lowercase();
    ["mmproj", "projector", "imatrix"]
        .iter()
        .any(|k| low.contains(k))
}

fn rel_label(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn is_gguf_file(path: &Path) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn walk_gguf(dir: &Path, root: &Path, out: &mut Vec<ExtraModel>, depth: usize) {
    if depth > 10 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut groups: HashMap<(String, u32), (Option<PathBuf>, f64, String)> = HashMap::new();
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if !name.starts_with('.') {
                subdirs.push(path);
            }
            continue;
        }
        if !path.is_file() || !name.to_lowercase().ends_with(".gguf") || is_aux_gguf(&name) {
            continue;
        }
        let size_mb = fs::metadata(&path)
            .map(|m| m.len() as f64 / 1_048_576.0)
            .unwrap_or(0.0);
        if let Some((base, part, total)) = split_shard(&name) {
            let key = (base.to_lowercase(), total);
            let slot = groups
                .entry(key)
                .or_insert((None, 0.0, base.clone()));
            slot.1 += size_mb;
            if part == 1 {
                slot.0 = Some(path);
            }
        } else {
            out.push(ExtraModel {
                label: rel_label(root, &path),
                path,
                size_mb,
            });
        }
    }
    for (_, (first, size_mb, _base)) in groups {
        if let Some(path) = first {
            out.push(ExtraModel {
                label: rel_label(root, &path),
                path,
                size_mb,
            });
        }
    }
    for sub in subdirs {
        walk_gguf(&sub, root, out, depth + 1);
    }
}

fn scan_gguf_root(root: &Path) -> Vec<ExtraModel> {
    let mut out = Vec::new();
    walk_gguf(root, root, &mut out, 0);
    out.sort_by(|a, b| a.label.to_lowercase().cmp(&b.label.to_lowercase()));
    out
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 10 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out, depth + 1);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn ollama_name(manifests: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(manifests).unwrap_or(path);
    let parts: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(|s| s.to_string()))
        .collect();
    if parts.len() < 2 {
        return parts.last().cloned().unwrap_or_else(|| path.display().to_string());
    }
    let model = &parts[parts.len() - 2];
    let tag = &parts[parts.len() - 1];
    let mut name = format!("{model}:{tag}");
    if parts.len() >= 4 {
        let namespace = &parts[parts.len() - 3];
        if namespace != "library" {
            name = format!("{namespace}/{name}");
        }
    }
    name
}

fn scan_ollama(root: &Path) -> Vec<ExtraModel> {
    let manifests = root.join("manifests");
    let blobs = root.join("blobs");
    if !manifests.is_dir() || !blobs.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut files = Vec::new();
    collect_files(&manifests, &mut files, 0);
    for file in files {
        let Ok(text) = fs::read_to_string(&file) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Some(layers) = value.get("layers").and_then(|x| x.as_array()) else {
            continue;
        };
        let Some(digest) = layers.iter().find_map(|layer| {
            let media = layer.get("mediaType").and_then(|x| x.as_str()).unwrap_or("");
            if media.contains("image.model") {
                layer.get("digest").and_then(|x| x.as_str())
            } else {
                None
            }
        }) else {
            continue;
        };
        let blob = blobs.join(digest.replace(':', "-"));
        if !blob.is_file() || !is_gguf_file(&blob) {
            continue;
        }
        let size_mb = fs::metadata(&blob)
            .map(|m| m.len() as f64 / 1_048_576.0)
            .unwrap_or(0.0);
        out.push(ExtraModel {
            label: ollama_name(&manifests, &file),
            path: blob,
            size_mb,
        });
    }
    out.sort_by(|a, b| a.label.to_lowercase().cmp(&b.label.to_lowercase()));
    out
}

/// Найти LM Studio/Ollama и вернуть источники, в которых реально есть модели.
pub fn detect_sources() -> Vec<Source> {
    let mut out = Vec::new();
    if let Some(path) = lmstudio_dir() {
        let models = scan_gguf_root(&path);
        if !models.is_empty() {
            out.push(Source {
                app: "LM Studio",
                path,
                count: models.len(),
            });
        }
    }
    if let Some(path) = ollama_dir() {
        let models = scan_ollama(&path);
        if !models.is_empty() {
            out.push(Source {
                app: "Ollama",
                path,
                count: models.len(),
            });
        }
    }
    out
}

pub fn scan_extra_dirs(dirs: &[PathBuf]) -> Vec<ExtraModel> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for dir in dirs {
        let models = if is_ollama_root(dir) {
            scan_ollama(dir)
        } else {
            scan_gguf_root(dir)
        };
        for model in models {
            if seen.insert(model.path.clone()) {
                out.push(model);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "local-forge-sources-{}-{}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn scans_lmstudio_gguf_and_skips_mmproj() {
        let root = temp_dir("lm");
        let repo = root.join("publisher").join("repo");
        fs::create_dir_all(&repo).unwrap();
        for name in [
            "plain-Q4.gguf",
            "split-Q4-00001-of-00002.gguf",
            "split-Q4-00002-of-00002.gguf",
            "mmproj-vision.gguf",
        ] {
            let mut f = fs::File::create(repo.join(name)).unwrap();
            f.write_all(b"GGUF").unwrap();
        }
        let models = scan_gguf_root(&root);
        assert_eq!(models.len(), 2);
        assert!(models.iter().any(|m| m.label.ends_with("plain-Q4.gguf")));
        assert!(models.iter().all(|m| !m.label.contains("mmproj")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scans_ollama_manifest_and_blob() {
        let root = temp_dir("ollama");
        let manifest = root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("little-forge")
            .join("latest");
        fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        fs::create_dir_all(root.join("blobs")).unwrap();
        let digest = "sha256:abcdef";
        let blob = root.join("blobs").join("sha256-abcdef");
        fs::write(&blob, b"GGUF").unwrap();
        let json = format!(
            r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"{digest}"}}]}}"#
        );
        fs::write(&manifest, json).unwrap();
        let models = scan_ollama(&root);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].label, "little-forge:latest");
        assert_eq!(models[0].path, blob);
        let _ = fs::remove_dir_all(&root);
    }
}
