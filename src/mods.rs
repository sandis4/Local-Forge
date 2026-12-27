//! Моды Local Forge.
//!
//! Каждая папка в `%APPDATA%\LocalForge\mods` (на Linux —
//! `~/.config/LocalForge/mods`) может содержать `mod.json` с описанием
//! MCP-сервера.  Агент запускает эти серверы в Python-движке
//! (`python/mods.py`); GUI здесь только показывает список модов, открывает
//! папку и умеет создать готовый пример MCP-сервера.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

const EXAMPLE_MANIFEST: &str = include_str!("mod_templates/mod.json");
const EXAMPLE_SERVER: &str = include_str!("mod_templates/server.py");

#[derive(Clone)]
pub struct ModEntry {
    pub folder: String,
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    pub enabled: bool,
    pub mcp_ok: bool,
    pub error: Option<String>,
}

#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    description: String,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    mcp: Option<serde_json::Value>,
}

fn default_true() -> bool {
    true
}

pub fn mods_dir() -> PathBuf {
    crate::activity::data_dir()
        .map(|d| d.join("mods"))
        .unwrap_or_else(|| PathBuf::from("mods"))
}

pub fn ensure_dir() -> Result<PathBuf, String> {
    let dir = mods_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

pub fn scan() -> Vec<ModEntry> {
    scan_dir(&mods_dir())
}

fn scan_dir(base: &Path) -> Vec<ModEntry> {
    let mut out = Vec::new();
    let Ok(read) = fs::read_dir(base) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = read
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for folder in dirs {
        let manifest_path = folder.join("mod.json");
        if !manifest_path.is_file() {
            continue;
        }
        let folder_name = folder
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let text = match fs::read_to_string(&manifest_path) {
            Ok(t) => t,
            Err(e) => {
                out.push(ModEntry {
                    folder: folder_name.clone(),
                    id: folder_name.clone(),
                    name: folder_name,
                    version: String::new(),
                    description: String::new(),
                    enabled: false,
                    mcp_ok: false,
                    error: Some(format!("mod.json: {e}")),
                });
                continue;
            }
        };
        let manifest: Manifest = match serde_json::from_str(&text) {
            Ok(m) => m,
            Err(e) => {
                out.push(ModEntry {
                    folder: folder_name.clone(),
                    id: folder_name.clone(),
                    name: folder_name,
                    version: String::new(),
                    description: String::new(),
                    enabled: false,
                    mcp_ok: false,
                    error: Some(format!("mod.json: {e}")),
                });
                continue;
            }
        };
        let id = if manifest.id.trim().is_empty() {
            folder_name.clone()
        } else {
            manifest.id.trim().to_string()
        };
        let name = if manifest.name.trim().is_empty() {
            folder_name.clone()
        } else {
            manifest.name.trim().to_string()
        };
        let command_ok = manifest
            .mcp
            .as_ref()
            .and_then(|v| v.get("command"))
            .and_then(|v| v.as_str())
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        let mut error = None;
        if !command_ok {
            error = Some("mcp.command is missing".to_string());
        }
        out.push(ModEntry {
            folder: folder_name,
            id,
            name,
            version: manifest.version.trim().to_string(),
            description: manifest.description.trim().to_string(),
            enabled: manifest.enabled,
            mcp_ok: command_ok,
            error,
        });
    }
    out
}

/// Создать готовый пример MCP-мода (`example-mcp`, `example-mcp-2`, …).
pub fn create_example() -> Result<PathBuf, String> {
    let base = ensure_dir()?;
    create_example_in(&base)
}

fn create_example_in(base: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(base).map_err(|e| format!("{}: {e}", base.display()))?;
    let mut name = "example-mcp".to_string();
    let mut n = 1u32;
    while base.join(&name).exists() {
        n += 1;
        name = format!("example-mcp-{n}");
    }
    let folder = base.join(&name);
    fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let manifest = EXAMPLE_MANIFEST.replace(
        "\"id\": \"example-mcp\"",
        &format!("\"id\": \"{name}\""),
    );
    let result = (|| -> Result<(), String> {
        fs::write(folder.join("mod.json"), manifest)
            .map_err(|e| format!("mod.json: {e}"))?;
        fs::write(folder.join("server.py"), EXAMPLE_SERVER)
            .map_err(|e| format!("server.py: {e}"))?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_dir_all(&folder);
        return Err(e);
    }
    Ok(folder)
}

pub fn open_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(windows)]
    let result = Command::new("explorer").arg(path).spawn();
    #[cfg(target_os = "linux")]
    let result = Command::new("xdg-open").arg(path).spawn();
    #[cfg(target_os = "macos")]
    let result = Command::new("open").arg(path).spawn();
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    let result: Result<std::process::Child, std::io::Error> = Err(std::io::Error::new(
        std::io::ErrorKind::Other,
        "opening a folder is not supported on this platform",
    ));
    result.map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_and_scans_example_mod() {
        let base = std::env::temp_dir().join(format!("local-forge-mods-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let folder = create_example_in(&base).unwrap();
        assert!(folder.join("mod.json").is_file());
        assert!(folder.join("server.py").is_file());
        let folder_name = folder.file_name().unwrap().to_string_lossy().to_string();
        let manifest = fs::read_to_string(folder.join("mod.json")).unwrap();
        assert!(manifest.contains(&format!("\"id\": \"{folder_name}\"")));
        let entries = scan_dir(&base);
        assert_eq!(entries.len(), 1);
        assert!(entries[0].mcp_ok);
        assert!(entries[0].enabled);
        assert!(entries[0].error.is_none());
        let _ = fs::remove_dir_all(&base);
    }
}
