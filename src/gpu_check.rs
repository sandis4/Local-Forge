//! Проверка NVIDIA GPU и последнего драйвера для вкладки «Инструкции».
//! Вся сеть/ WMI-логика — в python/nvidia_check.py, чтобы не тащить в GUI
//! новые зависимости. Здесь только запуск и разбор JSON.

use std::path::Path;
use std::process::{Command, Stdio};
#[cfg(windows)]
use std::os::windows::process::CommandExt;

use serde::Deserialize;

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
pub struct GpuInfo {
    pub ok: bool,
    pub gpu: Option<String>,
    pub laptop: Option<bool>,
    pub device_id: Option<String>,
    pub installed: Option<String>,
    pub latest: Option<String>,
    pub update_available: Option<bool>,
    pub driver_url: Option<String>,
    pub release_date: Option<String>,
    pub source: Option<String>,
    pub error: Option<String>,
    pub latest_error: Option<String>,
}

pub fn run(python: &str, engine: &Path, ws: &Path) -> Result<GpuInfo, String> {
    let mut script = engine.join("nvidia_check.py");
    if !script.exists() {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let cand = dir.join("python").join("nvidia_check.py");
                if cand.exists() {
                    script = cand;
                }
            }
        }
    }
    if !script.exists() {
        return Err(crate::tf!(
            "Нет файла '{}' — проверка NVIDIA недоступна",
            "Missing '{}' — NVIDIA check is unavailable", "Falta «{}»: la comprobación NVIDIA no está disponible",
            script.display()
        )
        .to_string());
    }

    let mut cmd = Command::new(python);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .arg(&script)
        .current_dir(ws)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| crate::tf!("Не удалось запустить {python}: {e}", "Failed to start {python}: {e}", "No se pudo iniciar {python}: {e}").to_string())?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let short: String = err.trim().chars().take(400).collect();
        return Err(crate::tf!("Проверка NVIDIA упала: {short}", "NVIDIA check failed: {short}", "Error en la comprobación NVIDIA: {short}").to_string());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str::<GpuInfo>(text.trim()).map_err(|e| {
        let tail: String = text.chars().rev().take(300).collect::<String>().chars().rev().collect();
        crate::tf!("Не удалось разобрать ответ проверки NVIDIA: {e}. Конец: {tail}",
                   "Could not parse the NVIDIA check response: {e}. Tail: {tail}", "No se pudo analizar la respuesta de la comprobación NVIDIA: {e}. Final: {tail}")
            .to_string()
    })
}

pub fn open_driver_page(url: &str) {
    if url.trim().is_empty() {
        return;
    }
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
}
