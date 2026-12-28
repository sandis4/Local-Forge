//! Модели, загруженные сейчас в память устройства.
//!
//! Опрос идёт отдельным Python-процессом (`python/loaded_models.py`):
//! он смотрит Ollama (`/api/ps`) и процессы llama.cpp/обучения через
//! psutil. Свои чат и обучение GUI знает сам, поэтому сканер помечает
//! их как own и не дублирует.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use serde::Deserialize;

#[derive(Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct LoadedModel {
    /// ollama | llama.cpp | python
    pub source: String,
    pub name: String,
    pub pid: Option<u32>,
    /// Размер в памяти, МБ (RSS процесса или size у Ollama).
    pub size_mb: Option<f64>,
    pub vram_mb: Option<f64>,
    pub ctx: Option<u32>,
    pub port: Option<u32>,
}

#[derive(Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct Report {
    pub ok: bool,
    pub models: Vec<LoadedModel>,
    pub error: Option<String>,
}

/// Запустить опрос в фоне. Возвращает канал с результатом.
fn spawn(python: &str, script: &Path, ws: &Path, self_pid: u32) -> Receiver<Result<Report, String>> {
    let (tx, rx) = channel();
    let python = python.to_string();
    let script = script.to_path_buf();
    let ws = ws.to_path_buf();
    std::thread::spawn(move || {
        let _ = tx.send(run(&python, &script, &ws, self_pid));
    });
    rx
}

fn run(python: &str, script: &Path, ws: &Path, self_pid: u32) -> Result<Report, String> {
    let mut cmd = Command::new(python);
    cmd.arg(script)
        .arg("--self-pid")
        .arg(self_pid.to_string())
        .current_dir(ws)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        // Без консоли: опрос идёт из GUI.
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd
        .output()
        .map_err(|e| crate::tf!("Не удалось запустить {python}: {e}", "Failed to start {python}: {e}", "No se pudo iniciar {python}: {e}").to_string())?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let short: String = err.trim().chars().take(400).collect();
        return Err(crate::tf!(
            "Проверка загруженных моделей упала: {short}",
            "Loaded-models check failed: {short}", "Error en la comprobación de modelos cargados: {short}"
        )
        .to_string());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let report: Report = serde_json::from_str(text.trim()).map_err(|e| {
        let tail: String = text.chars().rev().take(300).collect::<String>().chars().rev().collect();
        crate::tf!(
            "Не удалось разобрать ответ проверки загруженных моделей: {e}. Конец: {tail}",
            "Could not parse the loaded-models response: {e}. Tail: {tail}", "No se pudo analizar la respuesta de modelos cargados: {e}. Final: {tail}"
        )
        .to_string()
    })?;
    if !report.ok {
        return Err(report
            .error
            .unwrap_or_else(|| tr_or("не удалось проверить загруженные модели")));
    }
    Ok(report)
}

fn tr_or(text: &'static str) -> String {
    crate::i18n::tr(text).to_string()
}

/// Где лежит `loaded_models.py`: рядом с main.py, иначе рядом с exe.
fn find_script(engine: &Path) -> Option<PathBuf> {
    let script = engine.join("loaded_models.py");
    if script.is_file() {
        return Some(script);
    }
    let exe = std::env::current_exe().ok()?;
    let cand = exe.parent()?.join("python").join("loaded_models.py");
    if cand.is_file() {
        return Some(cand);
    }
    None
}

/// Состояние фоновой проверки для экрана настроек.
pub struct LoadedModels {
    rx: Option<Receiver<Result<Report, String>>>,
    report: Option<Report>,
    error: Option<String>,
    last: Option<Instant>,
}

impl Default for LoadedModels {
    fn default() -> Self {
        Self { rx: None, report: None, error: None, last: None }
    }
}

impl LoadedModels {
    /// Запустить проверку, если предыдущая завершилась. Ручное обновление
    /// вызывает этот же метод — параллельных Python-процессов не будет.
    pub fn start(&mut self, python: &str, engine: &Path, ws: &Path) {
        if self.rx.is_some() {
            return;
        }
        let Some(script) = find_script(engine) else {
            self.error = Some(
                crate::tf!(
                    "Нет файла '{}' — проверка загруженных моделей недоступна",
                    "Missing '{}' — the loaded-models check is unavailable", "Falta «{}»: la comprobación de modelos cargados no está disponible",
                    engine.join("loaded_models.py").display()
                )
                .to_string(),
            );
            self.last = Some(Instant::now());
            return;
        };
        self.error = None;
        self.last = Some(Instant::now());
        self.rx = Some(spawn(python, &script, ws, std::process::id()));
    }

    /// Забрать результат, если фоновая проверка уже закончилась.
    pub fn poll(&mut self) {
        let outcome = match &self.rx {
            Some(rx) => match rx.try_recv() {
                Ok(res) => Some(res),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Err(tr_or("Проверка загруженных моделей прервана")))
                }
            },
            None => None,
        };
        if let Some(res) = outcome {
            self.rx = None;
            match res {
                Ok(report) => {
                    self.report = Some(report);
                    self.error = None;
                }
                Err(e) => self.error = Some(e),
            }
        }
    }

    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    pub fn due(&self, interval: Duration) -> bool {
        self.rx.is_none()
            && self.last.map(|t| t.elapsed() >= interval).unwrap_or(true)
    }

    pub fn report(&self) -> Option<&Report> {
        self.report.as_ref()
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scanner_report() {
        let text = r#"{"ok":true,"models":[
            {"source":"ollama","name":"dory2:latest","pid":null,"size_mb":4096.0,
             "vram_mb":4096.0,"ctx":4096,"port":null},
            {"source":"llama.cpp","name":"model.gguf","pid":1234,"size_mb":2048.5,
             "vram_mb":null,"ctx":512,"port":8080}
        ],"error":null}"#;
        let r: Report = serde_json::from_str(text).unwrap();
        assert!(r.ok);
        assert_eq!(r.models.len(), 2);
        assert_eq!(r.models[0].source, "ollama");
        assert_eq!(r.models[0].ctx, Some(4096));
        assert_eq!(r.models[1].name, "model.gguf");
        assert_eq!(r.models[1].port, Some(8080));
    }

    #[test]
    fn error_report_is_not_ok() {
        let r: Report = serde_json::from_str(r#"{"ok":false,"models":[],"error":"psutil"}"#).unwrap();
        assert!(!r.ok);
        assert_eq!(r.error.as_deref(), Some("psutil"));
    }
}
