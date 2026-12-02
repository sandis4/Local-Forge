//! Проверка обязательных ресурсов при старте: Python, его модули, llama-server.
//!
//! Проверка идёт в фоне и не загружает torch: `find_spec` только ищет пакет.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

/// Модули, без которых не работает ни чат (transformers), ни обучение.
const REQUIRED_MODULES: &str = "['torch','transformers','peft','safetensors','psutil']";

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub python: String,
    /// Реальный sys.executable, если Python ответил.
    pub exe: Option<String>,
    pub python_ok: bool,
    pub missing: Vec<String>,
    /// None — проверить не удалось, false — torch без CUDA.
    pub cuda: Option<bool>,
    pub torch_cuda: Option<String>,
    pub gpu: Option<String>,
    pub llama_ok: bool,
    pub error: Option<String>,
}

pub fn start(python: String, ws: PathBuf) -> Receiver<Report> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let _ = tx.send(probe(&python, &ws));
    });
    rx
}

/// Быстрый опрос: Python запускается, модули установлены, llama-server на месте.
pub fn probe(python: &str, ws: &Path) -> Report {
    let mut r = Report { python: python.to_string(), ..Default::default() };
    let script = format!(
        concat!(
            "import importlib.util as u,json,sys\n",
            "mods={}\n",
            "missing=[m for m in mods if u.find_spec(m) is None]\n",
            "cuda=None;ver=None;gpu=None\n",
            "if 'torch' not in missing:\n",
            "    try:\n",
            "        import torch\n",
            "        cuda=bool(torch.cuda.is_available())\n",
            "        ver=torch.version.cuda\n",
            "        gpu=torch.cuda.get_device_name(0) if cuda else None\n",
            "    except Exception:\n",
            "        cuda=False\n",
            "print(json.dumps({{'exe':sys.executable,'missing':missing,",
            "'cuda':cuda,'torch_cuda':ver,'gpu':gpu}}))"
        ),
        REQUIRED_MODULES
    );

    let mut cmd = Command::new(python);
    cmd.args(["-c", &script])
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Без консоли: проверка идёт при старте GUI.
        cmd.creation_flags(0x0800_0000);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            r.error = Some(e.to_string());
            return r;
        }
    };

    // Python может оказаться Windows Store alias — не ждём вечно.
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if started.elapsed() > Duration::from_secs(25) {
                    let _ = child.kill();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                r.error = Some(e.to_string());
                return r;
            }
        }
    };

    let mut out = String::new();
    if let Some(mut so) = child.stdout.take() {
        let _ = so.read_to_string(&mut out);
    }
    let mut err = String::new();
    if let Some(mut se) = child.stderr.take() {
        let _ = se.read_to_string(&mut err);
    }

    if status.map(|s| s.success()) != Some(true) {
        r.error = Some(if !err.trim().is_empty() {
            err.trim().chars().take(300).collect()
        } else if !out.trim().is_empty() {
            out.trim().chars().take(300).collect()
        } else {
            "Python не запустился".to_string()
        });
        return r;
    }

    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap_or_default();
    r.exe = v.get("exe").and_then(|x| x.as_str()).map(str::to_string);
    r.python_ok = r.exe.is_some();
    r.missing = v
        .get("missing")
        .and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    r.cuda = v.get("cuda").and_then(|x| x.as_bool());
    r.torch_cuda = v
        .get("torch_cuda")
        .and_then(|x| x.as_str())
        .map(str::to_string);
    r.gpu = v.get("gpu").and_then(|x| x.as_str()).map(str::to_string);
    r.llama_ok = ["llama-server.exe", "llama-server"]
        .iter()
        .any(|n| ws.join("llama_bin").join(n).is_file());
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_python_is_reported() {
        let r = probe("definitely-not-python-local-forge", Path::new("."));
        assert!(!r.python_ok);
        assert!(r.error.is_some());
    }
}
