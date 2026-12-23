//! Минимум системной информации без внешних крейтов: ядра, RAM и VRAM.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub fn cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0)
}

static VRAM_CACHE: Mutex<Option<(Instant, (f64, f64))>> = Mutex::new(None);
static VRAM_WORKER: OnceLock<()> = OnceLock::new();

/// Свободная и общая VRAM NVIDIA (ГБ), последнее известное значение.
///
/// `nvidia-smi` — отдельный процесс: на этой машине он иногда отвечает
/// 1.4 с. Звать его из GUI-потока нельзя (кадры падают до 0.5 fps),
/// поэтому опрос идёт в фоновом потоке раз в 3 секунды, а функция только
/// читает кэш и никогда не блокирует.
pub fn vram() -> (f64, f64) {
    // Первый вызов запускает фоновый опрос и сразу отдаёт (0, 0);
    // через пару секунд значение появится в кэше.
    VRAM_WORKER.get_or_init(|| {
        std::thread::spawn(|| loop {
            let val = query_vram().unwrap_or((0.0, 0.0));
            if let Ok(mut guard) = VRAM_CACHE.lock() {
                *guard = Some((Instant::now(), val));
            }
            std::thread::sleep(Duration::from_secs(3));
        });
    });
    match VRAM_CACHE.lock() {
        Ok(guard) => guard.map(|(_, v)| v).unwrap_or((0.0, 0.0)),
        Err(_) => (0.0, 0.0),
    }
}

fn query_vram() -> Option<(f64, f64)> {
    // Имя утилиты — константа, пользовательский ввод сюда не попадает.
    let mut cmd = std::process::Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .args([
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_vram(&String::from_utf8_lossy(&out.stdout))
}

/// "1254, 8151" (MiB) → (свободно ГБ, всего ГБ).
fn parse_vram(text: &str) -> Option<(f64, f64)> {
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let mut parts = line.split(',').map(|s| s.trim().parse::<f64>());
    let free_mb = parts.next()?.ok()?;
    let total_mb = parts.next()?.ok()?;
    if total_mb <= 0.0 {
        return None;
    }
    let to_gb = |mb: f64| mb * 1024.0 * 1024.0 / 1e9;
    Some((to_gb(free_mb), to_gb(total_mb)))
}

#[cfg(windows)]
pub fn ram() -> (f64, f64) {
    #[repr(C)]
    struct MemStatus {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page: u64,
        avail_page: u64,
        total_virt: u64,
        avail_virt: u64,
        avail_ext: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemStatus) -> i32;
    }
    let mut m: MemStatus = unsafe { std::mem::zeroed() };
    m.length = std::mem::size_of::<MemStatus>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
    if ok != 0 {
        (m.avail_phys as f64 / 1e9, m.total_phys as f64 / 1e9)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(target_os = "linux")]
pub fn ram() -> (f64, f64) {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mut total = 0.0;
    let mut avail = 0.0;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("MemTotal:") {
            total = v
                .trim()
                .trim_end_matches(" kB")
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0)
                / 1e6;
        } else if let Some(v) = line.strip_prefix("MemAvailable:") {
            avail = v
                .trim()
                .trim_end_matches(" kB")
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0)
                / 1e6;
        }
    }
    (avail, total)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn ram() -> (f64, f64) {
    (0.0, 0.0)
}

/// Системный акцент Windows — ближайший аналог обоев для Material You.
#[cfg(windows)]
pub fn accent_color() -> Option<[u8; 3]> {
    extern "system" {
        fn DwmGetColorizationColor(color: *mut u32, opaque: *mut i32) -> i32;
    }
    let mut argb: u32 = 0;
    let mut opaque: i32 = 0;
    let ok = unsafe { DwmGetColorizationColor(&mut argb, &mut opaque) };
    if ok != 0 {
        let r = ((argb >> 16) & 0xFF) as u8;
        let g = ((argb >> 8) & 0xFF) as u8;
        let b = (argb & 0xFF) as u8;
        if r as u32 + g as u32 + b as u32 > 24 {
            return Some([r, g, b]);
        }
    }
    None
}

#[cfg(not(windows))]
pub fn accent_color() -> Option<[u8; 3]> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_output() {
        let (free, total) = parse_vram("1254, 8151\n").unwrap();
        assert!((total - 8.55).abs() < 0.1);
        assert!(free < total);
        assert!(parse_vram("").is_none());
        assert!(parse_vram("0, 0").is_none());
    }
}
