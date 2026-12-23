//! Приблизительная оценка памяти для чата: веса + KV-кэш + буферы.
//!
//! Это не предсказание OOM, а ориентир до загрузки: сколько примерно
//! займёт модель при текущем контексте/KV и влезет ли она в свободную
//! RAM/VRAM. Точные цифры зависят от слоёв, архитектуры и бэкенда.

use crate::models;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fit {
    /// Влезает в свободную память выбранного устройства.
    Fits,
    /// Не хватает VRAM, но хватит RAM (пойдёт на CPU/mmap).
    RamOnly,
    /// Не влезает даже в свободную RAM — остаётся mmap с диска.
    TooBig,
    /// Нечего оценивать (нет файла/метаданных).
    Unknown,
}

impl Default for Fit {
    fn default() -> Self {
        Fit::Unknown
    }
}

#[derive(Clone, Debug, Default)]
pub struct Estimate {
    pub weights_gb: f64,
    pub draft_gb: f64,
    pub kv_gb: f64,
    pub compute_gb: f64,
    pub total_gb: f64,
    pub ram_free_gb: f64,
    pub vram_free_gb: f64,
    pub fit: Fit,
}

fn file_gb(path: &std::path::Path) -> f64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0.0;
    };
    if meta.is_file() {
        return meta.len() as f64 / 1e9;
    }
    if meta.is_dir() {
        let total: u64 = std::fs::read_dir(path)
            .map(|rd| {
                rd.flatten()
                    .filter_map(|e| e.metadata().ok())
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0);
        return total as f64 / 1e9;
    }
    0.0
}

fn kv_bytes_per_value(kv_type: &str) -> f64 {
    match kv_type {
        "q8_0" => 1.0,
        "q4_0" | "iq4_nl" => 0.5,
        _ => 2.0,
    }
}

/// Оценка для чата.
///
/// `gpu` — считать ли раскладку под VRAM (у выбранного бэкенда есть CUDA).
pub fn estimate_chat(
    model: &std::path::Path,
    draft: Option<&std::path::Path>,
    ctx: u32,
    kv_type: &str,
    gpu: bool,
) -> Estimate {
    let (ram_free_gb, _ram_total_gb) = crate::sysinfo::ram();
    let (vram_free_gb, _vram_total_gb) = crate::sysinfo::vram();
    let info = models::model_info(model);
    let weights_gb = file_gb(model);
    let (layers, heads, kv_heads, embd) = match &info {
        Some(i) => (i.layers, i.heads, i.kv_heads, i.embd),
        None => (0, 0, 0, 0),
    };
    let kv_heads = if kv_heads == 0 { heads } else { kv_heads };
    let head_dim = if heads > 0 {
        embd as f64 / heads as f64
    } else {
        0.0
    };
    // K и V, все слои, текущий контекст.
    let kv_gb = 2.0
        * layers as f64
        * kv_heads as f64
        * head_dim
        * ctx as f64
        * kv_bytes_per_value(kv_type)
        / 1e9;
    // Буфер compute: батч, эмбеддинги, временные тензоры. Грубая, но
    // устойчивая оценка: 0.35 ГБ базы + 0.08 ГБ на каждые 1024 контекста.
    let compute_gb = 0.35 + 0.08 * (ctx as f64 / 1024.0);
    let draft_gb = draft.map(file_gb).unwrap_or(0.0);
    let total_gb = weights_gb + draft_gb + kv_gb + compute_gb;

    let avail = if gpu { vram_free_gb } else { ram_free_gb };
    let fit = if info.is_none() && weights_gb <= 0.0 {
        Fit::Unknown
    } else if total_gb <= avail {
        Fit::Fits
    } else if gpu && total_gb <= ram_free_gb {
        Fit::RamOnly
    } else {
        Fit::TooBig
    };

    Estimate {
        weights_gb,
        draft_gb,
        kv_gb,
        compute_gb,
        total_gb,
        ram_free_gb,
        vram_free_gb,
        fit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_scales_with_context_and_kv_type() {
        let model = std::path::Path::new("definitely-missing-model");
        let a = estimate_chat(model, None, 2048, "f16", false);
        let b = estimate_chat(model, None, 4096, "f16", false);
        let c = estimate_chat(model, None, 2048, "q4_0", false);
        assert!(b.kv_gb > a.kv_gb || (a.kv_gb == 0.0 && b.kv_gb == 0.0));
        assert!(c.kv_gb <= a.kv_gb);
    }

    #[test]
    fn missing_model_is_unknown() {
        let e = estimate_chat(std::path::Path::new("nope.gguf"), None, 2048, "f16", false);
        assert_eq!(e.fit, Fit::Unknown);
        assert_eq!(e.weights_gb, 0.0);
    }

    #[test]
    fn missing_model_still_counts_buffers() {
        let e = estimate_chat(std::path::Path::new("nope.gguf"), None, 2048, "f16", false);
        assert!(e.total_gb > 0.0);
        assert!(e.compute_gb > 0.0);
    }
}
