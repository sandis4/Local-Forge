//! Подсчёт параметров модели по самим весам: заголовок GGUF или
//! safetensors-хедеры. Имя файла («E2B») показывает только активные
//! параметры, поэтому ему доверять нельзя.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::collections::HashMap;
use std::time::SystemTime;

/// Что нужно и для оценки памяти (KV-кэш), и для распознавания DFlash2.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelInfo {
    /// `general.architecture` (gguf) или `model_type` (safetensors).
    pub arch: String,
    pub params: u64,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub embd: u32,
    pub ctx_max: u32,
    pub vocab: u32,
    /// В GGUF есть `selector_hidden` — это DFlash2 draft, а не обычная модель.
    pub selector: bool,
    /// Dory 2.0: общий блок слоёв повторяется 1..max_loops раз.
    pub dory: bool,
    pub loops: u32,
    pub max_loops: u32,
    pub recurrent_layers: u32,
    pub input_layers: u32,
    pub output_layers: u32,
    pub kv_mode: String,
    /// Dory2: строка вида "M-M-M*..." — M GDP, * attention, - MLP.
    pub layer_pattern: String,
}

fn read_u32<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_str<R: Read>(r: &mut R) -> Option<String> {
    let n = read_u64(r)? as usize;
    if n > 16 * 1024 * 1024 {
        return None;
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b).ok()?;
    Some(String::from_utf8_lossy(&b).into_owned())
}

/// Пропуск значения без чтения в память. `seek_relative` не сбрасывает
/// буфер BufReader — иначе сотни тысяч строк токенизатора в GGUF-метаданных
/// превращались в секунды.
fn skip_value(r: &mut BufReader<File>, kind: u32) -> Option<()> {
    match kind {
        0 | 1 | 7 => r.seek_relative(1).ok()?,
        2 | 3 => r.seek_relative(2).ok()?,
        4 | 5 | 6 => r.seek_relative(4).ok()?,
        10 | 11 | 12 => r.seek_relative(8).ok()?,
        8 => {
            let n = read_u64(r)? as i64;
            r.seek_relative(n).ok()?;
        }
        9 => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            for _ in 0..count {
                skip_value(r, elem)?;
            }
        }
        _ => return None,
    }
    Some(())
}

/// Сумма размерностей всех тензоров из GGUF-заголовка.
pub fn gguf_params(path: &Path) -> Option<u64> {
    let file = File::open(path).ok()?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let _version = read_u32(&mut r)?;
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    for _ in 0..n_kv {
        read_str(&mut r)?;
        let kind = read_u32(&mut r)?;
        skip_value(&mut r, kind)?;
    }
    let mut total: u64 = 0;
    for _ in 0..n_tensors {
        read_str(&mut r)?;
        let nd = read_u32(&mut r)?;
        let mut count: u64 = 1;
        for _ in 0..nd {
            count = count.saturating_mul(read_u64(&mut r)?);
        }
        let _kind = read_u32(&mut r)?;
        let _offset = read_u64(&mut r)?;
        total = total.saturating_add(count);
    }
    Some(total)
}

/// Значение KV-записи GGUF. Массивы (в том числе токенизатор) не читаем,
/// но их длину запоминаем: для словаря она и нужна.
#[derive(Clone, Debug)]
enum KvValue {
    Num(f64),
    Text(String),
    Array(u64),
}

fn read_kv(r: &mut BufReader<File>, kind: u32) -> Option<KvValue> {
    fn take<R: Read, const N: usize>(r: &mut R) -> Option<[u8; N]> {
        let mut b = [0u8; N];
        r.read_exact(&mut b).ok()?;
        Some(b)
    }
    match kind {
        0 => Some(KvValue::Num(take::<_, 1>(r)?[0] as f64)),
        1 => Some(KvValue::Num(take::<_, 1>(r)?[0] as i8 as f64)),
        2 => Some(KvValue::Num(u16::from_le_bytes(take::<_, 2>(r)?) as f64)),
        3 => Some(KvValue::Num(i16::from_le_bytes(take::<_, 2>(r)?) as f64)),
        4 => Some(KvValue::Num(u32::from_le_bytes(take::<_, 4>(r)?) as f64)),
        5 => Some(KvValue::Num(i32::from_le_bytes(take::<_, 4>(r)?) as f64)),
        6 => Some(KvValue::Num(f32::from_le_bytes(take::<_, 4>(r)?) as f64)),
        7 => Some(KvValue::Num(take::<_, 1>(r)?[0] as f64)),
        8 => Some(KvValue::Text(read_str(r)?)),
        9 => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            for _ in 0..count {
                skip_value(r, elem)?;
            }
            Some(KvValue::Array(count))
        }
        10 => Some(KvValue::Num(u64::from_le_bytes(take::<_, 8>(r)?) as f64)),
        11 => Some(KvValue::Num(i64::from_le_bytes(take::<_, 8>(r)?) as f64)),
        12 => Some(KvValue::Num(f64::from_le_bytes(take::<_, 8>(r)?))),
        _ => None,
    }
}

fn kv_num(kv: &HashMap<String, KvValue>, key: &str) -> Option<f64> {
    match kv.get(key)? {
        KvValue::Num(v) => Some(*v),
        _ => None,
    }
}

/// Метаданные GGUF: архитектура, слои, головы для KV, контекст и наличие
/// selector (DFlash2). Тензоры читаем только по именам: параметры уже были
/// посчитаны в `gguf_params` отдельным проходом.
fn gguf_info(path: &Path) -> Option<ModelInfo> {
    let file = File::open(path).ok()?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let _version = read_u32(&mut r)?;
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    let mut kv: HashMap<String, KvValue> = HashMap::new();
    for _ in 0..n_kv {
        let key = read_str(&mut r)?;
        let kind = read_u32(&mut r)?;
        let val = read_kv(&mut r, kind)?;
        kv.insert(key, val);
    }
    let arch = match kv.get("general.architecture") {
        Some(KvValue::Text(s)) => s.clone(),
        _ => String::new(),
    };
    let mut params: u64 = 0;
    let mut selector = false;
    for _ in 0..n_tensors {
        let name = read_str(&mut r)?;
        if name.starts_with("selector_hidden") || name.starts_with("selector_predecessor") {
            selector = true;
        }
        let nd = read_u32(&mut r)?;
        let mut count: u64 = 1;
        for _ in 0..nd {
            count = count.saturating_mul(read_u64(&mut r)?);
        }
        let _kind = read_u32(&mut r)?;
        let _offset = read_u64(&mut r)?;
        params = params.saturating_add(count);
    }
    let num = |suffix: &str| -> Option<u32> {
        if arch.is_empty() {
            return None;
        }
        kv_num(&kv, &format!("{arch}.{suffix}")).map(|v| v as u32)
    };
    let vocab = match kv.get("tokenizer.ggml.tokens") {
        Some(KvValue::Array(n)) => *n as u32,
        _ => num("vocab_size").unwrap_or(0),
    };
    // Считаем поля до передачи `arch` в структуру: замыкание держит
    // его заимствование до конца вызова.
    let layers = num("block_count").unwrap_or(0);
    let heads = num("attention.head_count").unwrap_or(0);
    let kv_heads = num("attention.head_count_kv").unwrap_or(0);
    let embd = num("embedding_length").unwrap_or(0);
    let ctx_max = num("context_length").unwrap_or(0);
    let dory = arch.eq_ignore_ascii_case("dory2");
    let loops = num("num_loops").unwrap_or(0);
    let max_loops = num("loop_conditioning.max_loops").unwrap_or(0);
    let recurrent_layers = num("recurrent_layer_count").unwrap_or(0);
    let input_layers = num("input_layer_count").unwrap_or(0);
    let output_layers = num("output_layer_count").unwrap_or(0);
    let kv_mode = match kv.get(&format!("{arch}.recurrent_kv_cache_mode")) {
        Some(KvValue::Text(s)) => s.clone(),
        _ => String::new(),
    };
    let layer_pattern = match kv.get(&format!("{arch}.layer_pattern")) {
        Some(KvValue::Text(s)) => s.clone(),
        _ => String::new(),
    };
    Some(ModelInfo {
        arch,
        params,
        layers,
        heads,
        kv_heads,
        embd,
        ctx_max,
        vocab,
        selector,
        dory,
        loops,
        max_loops,
        recurrent_layers,
        input_layers,
        output_layers,
        kv_mode,
        layer_pattern,
    })
}

/// Копия подписи файла: путь + время изменения + размер. Нужна, чтобы не
/// перечитывать заголовок на каждом кадре GUI (это было причиной 0.5 fps).
fn file_stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

fn json_u32(v: &serde_json::Value, key: &str) -> Option<u32> {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as u32)
}

/// Метаданные safetensors-модели из config.json.
fn safetensors_info(dir: &Path) -> Option<ModelInfo> {
    let cfg = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&cfg).ok()?;
    let arch = v
        .get("model_type")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    Some(ModelInfo {
        arch,
        params: safetensors_params(dir).unwrap_or(0),
        layers: json_u32(&v, "num_hidden_layers").unwrap_or(0),
        heads: json_u32(&v, "num_attention_heads").unwrap_or(0),
        kv_heads: json_u32(&v, "num_key_value_heads").unwrap_or(0),
        embd: json_u32(&v, "hidden_size").unwrap_or(0),
        ctx_max: json_u32(&v, "max_position_embeddings").unwrap_or(0),
        vocab: json_u32(&v, "vocab_size").unwrap_or(0),
        selector: false,
        dory: false,
        loops: 0,
        max_loops: 0,
        recurrent_layers: 0,
        input_layers: 0,
        output_layers: 0,
        kv_mode: String::new(),
        layer_pattern: String::new(),
    })
}

/// Кэш метаданных: GUI спрашивает оценку памяти каждый кадр, а разбор
/// заголовка GGUF (с токенизатором в KV) — это миллисекунды-секунды.
/// Ключ — путь, значение — подпись файла и результат.
type InfoCache = HashMap<std::path::PathBuf, (Option<(SystemTime, u64)>, Option<ModelInfo>)>;

fn info_cache() -> &'static std::sync::Mutex<InfoCache> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<InfoCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Метаданные модели (GGUF-файл или папка safetensors). Результат кэшируется
/// до изменения файла; при ошибке чтения кэшируется None, чтобы не пытаться
/// разбирать битый файл на каждом кадре.
pub fn model_info(path: &Path) -> Option<ModelInfo> {
    let stamp = file_stamp(path);
    if let Ok(cache) = info_cache().lock() {
        if let Some((cached_stamp, cached)) = cache.get(path) {
            if *cached_stamp == stamp {
                return cached.clone();
            }
        }
    }
    let info = if path.is_dir() {
        safetensors_info(path)
    } else {
        gguf_info(path)
    };
    if let Ok(mut cache) = info_cache().lock() {
        cache.insert(path.to_path_buf(), (stamp, info.clone()));
    }
    info
}

/// Это draft-файл DFlash/DFlash2, а не целевая модель.
pub fn is_dflash_draft(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    gguf_info(path)
        .map(|i| i.selector || i.arch.eq_ignore_ascii_case("dflash"))
        .unwrap_or(false)
}

/// Сумма параметров по всем shard'ам safetensors в папке.
pub fn safetensors_params(dir: &Path) -> Option<u64> {
    let mut total: u64 = 0;
    let mut found = false;
    for entry in std::fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if !path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false)
        {
            continue;
        }
        let Ok(file) = File::open(&path) else { continue };
        let mut r = BufReader::new(file);
        let Some(size) = read_u64(&mut r) else { continue };
        if size == 0 || size > 64 * 1024 * 1024 {
            continue;
        }
        let mut buf = vec![0u8; size as usize];
        if r.read_exact(&mut buf).is_err() {
            continue;
        }
        let Ok(header) = serde_json::from_slice::<serde_json::Value>(&buf) else {
            continue;
        };
        let Some(obj) = header.as_object() else { continue };
        for (name, info) in obj {
            if name == "__metadata__" {
                continue;
            }
            let mut count: u64 = 1;
            if let Some(shape) = info.get("shape").and_then(|s| s.as_array()) {
                for d in shape {
                    count = count.saturating_mul(d.as_u64().unwrap_or(1));
                }
                total = total.saturating_add(count);
            }
        }
        found = true;
    }
    if found {
        Some(total)
    } else {
        None
    }
}

pub fn total_params(path: &Path) -> Option<u64> {
    if path.is_dir() {
        safetensors_params(path)
    } else {
        gguf_params(path)
    }
}

pub fn fmt_params(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.0}M", n as f64 / 1e6)
    } else {
        format!("{:.0}K", n as f64 / 1e3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_sizes() {
        assert_eq!(fmt_params(4_628_569_635), "4.6B");
        assert_eq!(fmt_params(135_000_000), "135M");
        assert_eq!(fmt_params(50_000), "50K");
    }

    fn gguf_with(arch: &str, selector: bool) -> Vec<u8> {
        gguf_with_kv(arch, selector, &[])
    }

    fn gguf_with_kv(arch: &str, selector: bool, extra: &[(&str, u32)]) -> Vec<u8> {
        fn put_str(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes()); // версия
        b.extend_from_slice(&1u64.to_le_bytes()); // тензоров
        b.extend_from_slice(&(1u64 + extra.len() as u64).to_le_bytes()); // KV
        put_str(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes()); // string
        put_str(&mut b, arch);
        for (key, val) in extra {
            put_str(&mut b, key);
            b.extend_from_slice(&4u32.to_le_bytes()); // uint32
            b.extend_from_slice(&val.to_le_bytes());
        }
        put_str(&mut b, if selector { "selector_hidden" } else { "output.weight" });
        b.extend_from_slice(&1u32.to_le_bytes()); // nd
        b.extend_from_slice(&4u64.to_le_bytes()); // dim
        b.extend_from_slice(&0u32.to_le_bytes()); // type
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
        b
    }

    #[test]
    fn detects_dflash2_draft_by_selector() {
        let dir = std::env::temp_dir().join(format!("lf_models_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draft = dir.join("draft.gguf");
        let plain = dir.join("plain.gguf");
        std::fs::write(&draft, gguf_with("dflash", true)).unwrap();
        std::fs::write(&plain, gguf_with("gemma4", false)).unwrap();
        assert!(is_dflash_draft(&draft));
        assert!(!is_dflash_draft(&plain));
        assert_eq!(gguf_params(&draft), Some(4));
        let info = model_info(&plain).unwrap();
        assert_eq!(info.arch, "gemma4");
        assert!(!info.selector);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reads_dory2_loop_metadata() {
        let dir = std::env::temp_dir().join(format!("lf_dory_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dory.gguf");
        std::fs::write(
            &path,
            gguf_with_kv(
                "dory2",
                false,
                &[
                    ("dory2.num_loops", 4),
                    ("dory2.loop_conditioning.max_loops", 4),
                    ("dory2.recurrent_layer_count", 24),
                    ("dory2.input_layer_count", 14),
                    ("dory2.output_layer_count", 14),
                    ("dory2.block_count", 52),
                ],
            ),
        )
        .unwrap();
        let info = model_info(&path).unwrap();
        assert!(info.dory);
        assert_eq!(info.arch, "dory2");
        assert_eq!(info.loops, 4);
        assert_eq!(info.max_loops, 4);
        assert_eq!(info.recurrent_layers, 24);
        assert_eq!(info.layers, 52);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod real_tests {
    use super::*;

    #[test]
    #[ignore]
    fn real_file_counts() {
        let ws = std::path::Path::new("..");
        let q4 = total_params(&ws.join("models_gguf/Forge-1-E2B-Q4_K_M.gguf")).unwrap();
        eprintln!("E2B Q4: {} ({})", fmt_params(q4), q4);
        assert!(q4 > 4_000_000_000 && q4 < 6_000_000_000);
        let qwen = total_params(&ws.join("models_gguf/Forge1-Qwen3.5-9B-Q4_K_M.gguf")).unwrap();
        eprintln!("Qwen 9B: {} ({})", fmt_params(qwen), qwen);
        assert!(qwen > 8_000_000_000 && qwen < 11_000_000_000);
        let gemma = total_params(&ws.join("models/gemma_base")).unwrap();
        eprintln!("gemma_base: {} ({})", fmt_params(gemma), gemma);
        assert!(gemma > 4_500_000_000);
    }
}
