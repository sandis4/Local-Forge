//! Встроенные инструкции Local Forge. Текст живёт в python/docs, чтобы его
//! можно было править без пересборки логики GUI.

use crate::i18n::lang;

pub struct Doc {
    pub id: &'static str,
    pub ru: &'static str,
    pub en: &'static str,
    pub es: &'static str,
}

pub static DOCS: &[Doc] = &[Doc {
    id: "nvidia-gpu",
    ru: include_str!("../python/docs/nvidia_gpu.ru.md"),
    en: include_str!("../python/docs/nvidia_gpu.en.md"),
    es: include_str!("../python/docs/nvidia_gpu.es.md"),
}];

pub fn body(doc: &Doc) -> &'static str {
    match lang() {
        "en" => doc.en,
        "es" => doc.es,
        _ => doc.ru,
    }
}

pub fn title(doc: &Doc) -> &'static str {
    body(doc)
        .lines()
        .next()
        .unwrap_or("")
        .trim_start_matches('#')
        .trim()
}
