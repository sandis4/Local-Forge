//! Единые настройки приложения: внешний вид, параметры чата,
//! обучение по умолчанию и пути. Хранятся в %APPDATA%\LocalForge.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub dark: bool,
    /// true-black dark palette for OLED displays.
    pub oled: bool,
    /// ru | en | es — язык интерфейса (см. i18n.rs).
    pub lang: String,
    /// chat | experiment | train — что пользователь любит делать;
    /// определяет стартовые настройки, выбранные в онбординге/Настройках.
    #[serde(default = "profile_default")]
    pub profile: String,
    /// "#rrggbb" или "system" — брать системный акцент.
    pub seed: String,
    pub chat_threads: u32,
    pub chat_ctx: u32,
    pub chat_kv: String,
    /// Экспериментальный ленивый MoE: эксперты читаются с SSD по требованию.
    pub chat_moe_lazy: bool,
    /// DFlash2: спекулятивное декодирование с draft-моделью (GGUF).
    pub chat_dflash: bool,
    /// Путь к draft GGUF; пусто — авто-поиск в models_gguf.
    pub chat_dflash_path: String,
    /// Dory 2.0: число циклов (0 = из метаданных модели).
    pub chat_dory_loops: u8,
    /// Dory 2.0: "per_loop" | "last_loop" | "" (из модели).
    pub chat_dory_kv_mode: String,
    /// auto | cpu | cuda — где считать чат и обучение.
    pub device: String,
    pub chat_max_tokens: u32,
    pub chat_temp: f32,
    /// Публичный OpenAI-совместимый API к текущей модели (Radmin VPN).
    pub chat_api: bool,
    pub chat_api_port: u32,
    /// Пусто — автоопределение Radmin VPN; иначе конкретный IP.
    pub chat_api_host: String,
    /// Включённые режимы чата: агент, размышление, веб-поиск.
    pub chat_agent: bool,
    pub chat_think: bool,
    pub chat_web: bool,
    /// duckduckgo | bing | google | yandex
    pub chat_web_engine: String,
    /// Папка проекта для агента; пусто — рабочая папка.
    pub agent_root: String,
    /// Добавленные пользователем проекты и активный из них.
    pub projects: Vec<String>,
    pub active_project: String,
    /// Автор, чьи релизы показывать первыми в хабе.
    pub hf_user: String,
    /// unsloth | runnable — какие кванты собирать в ленту.
    pub hub_quants: String,
    pub train_preset: String,
    /// Пусто — определить автоматически.
    pub python: String,
    pub engine: String,
    /// Дополнительные папки моделей (LM Studio, Ollama, …).
    pub extra_model_dirs: Vec<String>,
    /// Первый запуск: показываем welcome-онбординг.
    #[serde(default = "welcome_default")]
    pub welcome_done: bool,
}

fn welcome_default() -> bool {
    true
}

fn profile_default() -> String {
    "chat".into()
}

/// Стартовые настройки под то, что пользователь любит делать.
/// Меняет только значения по умолчанию; пользователь может поправить их
/// в Настройках. Неизвестный профиль считается `chat`.
pub fn apply_profile(s: &mut AppSettings, profile: &str) {
    let profile = match profile {
        "experiment" | "train" => profile,
        _ => "chat",
    };
    s.profile = profile.to_string();
    match profile {
        "experiment" => {
            s.chat_agent = true;
            s.chat_think = true;
            s.chat_web = false;
            s.chat_max_tokens = 512;
            s.train_preset = "work".into();
            s.hub_quants = "unsloth".into();
        }
        "train" => {
            s.chat_agent = false;
            s.chat_think = false;
            s.chat_web = false;
            s.chat_max_tokens = 256;
            s.train_preset = "max".into();
            s.hub_quants = "runnable".into();
        }
        _ => {
            s.chat_agent = false;
            s.chat_think = false;
            s.chat_web = false;
            s.chat_max_tokens = 256;
            s.train_preset = "work".into();
            s.hub_quants = "runnable".into();
        }
    }
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            dark: false,
            oled: false,
            lang: "ru".into(),
            profile: "chat".into(),
            seed: "system".into(),
            chat_threads: 8,
            chat_ctx: 2048,
            chat_kv: "f16".into(),
            chat_moe_lazy: false,
            chat_dflash: false,
            chat_dflash_path: String::new(),
            chat_dory_loops: 0,
            chat_dory_kv_mode: String::new(),
            device: "auto".into(),
            chat_max_tokens: 256,
            chat_temp: 0.7,
            chat_api: false,
            chat_api_port: 8000,
            chat_api_host: String::new(),
            chat_agent: false,
            chat_think: false,
            chat_web: false,
            chat_web_engine: "duckduckgo".into(),
            agent_root: String::new(),
            projects: Vec::new(),
            active_project: String::new(),
            hf_user: "YoSaNoo".into(),
            hub_quants: "runnable".into(),
            train_preset: "work".into(),
            python: String::new(),
            engine: String::new(),
            extra_model_dirs: Vec::new(),
            welcome_done: false,
        }
    }
}

pub fn path() -> Option<PathBuf> {
    if let Ok(appdata) = std::env::var("APPDATA") {
        let dir = PathBuf::from(appdata).join("LocalForge");
        let _ = std::fs::create_dir_all(&dir);
        return Some(dir.join("settings.json"));
    }
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.join("local-forge.json"))
}

pub fn load() -> AppSettings {
    let Some(p) = path() else {
        return AppSettings::default();
    };
    if !p.exists() {
        return AppSettings::default();
    }
    // Файл есть — значит, пользователь уже запускал программу. Даже если
    // он повреждён или начинается с BOM, не показываем онбординг заново.
    let text = std::fs::read_to_string(p).unwrap_or_default();
    parse_settings(&text)
}

fn parse_settings(text: &str) -> AppSettings {
    let clean = text.trim_start_matches('\u{feff}');
    serde_json::from_str(clean).unwrap_or_else(|_| {
        let mut s = AppSettings::default();
        s.welcome_done = true;
        s
    })
}

pub fn save(s: &AppSettings) {
    if let Some(p) = path() {
        if let Ok(text) = serde_json::to_string_pretty(s) {
            let _ = std::fs::write(p, text);
        }
    }
}

pub fn parse_seed(text: &str) -> Option<[u8; 3]> {
    let t = text.trim().trim_start_matches('#');
    if t.len() != 6 {
        return None;
    }
    Some([
        u8::from_str_radix(&t[0..2], 16).ok()?,
        u8::from_str_radix(&t[2..4], 16).ok()?,
        u8::from_str_radix(&t[4..6], 16).ok()?,
    ])
}

pub fn seed_hex(seed: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", seed[0], seed[1], seed[2])
}

/// Цвет схемы с учётом режима "system".
pub fn resolve_seed(text: &str) -> [u8; 3] {
    if text.trim() == "system" {
        return crate::sysinfo::accent_color().unwrap_or(crate::color::DEFAULT_SEED);
    }
    parse_seed(text).unwrap_or(crate::color::DEFAULT_SEED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_settings_need_welcome() {
        assert!(!AppSettings::default().welcome_done);
    }

    #[test]
    fn old_settings_are_already_welcomed() {
        let s: AppSettings = serde_json::from_str(r#"{"lang":"en","dark":true}"#).unwrap();
        assert!(s.welcome_done);
        assert!(!s.oled);
        assert!(s.extra_model_dirs.is_empty());
        assert_eq!(s.profile, "chat");
    }

    #[test]
    fn bom_and_broken_settings_are_not_first_run() {
        let good = parse_settings("\u{feff}{\"lang\":\"en\"}");
        assert_eq!(good.lang, "en");
        assert!(good.welcome_done);
        let broken = parse_settings("not json");
        assert!(broken.welcome_done);
    }

    #[test]
    fn profiles_pick_starter_settings() {
        let mut s = AppSettings::default();
        apply_profile(&mut s, "experiment");
        assert_eq!(s.profile, "experiment");
        assert!(s.chat_agent);
        assert!(s.chat_think);
        assert!(!s.chat_web);
        assert_eq!(s.chat_max_tokens, 512);
        assert_eq!(s.hub_quants, "unsloth");
        assert_eq!(s.train_preset, "work");

        apply_profile(&mut s, "train");
        assert_eq!(s.profile, "train");
        assert!(!s.chat_agent);
        assert!(!s.chat_think);
        assert_eq!(s.chat_max_tokens, 256);
        assert_eq!(s.train_preset, "max");
        assert_eq!(s.hub_quants, "runnable");

        apply_profile(&mut s, "chat");
        assert_eq!(s.profile, "chat");
        assert!(!s.chat_agent);
        assert_eq!(s.chat_max_tokens, 256);
        assert_eq!(s.train_preset, "work");

        apply_profile(&mut s, "unknown");
        assert_eq!(s.profile, "chat");
    }
}
