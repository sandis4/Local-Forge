//! GUI на egui в стиле Material 3 (Material You, как на Pixel).

use crate::i18n::tr;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, TryRecvError};

use eframe::egui::{self, RichText, ScrollArea};

use crate::chat::Chat;
use crate::chat_store::{ChatSession, ChatStore};
use crate::docs;
use crate::downloads::Downloads;
use crate::folders::{FolderPicker, PickerResult};
use crate::gpu_check::{self, GpuInfo};
use crate::loaded::LoadedModels;
use crate::parse::{human_duration, Stats};
use crate::runner::Runner;
use crate::theme::{self, ok_color, ButtonKind, Theme};
use crate::validate::{self, Report, Settings};
use crate::Launch;

const LOG_LIMIT: usize = 600;

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Chat,
    Train,
    Download,
    Docs,
    Settings,
}

fn tab_label(tab: Tab) -> &'static str {
    match tab {
        Tab::Chat => tr("Чат"),
        Tab::Train => tr("Обучение"),
        Tab::Download => tr("Хаб моделей"),
        Tab::Docs => tr("Инструкции"),
        Tab::Settings => tr("Настройки"),
    }
}


#[derive(PartialEq, Clone, Copy)]
enum Phase {
    Setup,
    Running,
    Done,
}

enum CheckState {
    Idle,
    Running(Receiver<Result<Report, String>>),
    Done(Report),
    Failed(String),
}

enum DocsCheckState {
    Idle,
    Running(Receiver<Result<GpuInfo, String>>),
    Done(GpuInfo),
    Failed(String),
}

#[derive(Clone)]
struct Form {
    model: String,
    train_file: String,
    val_file: String,
    out: String,
    identity_file: String,
    epochs: String,
    lr: String,
    max_grad_norm: String,
    warmup_ratio: String,
    max_length: String,
    max_samples: String,
    batch_size: String,
    grad_accum: String,
    save_steps: String,
    lora_r: String,
    lora_alpha: String,
    lora_plus_ratio: String,
    tune_mode: String,
    preset: String,
    dtype: String,
    amp: bool,
    amp_dtype: String,
    grad_checkpointing: bool,
    optimizer: String,
    lisa_layers: String,
    lisa_interval: String,
    quant4: String,
    moe_lazy: bool,
    cpuandgpu: bool,
    attn: String,
    liger: bool,
    compile: bool,
    replay_file: String,
    replay_ratio: String,
    kl_anchor: String,
    objective: String,
    orpo_file: String,
    orpo_beta: String,
    heretic_trials: String,
    heretic_startup_trials: String,
    heretic_quant: String,
    group_by_length: bool,
    packing: bool,
    kd: bool,
    kd_weight: String,
    kd_top_k: String,
    cache: bool,
    extra: String,
}

fn num_or<T: std::str::FromStr>(s: &str, default: T) -> T {
    s.trim().parse().unwrap_or(default)
}

fn opt_num<T: std::str::FromStr>(s: &str) -> Option<T> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        t.parse().ok()
    }
}

impl Form {
    fn from_launch(l: &Launch) -> Self {
        Self {
            model: l.model.clone(),
            train_file: l.data.clone(),
            val_file: l.val_file.clone(),
            out: l.out.clone(),
            identity_file: l.identity_file.clone(),
            epochs: l.epochs.to_string(),
            lr: format!("{}", l.lr),
            max_grad_norm: format!("{}", l.max_grad_norm),
            warmup_ratio: format!("{}", l.warmup_ratio),
            max_length: l.max_length.map(|v| v.to_string()).unwrap_or_default(),
            max_samples: l.max_samples.map(|v| v.to_string()).unwrap_or_default(),
            batch_size: l.batch_size.map(|v| v.to_string()).unwrap_or_default(),
            grad_accum: l.grad_accum.map(|v| v.to_string()).unwrap_or_default(),
            save_steps: l.save_steps.map(|v| v.to_string()).unwrap_or_default(),
            lora_r: l.lora_r.map(|v| v.to_string()).unwrap_or_default(),
            lora_alpha: l.lora_alpha.map(|v| v.to_string()).unwrap_or_default(),
            lora_plus_ratio: format!("{}", l.lora_plus_ratio),
            tune_mode: l.tune_mode.clone(),
            preset: l.preset.clone(),
            dtype: l.dtype.clone(),
            amp: l.amp,
            amp_dtype: l.amp_dtype.clone().unwrap_or_else(|| "auto".into()),
            grad_checkpointing: l.grad_checkpointing,
            optimizer: l.optimizer.clone().unwrap_or_else(|| "auto".into()),
            lisa_layers: l.lisa_layers.map(|v| v.to_string()).unwrap_or_default(),
            lisa_interval: l.lisa_interval.map(|v| v.to_string()).unwrap_or_default(),
            quant4: l.quant4.clone(),
            moe_lazy: l.moe_lazy,
            cpuandgpu: l.cpuandgpu,
            attn: l.attn.clone(),
            liger: l.liger,
            compile: l.compile,
            replay_file: l.replay_file.clone(),
            replay_ratio: format!("{}", l.replay_ratio),
            kl_anchor: format!("{}", l.kl_anchor),
            objective: l.objective.clone(),
            orpo_file: l.orpo_file.clone(),
            orpo_beta: format!("{}", l.orpo_beta),
            heretic_trials: l.heretic_trials.to_string(),
            heretic_startup_trials: l.heretic_startup_trials.to_string(),
            heretic_quant: l.heretic_quant.clone(),
            group_by_length: l.group_by_length,
            packing: l.packing,
            kd: l.kd,
            kd_weight: format!("{}", l.kd_weight),
            kd_top_k: l.kd_top_k.to_string(),
            cache: l.cache,
            extra: l.extra.join(" "),
        }
    }

    fn settings(&self) -> Settings {
        Settings {
            model: self.model.trim().to_string(),
            train_file: self.train_file.trim().to_string(),
            val_file: self.val_file.trim().to_string(),
            out: self.out.trim().to_string(),
            identity_file: self.identity_file.trim().to_string(),
            epochs: num_or(&self.epochs, 1),
            lr: num_or(&self.lr, 2e-5),
            max_grad_norm: num_or(&self.max_grad_norm, 1.0),
            warmup_ratio: num_or(&self.warmup_ratio, 0.05),
            max_length: num_or(&self.max_length, 512),
            max_samples: opt_num(&self.max_samples),
            batch_size: num_or(&self.batch_size, 1),
            grad_accum: num_or(&self.grad_accum, 8),
            save_steps: num_or(&self.save_steps, 50),
            lora_r: num_or(&self.lora_r, 8),
            lora_alpha: num_or(&self.lora_alpha, 16),
            lora_plus_ratio: num_or(&self.lora_plus_ratio, 0.0),
            tune_mode: self.tune_mode.clone(),
            preset: self.preset.clone(),
            dtype: self.dtype.clone(),
            amp: self.amp,
            amp_dtype: self.amp_dtype.clone(),
            grad_checkpointing: self.grad_checkpointing,
            optimizer: self.optimizer.clone(),
            lisa_layers: num_or(&self.lisa_layers, 0),
            lisa_interval: num_or(&self.lisa_interval, 50),
            quant4: self.quant4.clone(),
            moe_lazy: self.moe_lazy,
            attn: self.attn.clone(),
            liger: self.liger,
            compile: self.compile,
            replay_file: self.replay_file.trim().to_string(),
            replay_ratio: num_or(&self.replay_ratio, 0.2),
            kl_anchor: num_or(&self.kl_anchor, 0.0),
            objective: self.objective.clone(),
            orpo_file: self.orpo_file.trim().to_string(),
            orpo_beta: num_or(&self.orpo_beta, 0.1),
            group_by_length: self.group_by_length,
            packing: self.packing,
            kd: self.kd,
            kd_weight: num_or(&self.kd_weight, 0.5),
            kd_top_k: num_or(&self.kd_top_k, 8),
            cache: self.cache,
        }
    }

    fn launch(&self, base: &Launch) -> Launch {
        // Общие поля берём из settings() — единый источник значений формы.
        // Поля «авто» (пусто/None) остаются None: тренер сам выберет значение.
        let s = self.settings();
        let mut l = base.clone();
        l.model = s.model;
        l.data = s.train_file;
        l.val_file = s.val_file;
        l.identity_file = s.identity_file;
        l.out = s.out;
        l.preset = s.preset;
        l.epochs = s.epochs;
        l.lr = s.lr;
        l.max_grad_norm = s.max_grad_norm;
        l.warmup_ratio = s.warmup_ratio;
        l.save_steps = opt_num(&self.save_steps);
        l.max_samples = s.max_samples;
        l.max_length = opt_num(&self.max_length);
        l.batch_size = opt_num(&self.batch_size);
        l.grad_accum = opt_num(&self.grad_accum);
        l.lora_r = opt_num(&self.lora_r);
        l.lora_alpha = opt_num(&self.lora_alpha);
        l.lora_plus_ratio = s.lora_plus_ratio;
        l.tune_mode = s.tune_mode;
        l.dtype = s.dtype;
        l.amp = s.amp;
        l.amp_dtype = if s.amp_dtype == "auto" {
            None
        } else {
            Some(s.amp_dtype)
        };
        l.grad_checkpointing = s.grad_checkpointing;
        l.optimizer = if s.optimizer == "auto" {
            None
        } else {
            Some(s.optimizer)
        };
        l.lisa_layers = opt_num(&self.lisa_layers);
        l.lisa_interval = opt_num(&self.lisa_interval);
        l.quant4 = s.quant4;
        l.moe_lazy = s.moe_lazy;
        l.cpuandgpu = self.cpuandgpu;
        l.attn = s.attn;
        l.liger = s.liger;
        l.compile = s.compile;
        l.replay_file = s.replay_file;
        l.replay_ratio = s.replay_ratio;
        l.kl_anchor = s.kl_anchor;
        l.objective = s.objective;
        l.orpo_file = s.orpo_file;
        l.orpo_beta = s.orpo_beta;
        l.heretic_trials = num_or(&self.heretic_trials, 3);
        l.heretic_startup_trials = num_or(&self.heretic_startup_trials, 1);
        l.heretic_quant = self.heretic_quant.clone();
        l.group_by_length = s.group_by_length;
        l.packing = s.packing;
        l.kd = s.kd;
        l.kd_weight = s.kd_weight;
        l.kd_top_k = s.kd_top_k;
        l.cache = s.cache;
        l.extra = self.extra.split_whitespace().map(|s| s.to_string()).collect();
        l
    }
}

struct SetupState {
    rx: Option<std::sync::mpsc::Receiver<crate::setup_check::Report>>,
    report: Option<crate::setup_check::Report>,
    dismissed: bool,
}

impl Default for SetupState {
    fn default() -> Self {
        Self { rx: None, report: None, dismissed: false }
    }
}

pub struct GuiApp {
    theme: Theme,
    base: Launch,
    form: Form,
    check: CheckState,
    checked_sig: Option<Settings>,
    plan_applied: bool,
    pending_start: bool,
    scroll_top: bool,
    initializing: bool,
    splash_until: std::time::Instant,
    splash_alpha: f32,
    splash_fading: bool,
    theme_dark: bool,
    theme_oled: bool,
    seed: [u8; 3],
    settings: crate::settings::AppSettings,
    theme_anim: Option<(crate::theme::Palette, f32)>,
    content_alpha: f32,
    folder_pick: Option<FolderPicker>,
    cmd_input: String,
    cmd_status: String,
    tab: Tab,
    chat: Chat,
    chats: ChatStore,
    active_chat: Option<String>,
    chats_dirty: bool,
    chat_save_at: std::time::Instant,
    downloads: Downloads,
    phase: Phase,
    runner: Option<Runner>,
    stats: Stats,
    log: VecDeque<String>,
    paused: bool,
    quitting: bool,
    exit_code: Option<i32>,
    error: Option<String>,
    setup: SetupState,
    docs_check: DocsCheckState,
    docs_selected: usize,
    loaded_models: LoadedModels,
    mods_note: Option<String>,
    welcome: Option<crate::onboarding::Onboarding>,
    heretic_memorial: bool,
}

const BOOL_FLAGS: &[&str] = &[
    "amp", "no_amp", "no_grad_checkpointing", "gradient_checkpointing",
    "liger", "compile", "packing", "group_by_length", "cache", "no_cache",
    "auto", "no_auto", "no_state_save", "no_resume_state", "kd", "moe_lazy", "cpuandgpu",
];

/// Разбивает строку команды на флаги с учётом кавычек и `--flag=value`.
fn command_flags(text: &str) -> Vec<(String, Option<String>)> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in text.chars() {
        match ch {
            '"' | '\'' if quote.is_none() => quote = Some(ch),
            c if Some(c) == quote => quote = None,
            c if c.is_whitespace() && quote.is_none() => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() && !tokens[i].starts_with("--") {
        i += 1;
    }
    while i < tokens.len() {
        let token = &tokens[i];
        if !token.starts_with("--") {
            i += 1;
            continue;
        }
        let body = token.trim_start_matches("--");
        let (key, inline) = match body.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (body.to_string(), None),
        };
        let key = key.to_lowercase().replace('-', "_");
        let is_bool = BOOL_FLAGS.contains(&key.as_str());
        let mut value = inline;
        if value.is_none()
            && !is_bool
            && i + 1 < tokens.len()
            && !tokens[i + 1].starts_with("--")
        {
            value = Some(tokens[i + 1].clone());
            i += 1;
        }
        out.push((key, value));
        i += 1;
    }
    out
}

/// Применяет флаги main.py к форме. Возвращает (применено, в extra, ошибки).
fn apply_flags(form: &mut Form, text: &str) -> (usize, usize, Vec<String>) {
    let flags = command_flags(text);
    let mut applied = 0usize;
    let mut problems = Vec::new();
    let mut extra: Vec<String> = Vec::new();

    for (key, value) in flags {
        let v = value.clone().unwrap_or_default();
        let need = |v: &str, k: &str, problems: &mut Vec<String>| -> Option<String> {
            if v.is_empty() {
                problems.push(crate::tf!("--{k} без значения", "--{k} without a value", "--{k} sin valor"));
                None
            } else {
                Some(v.to_string())
            }
        };
        if let Some(slot) = form_text_field(form, &key) {
            if let Some(x) = need(&v, &key, &mut problems) {
                *slot = x;
                applied += 1;
            }
            continue;
        }
        let flag: Option<(&mut bool, bool)> = match key.as_str() {
            "amp" => Some((&mut form.amp, true)),
            "no_amp" => Some((&mut form.amp, false)),
            "no_grad_checkpointing" => Some((&mut form.grad_checkpointing, false)),
            "gradient_checkpointing" => Some((&mut form.grad_checkpointing, true)),
            "liger" => Some((&mut form.liger, true)),
            "compile" => Some((&mut form.compile, true)),
            "packing" => Some((&mut form.packing, true)),
            "group_by_length" => Some((&mut form.group_by_length, true)),
            "kd" => Some((&mut form.kd, true)),
            "moe_lazy" => Some((&mut form.moe_lazy, true)),
            "cpuandgpu" => Some((&mut form.cpuandgpu, true)),
            "cache" => Some((&mut form.cache, true)),
            "no_cache" => Some((&mut form.cache, false)),
            _ => None,
        };
        if let Some((slot, on)) = flag {
            *slot = on;
            applied += 1;
            continue;
        }
        let mut piece = format!("--{key}");
        if let Some(v) = value {
            if v.contains(' ') {
                piece.push_str(&format!(" \"{v}\""));
            } else {
                piece.push(' ');
                piece.push_str(&v);
            }
        }
        extra.push(piece);
        applied += 1;
    }

    form.extra = extra.join(" ");
    (applied - extra.len(), extra.len(), problems)
}

/// Строковые поля формы и их алиасы из аргументов main.py.
fn form_text_field<'a>(form: &'a mut Form, key: &str) -> Option<&'a mut String> {
    match key {
        "model" => Some(&mut form.model),
        "train_file" | "data" => Some(&mut form.train_file),
        "val_file" | "val" => Some(&mut form.val_file),
        "output_dir" | "out" => Some(&mut form.out),
        "identity_file" => Some(&mut form.identity_file),
        "epochs" => Some(&mut form.epochs),
        "lr" => Some(&mut form.lr),
        "max_grad_norm" => Some(&mut form.max_grad_norm),
        "warmup_ratio" => Some(&mut form.warmup_ratio),
        "max_length" => Some(&mut form.max_length),
        "max_samples" => Some(&mut form.max_samples),
        "batch_size" => Some(&mut form.batch_size),
        "grad_accum" => Some(&mut form.grad_accum),
        "save_steps" => Some(&mut form.save_steps),
        "lora_r" => Some(&mut form.lora_r),
        "lora_alpha" => Some(&mut form.lora_alpha),
        "lora_plus_ratio" => Some(&mut form.lora_plus_ratio),
        "tune_mode" => Some(&mut form.tune_mode),
        "preset" => Some(&mut form.preset),
        "dtype" => Some(&mut form.dtype),
        "amp_dtype" => Some(&mut form.amp_dtype),
        "optimizer" => Some(&mut form.optimizer),
        "lisa_layers" => Some(&mut form.lisa_layers),
        "lisa_interval" => Some(&mut form.lisa_interval),
        "quant4" => Some(&mut form.quant4),
        "attn" => Some(&mut form.attn),
        "replay_file" => Some(&mut form.replay_file),
        "replay_ratio" => Some(&mut form.replay_ratio),
        "kl_anchor" => Some(&mut form.kl_anchor),
        "objective" => Some(&mut form.objective),
        "orpo_file" => Some(&mut form.orpo_file),
        "orpo_beta" => Some(&mut form.orpo_beta),
        "heretic_trials" => Some(&mut form.heretic_trials),
        "heretic_startup_trials" => Some(&mut form.heretic_startup_trials),
        "heretic_quant" => Some(&mut form.heretic_quant),
        "kd_weight" => Some(&mut form.kd_weight),
        "kd_top_k" => Some(&mut form.kd_top_k),
        _ => None,
    }
}

use crate::theme::warn_color;

fn open_url(url: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
}

/// Открыть setup.bat/setup.sh в отдельном терминале: установка зависимостей.
fn run_setup(ws: &std::path::Path) {
    #[cfg(windows)]
    {
        if ws.join("setup.bat").is_file() {
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", "setup.bat"])
                .current_dir(ws)
                .spawn();
        }
    }
    #[cfg(target_os = "linux")]
    {
        if ws.join("setup.sh").is_file() {
            for term in ["x-terminal-emulator", "gnome-terminal", "konsole", "xfce4-terminal"] {
                let mut c = std::process::Command::new(term);
                if term == "gnome-terminal" {
                    c.args(["--", "bash", "setup.sh"]);
                } else {
                    c.args(["-e", "bash", "setup.sh"]);
                }
                if c.current_dir(ws).spawn().is_ok() {
                    return;
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let sh = ws.join("setup.sh");
        if sh.is_file() {
            let _ = std::process::Command::new("open")
                .arg("-a")
                .arg("Terminal")
                .arg(&sh)
                .spawn();
        }
    }
}

impl GuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>, base: Launch) -> Self {
        Theme::install_fonts(&cc.egui_ctx);
        let theme = Theme::new(false);
        theme.apply(&cc.egui_ctx);

        let form = Form::from_launch(&base);
        let mut chat = Chat::new(&base.ws);
        chat.agent_root = base.ws.display().to_string();
        let app = Self {
            theme,
            base,
            form,
            check: CheckState::Idle,
            checked_sig: None,
            plan_applied: false,
            pending_start: false,
            scroll_top: true,
            initializing: true,
            splash_until: std::time::Instant::now() + std::time::Duration::from_millis(420),
            splash_alpha: 1.0,
            splash_fading: false,
            theme_dark: false,
            theme_oled: false,
            seed: crate::color::DEFAULT_SEED,
            settings: crate::settings::AppSettings::default(),
            theme_anim: None,
            content_alpha: 1.0,
            folder_pick: None,
            cmd_input: String::new(),
            cmd_status: String::new(),
            tab: Tab::Chat,
            chat,
            chats: ChatStore::default(),
            active_chat: None,
            chats_dirty: false,
            chat_save_at: std::time::Instant::now(),
            downloads: Downloads::new(),
            phase: Phase::Setup,
            runner: None,
            stats: Stats::default(),
            log: VecDeque::new(),
            paused: false,
            quitting: false,
            exit_code: None,
            error: None,
            setup: SetupState::default(),
            docs_check: DocsCheckState::Idle,
            docs_selected: 0,
            loaded_models: LoadedModels::default(),
            mods_note: None,
            welcome: None,
            heretic_memorial: false,
        };
        // Никакого Python при старте: окно появляется сразу.
        // Проверка ресурсов запускается из run() после загрузки настроек.
        app
    }

    fn add_project(&mut self, path: String) {
        if !self.settings.projects.contains(&path) {
            self.settings.projects.push(path.clone());
        }
        if self.chat.is_busy() {
            self.set_project(path);
            return;
        }
        self.open_workspace(&path);
    }

    fn set_project(&mut self, path: String) {
        self.settings.active_project = path.clone();
        self.settings.agent_root = path.clone();
        self.chat.agent_root = path;
        self.persist_settings();
    }

    fn remove_project(&mut self, path: &str) {
        self.settings.projects.retain(|p| p != path);
        if self.settings.active_project == path {
            self.settings.active_project.clear();
            self.settings.agent_root.clear();
            self.chat.agent_root.clear();
        }
        self.persist_settings();
    }

    fn default_workspace(&self) -> String {
        self.base.ws.display().to_string()
    }

    fn effective_workspace(&self) -> String {
        if self.settings.active_project.trim().is_empty() {
            self.default_workspace()
        } else {
            self.settings.active_project.clone()
        }
    }

    fn sync_active_chat(&mut self) {
        let messages = crate::chat_store::stored_messages(&self.chat.messages);
        if messages.is_empty() {
            if !self.chat.is_busy() {
                self.active_chat = None;
            }
            return;
        }
        let workspace = self
            .active_chat
            .as_deref()
            .and_then(|id| self.chats.find(id))
            .map(|session| session.workspace.clone())
            .unwrap_or_else(|| self.effective_workspace());
        let (id, changed) = self.chats.upsert(
            self.active_chat.as_deref(),
            &workspace,
            &self.chat.model,
            &messages,
        );
        if changed {
            self.chats_dirty = true;
        }
        self.active_chat = Some(id);
    }

    fn flush_chats(&mut self, force: bool) {
        if !self.chats_dirty {
            return;
        }
        if force || self.chat_save_at.elapsed() >= std::time::Duration::from_secs(1) {
            self.chats.save();
            self.chats_dirty = false;
            self.chat_save_at = std::time::Instant::now();
        }
    }

    fn save_current_chat_now(&mut self) {
        self.sync_active_chat();
        self.flush_chats(true);
    }

    fn restore_last_chat(&mut self) {
        let workspace = self.effective_workspace();
        let latest = self
            .chats
            .sessions
            .iter()
            .filter(|session| same_workspace(&session.workspace, &workspace))
            .max_by_key(|session| session.updated)
            .cloned();
        if let Some(session) = latest {
            self.active_chat = Some(session.id.clone());
            self.chat.open_messages(session.messages);
        }
    }

    fn apply_workspace(&mut self, workspace: &str) {
        let default = self.default_workspace();
        if same_workspace(workspace, &default) {
            if !self.settings.active_project.trim().is_empty()
                || !self.settings.agent_root.trim().is_empty()
                || !self.chat.agent_root.trim().is_empty()
            {
                self.settings.active_project.clear();
                self.settings.agent_root.clear();
                self.chat.agent_root.clear();
                self.persist_settings();
            }
            return;
        }
        if self
            .settings
            .projects
            .iter()
            .any(|project| same_workspace(project, workspace))
        {
            self.set_project(workspace.to_string());
        }
    }

    fn load_session(&mut self, session: &ChatSession) {
        self.active_chat = Some(session.id.clone());
        self.chat.open_messages(session.messages.clone());
        self.apply_workspace(&session.workspace);
        self.tab = Tab::Chat;
    }

    fn open_chat(&mut self, id: &str) {
        self.save_current_chat_now();
        if let Some(session) = self.chats.find(id).cloned() {
            self.load_session(&session);
        }
    }

    fn open_workspace(&mut self, workspace: &str) {
        self.save_current_chat_now();
        self.apply_workspace(workspace);
        let latest = self
            .chats
            .sessions
            .iter()
            .filter(|session| same_workspace(&session.workspace, workspace))
            .max_by_key(|session| session.updated)
            .cloned();
        if let Some(session) = latest {
            self.load_session(&session);
        } else {
            self.active_chat = None;
            self.chat.new_chat();
            self.tab = Tab::Chat;
        }
    }

    fn start_new_chat(&mut self) {
        self.save_current_chat_now();
        self.active_chat = None;
        self.chat.new_chat();
        self.tab = Tab::Chat;
    }

    fn tab_title(&self) -> &'static str {
        if self.welcome.is_some() {
            return "Welcome";
        }
        tab_label(self.tab)
    }

    /// M3 top app bar: заголовок экрана, перетаскивание и кнопки окна.
    fn draw_titlebar(&mut self, ctx: &egui::Context) {
        let p = self.theme.pal;
        let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
        egui::TopBottomPanel::top("titlebar")
            .exact_height(56.0)
            .frame(
                egui::Frame::none()
                    .fill(p.surface_container_low)
                    .inner_margin(egui::Margin::symmetric(16.0, 0.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // M3 top app bar: круглый тональный знак + название,
                    // затем заголовок экрана. Без разделительной линии.
                    let (mark, _) =
                        ui.allocate_exact_size(egui::vec2(30.0, 30.0), egui::Sense::hover());
                    ui.painter()
                        .circle_filled(mark.center(), 15.0, p.primary_container);
                    ui.painter().text(
                        mark.center(),
                        egui::Align2::CENTER_CENTER,
                        "LF",
                        egui::FontId::new(11.5, theme::medium_family()),
                        p.on_primary_container,
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("Local Forge")
                            .font(theme::title_font(14.0))
                            .color(p.on_surface_variant),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("/")
                            .font(egui::FontId::new(13.0, egui::FontFamily::Monospace))
                            .color(p.outline),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(self.tab_title())
                            .font(theme::title_font(20.0))
                            .color(p.on_surface),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if window_button(ui, &self.theme, WindowButton::Close).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        if window_button(ui, &self.theme, WindowButton::Maximize(maximized)).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                        }
                        if window_button(ui, &self.theme, WindowButton::Minimize).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                        }
                        ui.add_space(8.0);

                        // Пустое место шапки — область перетаскивания окна.
                        let drag = egui::Sense::click_and_drag();
                        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), drag);
                        if resp.double_clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                        } else if resp.drag_started()
                            && ui.input(|i| i.pointer.hover_pos().map_or(true, |q| q.y > rect.top() + 6.0))
                        {
                            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                        }
                    });
                });
            });
    }

    /// Сплэш поверх интерфейса: при завершении плавно растворяется,
    /// а не исчезает рывком.
    fn draw_splash(&self, ctx: &egui::Context) {
        let p = self.theme.pal;
        let screen = ctx.screen_rect();
        let a = self.splash_alpha.clamp(0.0, 1.0);
        let bg = egui::Color32::from_rgba_unmultiplied(
            p.surface.r(),
            p.surface.g(),
            p.surface.b(),
            (255.0 * a) as u8,
        );
        egui::Area::new(egui::Id::new("splash"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                ui.set_min_size(screen.size());
                ui.painter().rect_filled(screen, 0.0, bg);
                ui.multiply_opacity(a);
                ui.add_space((screen.height() * 0.33).min(220.0));
                ui.vertical_centered(|ui| {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(76.0, 76.0), egui::Sense::hover());
                    let painter = ui.painter();
                    painter.circle_filled(rect.center(), 38.0, p.primary_container);
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "LF",
                        egui::FontId::new(27.0, theme::medium_family()),
                        p.on_primary_container,
                    );
                    ui.add_space(16.0);
                    ui.label(
                        RichText::new("Local Forge")
                            .font(egui::FontId::new(28.0, theme::medium_family()))
                            .color(p.on_surface),
                    );
                    ui.add_space(14.0);
                    ui.add(egui::Spinner::new().size(22.0).color(p.primary));
                    ui.add_space(4.0);
                    ui.label(self.theme.label(tr("Запуск…")));
                });
            });
    }

    /// Экран первого запуска. Онбординг сам решает, когда вернуть Theme/Finish.
    fn draw_welcome(&mut self, ctx: &egui::Context) {
        let p = self.theme.pal;
        let theme = self.theme;
        let action = egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::same(0.0)),
            )
            .show(ctx, |ui| match self.welcome.as_mut() {
                Some(welcome) => welcome.draw(ui, &theme),
                None => crate::onboarding::Action::None,
            })
            .inner;
        match action {
            crate::onboarding::Action::None => {}
            crate::onboarding::Action::Theme { dark, oled } => {
                let from = self.theme.pal;
                self.theme_dark = dark;
                self.theme_oled = dark && oled;
                self.theme_anim = Some((from, 0.0));
            }
            crate::onboarding::Action::Finish {
                lang,
                dark,
                oled,
                extra_dirs,
                profile,
            } => {
                self.settings.lang = lang.clone();
                self.settings.dark = dark;
                self.settings.oled = dark && oled;
                self.settings.extra_model_dirs = extra_dirs;
                crate::settings::apply_profile(&mut self.settings, &profile);
                self.form.preset = self.settings.train_preset.clone();
                self.settings.welcome_done = true;
                crate::i18n::set_lang(&lang);
                self.theme_dark = dark;
                self.theme_oled = dark && oled;
                self.theme = Theme::from_seed_mode(self.seed, dark, self.theme_oled);
                self.theme_anim = None;
                self.welcome = None;
                self.apply_settings();
                self.persist_settings();
            }
        }
    }

    /// Переключатели режимов чата сохраняются сразу, без экрана настроек.
    fn sync_chat_settings(&mut self) {
        let c = &self.chat;
        let changed = self.settings.chat_agent != c.agent
            || self.settings.chat_think != c.think
            || self.settings.chat_web != c.web
            || self.settings.chat_web_engine != c.web_engine
            || self.settings.chat_api != c.api_enabled
            || self.settings.chat_api_port != c.api_port.trim().parse().unwrap_or(8000)
            || self.settings.chat_api_host != c.api_host
            || self.settings.agent_root != c.agent_root
            || self.settings.chat_dflash != c.dflash
            || self.settings.chat_dflash_path != c.dflash_path
            || self.settings.chat_dory_loops != c.dory_loops
            || self.settings.chat_dory_kv_mode != c.dory_kv_mode;
        if !changed {
            return;
        }
        self.settings.chat_agent = c.agent;
        self.settings.chat_think = c.think;
        self.settings.chat_web = c.web;
        self.settings.chat_web_engine = c.web_engine.clone();
        self.settings.chat_api = c.api_enabled;
        self.settings.chat_api_port = c.api_port.trim().parse().unwrap_or(8000);
        self.settings.chat_api_host = c.api_host.clone();
        self.settings.agent_root = c.agent_root.clone();
        self.settings.chat_dflash = c.dflash;
        self.settings.chat_dflash_path = c.dflash_path.clone();
        self.settings.chat_dory_loops = c.dory_loops;
        self.settings.chat_dory_kv_mode = c.dory_kv_mode.clone();
        self.persist_settings();
    }

    fn persist_settings(&mut self) {
        self.settings.dark = self.theme_dark;
        self.settings.oled = self.theme_dark && self.theme_oled;
        crate::settings::save(&self.settings);
    }

    /// Применить настройки к чату и путям.
    fn apply_settings(&mut self) {
        self.chat.threads = self.settings.chat_threads.to_string();
        self.chat.ctx = self.settings.chat_ctx.to_string();
        self.chat.kv_type = self.settings.chat_kv.clone();
        self.chat.moe_lazy = self.settings.chat_moe_lazy;
        self.chat.dflash = self.settings.chat_dflash;
        self.chat.dflash_path = self.settings.chat_dflash_path.clone();
        self.chat.dory_loops = self.settings.chat_dory_loops;
        self.chat.dory_kv_mode = self.settings.chat_dory_kv_mode.clone();
        self.chat.device = self.settings.device.clone();
        self.chat.max_tokens = self.settings.chat_max_tokens.to_string();
        self.chat.temp = format!("{}", self.settings.chat_temp);
        self.chat.agent = self.settings.chat_agent;
        self.chat.think = self.settings.chat_think;
        self.chat.web = self.settings.chat_web;
        self.chat.api_enabled = self.settings.chat_api;
        self.chat.api_port = self.settings.chat_api_port.to_string();
        self.chat.api_host = self.settings.chat_api_host.clone();
        if !self.settings.chat_web_engine.trim().is_empty() {
            self.chat.web_engine = self.settings.chat_web_engine.clone();
        }
        self.chat.set_extra_model_dirs(
            self.settings
                .extra_model_dirs
                .iter()
                .map(std::path::PathBuf::from)
                .collect(),
            &self.base.ws,
        );
        if !self.settings.agent_root.trim().is_empty() {
            self.chat.agent_root = self.settings.agent_root.clone();
        }
        if !self.settings.active_project.trim().is_empty() {
            self.chat.agent_root = self.settings.active_project.clone();
        }
        if !self.settings.python.trim().is_empty() {
            self.base.python = self.settings.python.trim().to_string();
        }
        if !self.settings.engine.trim().is_empty() {
            self.base.engine = std::path::PathBuf::from(self.settings.engine.trim());
        }
    }

    fn set_theme_mode(&mut self, dark: bool, oled: bool) {
        self.theme_dark = dark;
        self.theme_oled = dark && oled;
        self.theme = Theme::from_seed_mode(self.seed, dark, self.theme_oled);
        self.theme_anim = None;
    }

    /// Плавная смена темы: интерполируем палитру, а не переключаем рывком.
    fn tick_theme(&mut self, ctx: &egui::Context) {
        let target = Theme::from_seed_mode(self.seed, self.theme_dark, self.theme_oled);
        if let Some((from, t)) = &mut self.theme_anim {
            let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.05);
            *t = (*t + dt / 0.32).min(1.0);
            let e = 1.0 - (1.0 - *t).powi(3);
            self.theme = Theme {
                dark: self.theme_dark,
                pal: crate::theme::lerp_palette(from, &target.pal, e),
            };
            if *t >= 1.0 {
                self.theme_anim = None;
                self.theme = target;
            }
            ctx.request_repaint();
        } else {
            self.theme = target;
        }
        self.theme.apply(ctx);
    }

    fn apply_training_command(&mut self) {
        let (applied, extra, problems) = apply_flags(&mut self.form, &self.cmd_input);
        if applied == 0 && extra == 0 {
            self.cmd_status = if problems.is_empty() {
                tr("Не нашёл флагов — нужна строка вида --model ...").into()
            } else {
                crate::tf!("Не понял: {}", "Did not understand: {}", "No entendí: {}", problems.join(", "))
            };
            return;
        }
        self.plan_applied = true;
        self.checked_sig = None;
        let mut status = crate::tf!("Применено: {applied} флагов", "Applied: {applied} flags", "Aplicadas: {applied} opciones");
        if extra > 0 {
            status.push_str(&crate::tf!(" · в доп. аргументы: {extra}", " · into extra args: {extra}", " · a argumentos extra: {extra}"));
        }
        if !problems.is_empty() {
            status.push_str(&crate::tf!(" · пропущено: {}", " · skipped: {}", " · omitidos: {}", problems.join(", ")));
        }
        self.cmd_status = status;
        self.start_check();
    }

    fn start_check(&mut self) {
        let settings = self.form.settings();
        self.checked_sig = Some(settings.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        let python = self.base.python.clone();
        let engine = self.base.engine.clone();
        let ws = self.base.ws.clone();
        std::thread::spawn(move || {
            let _ = tx.send(validate::run(&python, &engine, &ws, &settings));
        });
        self.check = CheckState::Running(rx);
    }

    fn apply_plan(&mut self, r: &Report) {
        let p = &r.plan;
        if let Some(v) = p.max_length {
            self.form.max_length = v.to_string();
        }
        if let Some(v) = p.batch_size {
            self.form.batch_size = v.to_string();
        }
        if let Some(v) = p.grad_accum {
            self.form.grad_accum = v.to_string();
        }
        if let Some(v) = &p.optimizer {
            self.form.optimizer = v.clone();
        }
        if let Some(v) = p.lisa_layers {
            self.form.lisa_layers = v.to_string();
        }
        if let Some(v) = p.lisa_interval {
            self.form.lisa_interval = v.to_string();
        }
        if let Some(v) = p.lora_r {
            self.form.lora_r = v.to_string();
        }
        if let Some(v) = p.lora_alpha {
            self.form.lora_alpha = v.to_string();
        }
        if let Some(v) = p.save_steps {
            self.form.save_steps = v.to_string();
        }
        if let Some(v) = &p.amp_dtype {
            self.form.amp_dtype = v.clone();
        }
        if let Some(v) = p.gradient_checkpointing {
            self.form.grad_checkpointing = v;
        }
        if let Some(v) = &p.dtype {
            if v != "auto" {
                self.form.dtype = v.clone();
            }
        }
        if let Some(v) = &p.quant4 {
            self.form.quant4 = v.clone();
        }
        if let Some(v) = p.amp {
            self.form.amp = v;
        }
        self.checked_sig = Some(self.form.settings());
    }

    fn poll_check(&mut self) {
        let incoming = match &self.check {
            CheckState::Running(rx) => match rx.try_recv() {
                Ok(res) => Some(res),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(Err(tr("проверка прервалась").to_string())),
            },
            _ => None,
        };
        let Some(res) = incoming else { return };
        match res {
            Ok(report) => {
                if !self.plan_applied {
                    self.apply_plan(&report);
                    self.plan_applied = true;
                }
                let ok = report.errors == 0;
                self.check = CheckState::Done(report);
                if self.pending_start {
                    self.pending_start = false;
                    if ok {
                        self.start_training();
                    } else {
                        self.error =
                            Some(tr("Есть ошибки в настройках — исправь их перед запуском").into());
                    }
                }
            }
            Err(e) => {
                self.check = CheckState::Failed(e.clone());
                if self.pending_start {
                    self.pending_start = false;
                    self.error = Some(crate::tf!("Проверка недоступна: {e}", "Check unavailable: {e}", "Comprobación no disponible: {e}"));
                    self.start_training();
                }
            }
        }
    }

    fn start_clicked(&mut self) {
        let settings = self.form.settings();
        if let CheckState::Done(r) = &self.check {
            if self.checked_sig.as_ref() == Some(&settings) {
                if r.errors == 0 {
                    self.start_training();
                } else {
                    self.error =
                        Some(tr("Есть ошибки в настройках — исправь их перед запуском").into());
                }
                return;
            }
        }
        // Настройки изменились — сначала перепроверим, потом запустим.
        self.pending_start = true;
        self.error = None;
        self.start_check();
    }

    fn start_training(&mut self) {
        let mut launch = self.form.launch(&self.base);
        if self.settings.device != "auto" {
            launch.device = self.settings.device.clone();
        }
        match launch.spawn() {
            Ok(runner) => {
                self.runner = Some(runner);
                self.stats = Stats::default();
                self.log.clear();
                self.log.push_back(format!("$ {}", launch.cmdline()));
                self.paused = false;
                self.quitting = false;
                self.exit_code = None;
                self.error = None;
                self.phase = Phase::Running;
            }
            Err(e) => {
                self.error = Some(crate::tf!(
                    "Не удалось запустить {} ({}). Укажи интерпретатор: --python <путь к python.exe>",
                    "Failed to start {} ({}). Specify the interpreter: --python <path to python.exe>", "No se pudo iniciar {} ({}). Indica el intérprete: --python <ruta a python.exe>",
                    launch.python, e
                ))
            }
        }
    }

    fn push_line(&mut self, line: String) {
        let was_step = self.stats.feed(&line);
        if was_step && self.stats.started.is_none() {
            self.stats.begin();
        }
        if !was_step {
            self.log.push_back(line);
            while self.log.len() > LOG_LIMIT {
                self.log.pop_front();
            }
        }
    }

    fn send(&mut self, cmd: &str) {
        if let Some(r) = self.runner.as_mut() {
            let _ = r.send(cmd);
            self.log.push_back(format!("> {cmd}"));
        }
    }

    fn poll(&mut self) {
        let mut lines = Vec::new();
        let mut exit = None;
        if let Some(r) = self.runner.as_mut() {
            lines = r.drain();
            exit = r.poll_exit();
        }
        for line in lines {
            self.push_line(line);
        }
        if let Some(code) = exit {
            self.exit_code = Some(code);
            self.phase = Phase::Done;
        }
    }
}

impl GuiApp {
    /// Проверка обязательных ресурсов (Python/модули/llama-server).
    fn start_setup_check(&mut self, refresh: bool) {
        let python = if !self.settings.python.trim().is_empty() {
            self.settings.python.trim().to_string()
        } else if refresh {
            crate::resolve_python(None, Some(&self.base.ws))
        } else {
            self.base.python.clone()
        };
        self.base.python = python.clone();
        self.setup.rx = Some(crate::setup_check::start(python, self.base.ws.clone()));
        self.setup.report = None;
        self.setup.dismissed = false;
    }

    fn poll_setup(&mut self, ctx: &egui::Context) {
        let msg = match &self.setup.rx {
            Some(rx) => rx.try_recv(),
            None => return,
        };
        match msg {
            Ok(report) => {
                self.setup.report = Some(report);
                self.setup.rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(150));
            }
            Err(_) => self.setup.rx = None,
        }
    }

    fn draw_setup_window(&mut self, ctx: &egui::Context) {
        let Some(r) = self.setup.report.clone() else { return };
        let bad = !r.python_ok
            || !r.missing.is_empty()
            || !r.llama_ok
            || (self.settings.device == "cuda" && r.cuda == Some(false));
        if !bad || self.setup.dismissed {
            return;
        }
        let mut open = true;
        let mut download = false;
        let mut install = false;
        let mut cuda_help = false;
        let mut recheck = false;
        let mut go_settings = false;
        let mut dismiss = false;

        egui::Window::new(tr("Обязательные ресурсы"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .default_width(560.0)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(self.theme.label(tr(
                    "Для чата и обучения нужны Python 3.10+ и его модули. Проверь окружение:",
                )));
                ui.add_space(6.0);
                if r.python_ok {
                    ui.label(crate::tf!(
                        "Python: {}",
                        "Python: {}", "Python: {}",
                        r.exe.clone().unwrap_or_else(|| r.python.clone())
                    ));
                } else {
                    ui.label(
                        egui::RichText::new(crate::tf!(
                            "Python не запускается: {}. Проверь путь в Настройках или установи Python 3.10+.",
                            "Python did not start: {}. Check the path in Settings or install Python 3.10+.", "Python no se inició: {}. Comprueba la ruta en Configuración o instala Python 3.10+.",
                            r.error.clone().unwrap_or_else(|| r.python.clone())
                        ))
                        .color(self.theme.pal.error),
                    );
                }
                if let Some(cuda) = r.cuda {
                    ui.add_space(4.0);
                    if cuda {
                        ui.label(crate::tf!(
                            "PyTorch CUDA: доступна {} · {}",
                            "PyTorch CUDA: available {} · {}", "PyTorch CUDA: disponible {} · {}",
                            r.torch_cuda.clone().unwrap_or_else(|| "?".into()),
                            r.gpu.clone().unwrap_or_else(|| "GPU".into())
                        ));
                    } else {
                        ui.label(
                            egui::RichText::new(tr(
                                "PyTorch без CUDA — GPU-режим недоступен. Нужна CUDA-сборка PyTorch и драйвер NVIDIA.",
                            ))
                            .color(warn_color()),
                        );
                    }
                }
                if !r.missing.is_empty() {
                    ui.add_space(4.0);
                    ui.label(self.theme.label(tr("Не найдены модули Python:")));
                    for m in &r.missing {
                        ui.label(self.theme.mono(m.clone(), 12.0));
                    }
                }
                if !r.llama_ok {
                    ui.add_space(4.0);
                    ui.label(self.theme.label(tr(
                        "llama-server не найден в llama_bin — GGUF-чат не запустится.",
                    )));
                }
                ui.add_space(10.0);
                ui.horizontal_wrapped(|ui| {
                    if !r.python_ok
                        && theme::button(
                            ui,
                            &self.theme,
                            tr("Скачать Python"),
                            ButtonKind::Filled,
                            true,
                        )
                        .clicked()
                    {
                        download = true;
                    }
                    if !r.missing.is_empty()
                        && theme::button(
                            ui,
                            &self.theme,
                            tr("Установить зависимости"),
                            ButtonKind::Tonal,
                            true,
                        )
                        .clicked()
                    {
                        install = true;
                    }
                    if r.cuda == Some(false)
                        && theme::button(
                            ui,
                            &self.theme,
                            tr("Как включить GPU"),
                            ButtonKind::Text,
                            true,
                        )
                        .clicked()
                    {
                        cuda_help = true;
                    }
                    if theme::button(
                        ui,
                        &self.theme,
                        tr("Проверить снова"),
                        ButtonKind::Text,
                        true,
                    )
                    .clicked()
                    {
                        recheck = true;
                    }
                    if theme::button(
                        ui,
                        &self.theme,
                        tr("Открыть настройки"),
                        ButtonKind::Text,
                        true,
                    )
                    .clicked()
                    {
                        go_settings = true;
                    }
                    if theme::button(ui, &self.theme, tr("Закрыть"), ButtonKind::Text, true)
                        .clicked()
                    {
                        dismiss = true;
                    }
                });
                ui.add_space(6.0);
                ui.label(self.theme.label(tr(
                    "Свой python.exe можно указать в Настройки → Пути. После установки нажми «Проверить снова».",
                )));
            });

        if download {
            open_url("https://www.python.org/downloads/");
        }
        if cuda_help {
            open_url("https://pytorch.org/get-started/locally/");
        }
        if install {
            run_setup(&self.base.ws);
        }
        if recheck {
            self.start_setup_check(true);
        }
        if go_settings {
            self.tab = Tab::Settings;
            self.setup.dismissed = true;
        }
        if dismiss || !open {
            self.setup.dismissed = true;
        }
    }

    /// Пасхалка в память об авторе Heretic (p-e-w, Philipp Emanuel Weidmann).
    /// Открывается маленькой свечой в карточке «Метод» при цели Heretic.
    fn draw_heretic_memorial(&mut self, ctx: &egui::Context) {
        if !self.heretic_memorial {
            return;
        }
        let p = self.theme.pal;
        let mut open = true;
        let mut close = false;
        let mut source = false;
        egui::Window::new(tr("Прощание"))
            .id(egui::Id::new("lf_heretic_memorial"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .default_width(480.0)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.set_width(440.0);
                ui.vertical_centered(|ui| {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(theme::icons::CANDLE)
                            .font(theme::icon_font(44.0))
                            .color(p.primary),
                    );
                    ui.add_space(6.0);
                    ui.label(self.theme.display("Philipp Emanuel Weidmann", 20.0));
                    ui.label(self.theme.label(tr("Автор Heretic · 2025–2026")));
                });
                ui.add_space(10.0);
                ui.label(
                    RichText::new(tr(
                        "«Прощайте, друзья. В такие времена стоит гордиться тем, что тебя называют еретиком.»",
                    ))
                    .italics()
                    .color(p.on_surface),
                );
                ui.add_space(8.0);
                ui.label(self.theme.label(tr(
                    "Heretic помог тысячам людей получить модели, которые они контролируют сами. Спасибо.",
                )));
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if theme::button(ui, &self.theme, tr("GitHub"), ButtonKind::Text, true)
                        .clicked()
                    {
                        source = true;
                    }
                    if theme::button(ui, &self.theme, tr("Закрыть"), ButtonKind::Text, true)
                        .clicked()
                    {
                        close = true;
                    }
                });
            });
        if source {
            open_url("https://github.com/p-e-w/heretic");
        }
        if close || !open {
            self.heretic_memorial = false;
        }
    }

}

impl eframe::App for GuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_setup(ctx);
        self.chat.poll_scan(&self.base.ws);
        self.chat.poll_params();
        if !self.splash_fading
            && !self.chat.is_scanning()
            && std::time::Instant::now() >= self.splash_until
        {
            self.splash_fading = true;
        }
        if self.splash_fading {
            let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.05);
            self.splash_alpha = (self.splash_alpha - dt / 0.28).max(0.0);
            if self.splash_alpha <= 0.0 {
                self.initializing = false;
                // Иначе ветка «fading» будет просить перерисовку вечно
                // и GUI крутится на 60 fps в простое.
                self.splash_fading = false;
            } else {
                ctx.request_repaint();
            }
        } else if self.initializing {
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
        self.chat.poll();
        self.downloads.poll(&self.base.python, &self.base.engine, &self.base.ws);
        if self.chat.is_busy() || self.downloads.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
        if matches!(self.check, CheckState::Running(_)) {
            self.poll_check();
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
        if matches!(self.docs_check, DocsCheckState::Running(_)) {
            self.poll_docs_check();
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
        // Список загруженных моделей обновляется сам, пока открыты
        // настройки: модели могли загрузить/выгрузить в Ollama или в
        // другом окне. Фоновая проверка не блокирует кадры.
        self.loaded_models.poll();
        if self.tab == Tab::Settings {
            if self
                .loaded_models
                .due(std::time::Duration::from_secs(8))
            {
                self.loaded_models
                    .start(&self.base.python, &self.base.engine, &self.base.ws);
            }
            if self.loaded_models.busy() {
                ctx.request_repaint_after(std::time::Duration::from_millis(250));
            } else {
                // На экране настроек список обновляется сам: без этого
                // egui не перерисует окно и опрос не запустится.
                ctx.request_repaint_after(std::time::Duration::from_secs(2));
            }
        }
        if self.phase == Phase::Running {
            self.poll();
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        // Тема должна быть активна в каждом кадре: иначе стандартные
        // виджеты (ComboBox, TextEdit) рисуются дефолтным светлым стилем.
        self.tick_theme(ctx);
        let p = self.theme.pal;

        draw_resize_edges(ctx);
        self.draw_titlebar(ctx);

        // Первый запуск: онбординг занимает всё окно под заголовком.
        // Главный интерфейс не рисуем, пока настройка не завершена.
        if self.welcome.is_some() {
            self.draw_welcome(ctx);
            return;
        }

        egui::SidePanel::left("nav")
            .exact_width(300.0)
            .frame(
                egui::Frame::none()
                    .fill(p.surface_container_low)
                    .inner_margin(egui::Margin::symmetric(12.0, 8.0)),
            )
            .show(ctx, |ui| {
                ui.add_space(4.0);
                let busy = self.chat.is_busy();
                if new_chat_button(ui, &self.theme).clicked() && !busy {
                    self.start_new_chat();
                }
                ui.add_space(6.0);
                for tab in [Tab::Chat, Tab::Download, Tab::Train, Tab::Docs, Tab::Settings] {
                    let selected = self.tab == tab;
                    if nav_item(ui, &self.theme, tab, tab_label(tab), selected).clicked() {
                        if self.tab != tab {
                            self.scroll_top = true;
                            self.content_alpha = 0.0;
                        }
                        self.tab = tab;
                        if tab == Tab::Train && self.checked_sig.is_none() {
                            self.start_check();
                        }
                    }
                }

                ui.add_space(16.0);
                ui.horizontal(|ui| {
                    ui.label(self.theme.section(tr("РАБОЧИЕ ПРОСТРАНСТВА")));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if add_icon_button(ui, &self.theme).clicked() {
                            let start = if self.settings.active_project.trim().is_empty() {
                                self.base.ws.display().to_string()
                            } else {
                                self.settings.active_project.clone()
                            };
                            self.folder_pick = Some(FolderPicker::new(Some(&start)));
                        }
                    });
                });
                ui.add_space(2.0);

                let scroll_h = (ui.available_height() - 64.0).max(120.0);
                let mut open_workspace: Option<String> = None;
                let mut open_chat: Option<String> = None;
                let mut remove_project: Option<String> = None;
                let mut toggle_pin: Option<String> = None;
                egui::ScrollArea::vertical()
                    .drag_to_scroll(false)
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        let default_ws = self.base.ws.display().to_string();
                        let projects = self.settings.projects.clone();
                        let mut sessions: Vec<(String, String, u64, String, bool)> = self
                            .chats
                            .sessions
                            .iter()
                            .map(|s| {
                                (
                                    s.id.clone(),
                                    s.title.clone(),
                                    s.updated,
                                    s.workspace.clone(),
                                    s.pinned,
                                )
                            })
                            .collect();
                        sessions.sort_by(|a, b| b.2.cmp(&a.2));

                        let pinned: Vec<&(String, String, u64, String, bool)> =
                            sessions.iter().filter(|s| s.4).collect();
                        if !pinned.is_empty() {
                            section_label(ui, &self.theme, tr("Закреплённые"));
                            for (id, title, updated, _workspace, pinned) in pinned {
                                let active_chat =
                                    self.active_chat.as_deref() == Some(id.as_str());
                                let (open, pin) = chat_row(
                                    ui,
                                    &self.theme,
                                    id,
                                    title,
                                    *updated,
                                    active_chat,
                                    *pinned,
                                );
                                if pin {
                                    toggle_pin = Some(id.clone());
                                } else if open && !busy {
                                    open_chat = Some(id.clone());
                                }
                            }
                        }

                        for path in &projects {
                            if same_workspace(path, &default_ws) {
                                continue;
                            }
                            let active = !self.settings.active_project.trim().is_empty()
                                && same_workspace(&self.settings.active_project, path);
                            let (open, remove) = project_row(ui, &self.theme, path, active);
                            if remove {
                                remove_project = Some(path.clone());
                            } else if open && !busy {
                                open_workspace = Some(path.clone());
                            }
                            for (id, title, updated, _workspace, pinned) in sessions
                                .iter()
                                .filter(|(_, _, _, ws, pinned)| {
                                    !pinned && same_workspace(ws, path)
                                })
                            {
                                let active_chat =
                                    self.active_chat.as_deref() == Some(id.as_str());
                                let (open, pin) = chat_row(
                                    ui,
                                    &self.theme,
                                    id,
                                    title,
                                    *updated,
                                    active_chat,
                                    *pinned,
                                );
                                if pin {
                                    toggle_pin = Some(id.clone());
                                } else if open && !busy {
                                    open_chat = Some(id.clone());
                                }
                            }
                        }

                        let default_active = self.settings.active_project.trim().is_empty()
                            || same_workspace(&self.settings.active_project, &default_ws);
                        if default_workspace_row(ui, &self.theme, &default_ws, default_active)
                            && !busy
                        {
                            open_workspace = Some(default_ws.clone());
                        }
                        for (id, title, updated, _workspace, pinned) in sessions
                            .iter()
                            .filter(|(_, _, _, ws, pinned)| {
                                !pinned && same_workspace(ws, &default_ws)
                            })
                        {
                            let active_chat = self.active_chat.as_deref() == Some(id.as_str());
                            let (open, pin) = chat_row(
                                ui,
                                &self.theme,
                                id,
                                title,
                                *updated,
                                active_chat,
                                *pinned,
                            );
                            if pin {
                                toggle_pin = Some(id.clone());
                            } else if open && !busy {
                                open_chat = Some(id.clone());
                            }
                        }

                        let ungrouped: Vec<&(String, String, u64, String, bool)> = sessions
                            .iter()
                            .filter(|(_, _, _, ws, pinned)| {
                                !pinned
                                    && !same_workspace(ws, &default_ws)
                                    && !projects.iter().any(|p| same_workspace(p, ws))
                            })
                            .collect();
                        if !ungrouped.is_empty() {
                            section_label(ui, &self.theme, tr("Разгруппировано"));
                            for (id, title, updated, _, pinned) in ungrouped {
                                let active_chat =
                                    self.active_chat.as_deref() == Some(id.as_str());
                                let (open, pin) = chat_row(
                                    ui,
                                    &self.theme,
                                    id,
                                    title,
                                    *updated,
                                    active_chat,
                                    *pinned,
                                );
                                if pin {
                                    toggle_pin = Some(id.clone());
                                } else if open && !busy {
                                    open_chat = Some(id.clone());
                                }
                            }
                        }
                    });
                if let Some(path) = remove_project {
                    self.remove_project(&path);
                }
                if let Some(id) = toggle_pin {
                    self.chats.toggle_pin(&id);
                    self.chats_dirty = true;
                } else if let Some(id) = open_chat {
                    if !self.chat.is_busy() {
                        self.open_chat(&id);
                    }
                } else if let Some(workspace) = open_workspace {
                    if !self.chat.is_busy() {
                        self.open_workspace(&workspace);
                    }
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let (mark, _) = ui.allocate_exact_size(
                            egui::vec2(10.0, 10.0),
                            egui::Sense::hover(),
                        );
                        ui.painter().circle_filled(mark.center(), 5.0, p.primary);
                        ui.add_space(6.0);
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new("Local Forge")
                                    .font(theme::title_font(13.0))
                                    .color(p.on_surface),
                            );
                            ui.label(
                                RichText::new(tr("работает локально"))
                                    .size(11.0)
                                    .color(p.on_surface_variant),
                            );
                        });
                    });
                    ui.add_space(8.0);
                    self.theme.hairline(ui);
                });
            });

        if self.tab == Tab::Train {
        egui::SidePanel::right("preview")
            .exact_width(320.0)
            .frame(
                egui::Frame::none()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(12.0, 8.0)),
            )
            .show(ctx, |ui| self.ui_preview(ui));

        egui::TopBottomPanel::bottom("actions")
            .exact_height(76.0)
            .frame(
                egui::Frame::none()
                    .fill(p.surface_container)
                    .inner_margin(egui::Margin::symmetric(24.0, 10.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| self.ui_actions(ui));
            });
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(24.0, 14.0)),
            )
            .show(ctx, |ui| {
                ui.multiply_opacity(self.content_alpha);
                ui.add_space(4.0);
                if self.tab == Tab::Chat {
                    // Чат сам держит композер у нижнего края и скроллит
                    // только ленту сообщений.
                    if let Some(action) = self.chat.draw(
                        ui,
                        &self.theme,
                        &self.base.python,
                        &self.base.engine,
                        &self.base.ws,
                    ) {
                        if action == crate::chat::ChatAction::OpenHub {
                            self.tab = Tab::Download;
                        }
                    }
                    // MoE-режим можно переключить и в «Параметрах» чата — сохраняем.
                    if self.settings.chat_moe_lazy != self.chat.moe_lazy {
                        self.settings.chat_moe_lazy = self.chat.moe_lazy;
                        self.persist_settings();
                    }
                } else if self.tab == Tab::Download {
                    // Хаб сам держит шапку и две независимые прокрутки.
                    self.ui_hub(ui);
                } else {
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        match self.tab {
                            Tab::Chat | Tab::Download => {}
                            Tab::Docs => self.ui_docs(ui),
                            Tab::Settings => self.ui_settings(ui),
                            Tab::Train => match self.phase {
                                Phase::Setup => self.ui_setup(ui),
                                Phase::Running => self.ui_running(ui),
                                Phase::Done => self.ui_done(ui),
                            },
                        }
                        ui.add_space(16.0);
                    });
                }
            });

        if self.content_alpha < 1.0 {
            let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.05);
            self.content_alpha = (self.content_alpha + dt / 0.18).min(1.0);
            ctx.request_repaint();
        }

        let theme_now = self.theme;
        let picker_result = match &mut self.folder_pick {
            Some(picker) => Some(picker.show(ctx, &theme_now)),
            None => None,
        };
        match picker_result {
            Some(PickerResult::Picked(path)) => {
                self.folder_pick = None;
                self.add_project(path.display().to_string());
            }
            Some(PickerResult::Cancelled) => self.folder_pick = None,
            Some(PickerResult::Open) | None => {}
        }

        self.sync_active_chat();
        self.flush_chats(!self.chat.is_busy());

        self.sync_chat_settings();

        self.draw_setup_window(ctx);
        self.draw_heretic_memorial(ctx);

        if self.splash_alpha > 0.001 {
            self.draw_splash(ctx);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_current_chat_now();
    }
}

fn strip_md(text: &str) -> String {
    text.replace("**", "").replace('`', "")
}

/// Пункт M3 navigation drawer: активный пункт — пилюля secondary_container
/// (как в Material You), а не вертикальная черта.
fn nav_item(ui: &mut egui::Ui, theme: &Theme, tab: Tab, label: &str, selected: bool) -> egui::Response {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 48.0),
        egui::Sense::click(),
    );
    let pill = rect.shrink2(egui::vec2(0.0, 3.0));
    let painter = ui.painter();
    if selected {
        painter.rect_filled(pill, egui::Rounding::same(24.0), p.secondary_container);
    } else if resp.hovered() {
        painter.rect_filled(pill, egui::Rounding::same(24.0), p.surface_container_highest);
    }
    let fg = if selected {
        p.on_secondary_container
    } else {
        p.on_surface_variant
    };
    nav_icon(painter, rect, tab, fg, fg);
    painter.text(
        egui::pos2(rect.left() + 50.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        theme::title_font(14.0),
        fg,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// M3 tonal icon button: круглая тональная подложка 32×32, «+» по центру.
fn add_icon_button(ui: &mut egui::Ui, theme: &Theme) -> egui::Response {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0, 32.0), egui::Sense::click());
    let fill = if resp.hovered() {
        p.surface_container_highest
    } else {
        p.surface_container_high
    };
    ui.painter().circle_filled(rect.center(), 16.0, fill);
    theme::draw_icon(
        ui.painter(),
        rect.center(),
        theme::icons::ADD,
        18.0,
        p.on_surface_variant,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Строка проекта: папка, имя, удаление по наведению.
/// Возвращает (открыть, удалить).
fn project_row(
    ui: &mut egui::Ui,
    theme: &Theme,
    path: &str,
    active: bool,
) -> (bool, bool) {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 40.0),
        egui::Sense::click(),
    );
    let painter = ui.painter().clone();
    if active {
        painter.rect_filled(rect, egui::Rounding::same(20.0), p.secondary_container);
    } else if resp.hovered() {
        painter.rect_filled(rect, egui::Rounding::same(20.0), p.surface_container_highest);
    }
    let fg = if active { p.on_secondary_container } else { p.on_surface };
    theme::draw_icon(
        &painter,
        egui::pos2(rect.left() + 22.0, rect.center().y),
        theme::icons::FOLDER,
        17.0,
        fg,
    );
    let name = std::path::Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string());
    let max_chars = (((rect.width() - 72.0) / 7.2).max(4.0)) as usize;
    let shown: String = if name.chars().count() > max_chars {
        format!("{}…", name.chars().take(max_chars.saturating_sub(1)).collect::<String>())
    } else {
        name
    };
    painter.text(
        egui::pos2(rect.left() + 38.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        shown,
        theme::title_font(13.0),
        fg,
    );

    let del_rect = egui::Rect::from_center_size(
        egui::pos2(rect.right() - 15.0, rect.center().y),
        egui::vec2(24.0, 24.0),
    );
    let del = ui.interact(
        del_rect,
        ui.id().with(("project_del", path)),
        egui::Sense::click(),
    );
    let show_del = resp.hovered() || del.hovered() || active;
    if show_del {
        if del.hovered() {
            painter.circle_filled(del_rect.center(), 11.0, p.error_container);
        }
        let c = del_rect.center();
        let stroke = egui::Stroke::new(
            1.3_f32,
            if del.hovered() { p.on_error_container } else { p.on_surface_variant },
        );
        painter.line_segment(
            [egui::pos2(c.x - 3.5, c.y - 3.5), egui::pos2(c.x + 3.5, c.y + 3.5)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(c.x - 3.5, c.y + 3.5), egui::pos2(c.x + 3.5, c.y - 3.5)],
            stroke,
        );
    }
    let row_clicked = resp.clicked();
    let del_clicked = del.clicked();
    resp.on_hover_text(path);
    (row_clicked && !del_clicked, del_clicked)
}

fn same_workspace(a: &str, b: &str) -> bool {
    let a = a.trim_end_matches(|c| c == '\\' || c == '/');
    let b = b.trim_end_matches(|c| c == '\\' || c == '/');
    if cfg!(windows) {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

fn relative_time(ts: u64) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let secs = now.saturating_sub(ts);
    if secs < 60 {
        crate::tf!("сейчас", "now", "ahora")
    } else if secs < 3600 {
        crate::tf!("{}мин", "{}m", "{}min", secs / 60)
    } else if secs < 86400 {
        crate::tf!("{}ч", "{}h", "{}h", secs / 3600)
    } else {
        crate::tf!("{}д", "{}d", "{}d", secs / 86400)
    }
}

/// Строка «Рабочая область по умолчанию».
fn default_workspace_row(ui: &mut egui::Ui, theme: &Theme, path: &str, active: bool) -> bool {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 40.0),
        egui::Sense::click(),
    );
    let painter = ui.painter().clone();
    if active {
        painter.rect_filled(rect, egui::Rounding::same(20.0), p.secondary_container);
    } else if resp.hovered() {
        painter.rect_filled(rect, egui::Rounding::same(20.0), p.surface_container_highest);
    }
    let fg = if active { p.on_secondary_container } else { p.on_surface };
    theme::draw_icon(
        &painter,
        egui::pos2(rect.left() + 22.0, rect.center().y),
        theme::icons::FOLDER,
        17.0,
        fg,
    );
    let name = tr("Рабочая область по умолчанию");
    let max_chars = (((rect.width() - 72.0) / 7.2).max(4.0)) as usize;
    let shown: String = if name.chars().count() > max_chars {
        format!("{}…", name.chars().take(max_chars.saturating_sub(1)).collect::<String>())
    } else {
        name.to_string()
    };
    painter.text(
        egui::pos2(rect.left() + 38.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        shown,
        theme::title_font(13.0),
        fg,
    );
    resp.on_hover_text(path).clicked()
}

/// Строка чата: открыть по клику, закрепить кнопкой-булавкой.
/// Возвращает (открыть, переключить закрепление).
fn chat_row(
    ui: &mut egui::Ui,
    theme: &Theme,
    id: &str,
    title: &str,
    updated: u64,
    active: bool,
    pinned: bool,
) -> (bool, bool) {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 32.0),
        egui::Sense::click(),
    );
    let painter = ui.painter().clone();
    if active {
        painter.rect_filled(rect, egui::Rounding::same(16.0), p.surface_container_highest);
    } else if resp.hovered() {
        painter.rect_filled(rect, egui::Rounding::same(16.0), p.surface_container_high);
    }
    let fg = if active { p.on_surface } else { p.on_surface_variant };
    let time = relative_time(updated);
    let left = rect.left() + 18.0;
    let pin_rect = egui::Rect::from_center_size(
        egui::pos2(rect.right() - 16.0, rect.center().y),
        egui::vec2(26.0, 26.0),
    );
    let pin_resp = ui.interact(
        pin_rect,
        ui.id().with(("chat_pin", id)),
        egui::Sense::click(),
    );
    let right = pin_rect.left() - 6.0;
    let time_w = time.chars().count() as f32 * 6.0 + 8.0;
    let max_chars = (((right - left - time_w) / 7.0).max(4.0)) as usize;
    let shown: String = if title.chars().count() > max_chars {
        format!("{}…", title.chars().take(max_chars.saturating_sub(1)).collect::<String>())
    } else {
        title.to_string()
    };
    painter.text(
        egui::pos2(left, rect.center().y),
        egui::Align2::LEFT_CENTER,
        shown,
        theme::title_font(12.5),
        fg,
    );
    painter.text(
        egui::pos2(right, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        time,
        egui::FontId::proportional(10.5),
        p.on_surface_variant,
    );
    if pin_resp.hovered() {
        painter.circle_filled(pin_rect.center(), 13.0, p.surface_container_highest);
    }
    theme::draw_icon(
        &painter,
        pin_rect.center(),
        if pinned {
            theme::icons::KEEP
        } else {
            theme::icons::PUSH_PIN
        },
        17.0,
        if pinned { p.primary } else { p.on_surface_variant },
    );
    let pin_resp = pin_resp.on_hover_text(if pinned {
        tr("Открепить чат")
    } else {
        tr("Закрепить чат")
    });
    let pin_clicked = pin_resp.clicked();
    let row_clicked = resp.clicked();
    resp.on_hover_text(title);
    (row_clicked && !pin_clicked, pin_clicked)
}

/// M3 extended FAB в начале drawer: тональная пилюля primary_container,
/// высота 56, радиус 16, иконка и подпись on_primary_container.
fn new_chat_button(ui: &mut egui::Ui, theme: &Theme) -> egui::Response {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 56.0),
        egui::Sense::click(),
    );
    let fill = if resp.hovered() {
        theme::lerp_color(p.primary_container, p.on_primary_container, 0.08)
    } else {
        p.primary_container
    };
    let painter = ui.painter();
    painter.rect_filled(rect, egui::Rounding::same(16.0), fill);
    let cy = rect.center().y;
    theme::draw_icon(
        painter,
        egui::pos2(rect.left() + 24.0, cy),
        theme::icons::ADD,
        20.0,
        p.on_primary_container,
    );
    painter.text(
        egui::pos2(rect.left() + 46.0, cy),
        egui::Align2::LEFT_CENTER,
        tr("Новый чат"),
        theme::title_font(14.0),
        p.on_primary_container,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// M3 large headline: eyebrow labelMedium, display 36, supporting body —
/// без волосяной линии: в Material You разделяют тоном и воздухом.
fn page_header(ui: &mut egui::Ui, theme: &Theme, overline: &str, title: &str, subtitle: &str) {
    ui.add_space(2.0);
    ui.label(theme.overline(overline));
    ui.add_space(2.0);
    ui.label(theme.display(title, 36.0));
    if !subtitle.is_empty() {
        ui.add_space(4.0);
        ui.label(theme.label(subtitle));
    }
    ui.add_space(18.0);
}

/// Заголовок группы в навигации: labelMedium M3, без линии.
fn section_label(ui: &mut egui::Ui, theme: &Theme, text: &str) {
    ui.add_space(8.0);
    ui.label(theme.section(text));
    ui.add_space(2.0);
}

/// Имя файла из пути (и для Windows, и для Linux).
fn file_name(path: &str) -> String {
    path.replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or(path)
        .to_string()
}

/// Строка загруженной модели: тональная точка, имя и подпись-источник.
fn loaded_row(ui: &mut egui::Ui, theme: &Theme, name: &str, source: &str, details: &str, color: egui::Color32) {
    let p = theme.pal;
    egui::Frame::none()
        .fill(p.surface_container_high)
        .rounding(egui::Rounding::same(12.0))
        .inner_margin(egui::Margin::symmetric(12.0, 8.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.5, color);
                ui.add_space(2.0);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(name)
                            .font(egui::FontId::new(13.5, theme::medium_family()))
                            .color(p.on_surface),
                    );
                    let meta = if details.is_empty() {
                        source.to_string()
                    } else {
                        format!("{source} · {details}")
                    };
                    ui.label(RichText::new(meta).size(11.5).color(p.on_surface_variant));
                });
            });
        });
}

#[derive(Clone, Copy)]
enum WindowButton {
    Minimize,
    Maximize(bool),
    Close,
}

/// Кнопка окна в шапке: 40×32, при наведении — M3-круг.
fn window_button(ui: &mut egui::Ui, theme: &Theme, kind: WindowButton) -> egui::Response {
    let p = theme.pal;
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(40.0, 32.0), egui::Sense::click());
    let hover = resp.hovered();
    let close = matches!(kind, WindowButton::Close);
    let painter = ui.painter();
    if hover {
        let fill = if close {
            p.error_container
        } else {
            p.surface_container_highest
        };
        painter.circle_filled(rect.center(), 15.0, fill);
    }
    let color = if close && hover {
        p.on_error_container
    } else {
        p.on_surface_variant
    };
    let stroke = egui::Stroke::new(1.4_f32, color);
    let c = rect.center();
    match kind {
        WindowButton::Minimize => {
            theme::draw_icon(painter, c, theme::icons::MINIMIZE, 16.0, color);
        }
        WindowButton::Maximize(false) => {
            theme::draw_icon(painter, c, theme::icons::MAXIMIZE, 14.0, color);
        }
        WindowButton::Maximize(true) => {
            let back = egui::Rect::from_min_size(egui::pos2(c.x - 4.0, c.y - 5.5), egui::vec2(8.5, 8.5));
            let front = egui::Rect::from_min_size(egui::pos2(c.x - 5.5, c.y - 4.0), egui::vec2(8.5, 8.5));
            painter.rect_stroke(back, egui::Rounding::same(2.0), stroke);
            painter.rect_filled(back.intersect(front), 0.0, p.surface_container_low);
            painter.rect_stroke(front, egui::Rounding::same(2.0), stroke);
        }
        WindowButton::Close => {
            theme::draw_icon(painter, c, theme::icons::CLOSE, 16.0, color);
        }
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Края окна без нативной рамки: курсор-стрелки и старт ресайза.
fn draw_resize_edges(ctx: &egui::Context) {
    let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
    if maximized {
        return;
    }
    let Some(pos) = ctx.input(|i| i.pointer.hover_pos()) else {
        return;
    };
    let r = ctx.screen_rect();
    let edge = 6.0;
    let corner = 12.0;
    let (l, rr) = (pos.x - r.left(), r.right() - pos.x);
    let (t, b) = (pos.y - r.top(), r.bottom() - pos.y);
    use egui::viewport::ResizeDirection as D;
    let dir = if l < corner && t < corner {
        Some((D::NorthWest, egui::CursorIcon::ResizeNwSe))
    } else if rr < corner && t < corner {
        Some((D::NorthEast, egui::CursorIcon::ResizeNeSw))
    } else if l < corner && b < corner {
        Some((D::SouthWest, egui::CursorIcon::ResizeNeSw))
    } else if rr < corner && b < corner {
        Some((D::SouthEast, egui::CursorIcon::ResizeNwSe))
    } else if l < edge {
        Some((D::West, egui::CursorIcon::ResizeHorizontal))
    } else if rr < edge {
        Some((D::East, egui::CursorIcon::ResizeHorizontal))
    } else if t < edge {
        Some((D::North, egui::CursorIcon::ResizeVertical))
    } else if b < edge {
        Some((D::South, egui::CursorIcon::ResizeVertical))
    } else {
        None
    };
    if let Some((dir, icon)) = dir {
        ctx.set_cursor_icon(icon);
        if ctx.input(|i| i.pointer.primary_pressed()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(dir));
        }
    }
}

/// Простые векторные иконки, чтобы не тянуть icon-шрифт.
fn nav_icon(painter: &egui::Painter, rect: egui::Rect, tab: Tab, color: egui::Color32, _accent: egui::Color32) {
    let code = match tab {
        Tab::Chat => theme::icons::CHAT,
        Tab::Download => theme::icons::DASHBOARD,
        Tab::Train => theme::icons::TUNE,
        Tab::Docs => {
            draw_docs_icon(painter, egui::pos2(rect.left() + 22.0, rect.center().y), color);
            return;
        }
        Tab::Settings => theme::icons::SETTINGS,
    };
    theme::draw_icon(
        painter,
        egui::pos2(rect.left() + 22.0, rect.center().y),
        code,
        21.0,
        color,
    );
}

/// Иконки «Инструкции» нет в компактном subset Material Symbols Rounded,
/// поэтому рисуем книгу в том же линейном стиле.
fn draw_docs_icon(painter: &egui::Painter, center: egui::Pos2, color: egui::Color32) {
    let stroke = egui::Stroke::new(1.7_f32, color);
    let r = egui::Rect::from_center_size(center, egui::vec2(17.0, 19.0));
    painter.rect_stroke(r, egui::Rounding::same(2.0), stroke);
    painter.line_segment(
        [
            egui::pos2(center.x, r.top() + 2.0),
            egui::pos2(center.x, r.bottom() - 2.0),
        ],
        stroke,
    );
    for y in [r.top() + 7.0, r.top() + 11.0] {
        painter.line_segment(
            [egui::pos2(r.left() + 3.5, y), egui::pos2(center.x - 2.0, y)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(center.x + 2.0, y), egui::pos2(r.right() - 3.5, y)],
            stroke,
        );
    }
}

impl GuiApp {
    fn preview_row(&self, ui: &mut egui::Ui, label: &str, value: String) {
        let p = self.theme.pal;
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).size(12.5).color(p.on_surface_variant));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(value).size(12.5).color(p.on_surface));
            });
        });
    }

    fn ui_hub(&mut self, ui: &mut egui::Ui) {
        // CPU/RAM берём из системы — не ждём Python-проверку.
        let (ram, total) = crate::sysinfo::ram();
        let vram = match &self.check {
            CheckState::Done(rep) => rep.hardware.vram_gb.unwrap_or(0.0),
            _ => 0.0,
        };
        let cpu = crate::sysinfo::cpu_count() as u32;
        let action = self.downloads.draw(
            ui,
            &self.theme,
            &self.base.python,
            &self.base.engine,
            &self.base.ws,
            &self.chat.models,
            cpu,
            ram,
            total,
            vram,
            &self.settings.hf_user,
            &self.settings.hub_quants,
        );
        match action {
            Some(crate::downloads::HubAction::UseModel(path)) => {
                self.chat.select_model(path);
                self.tab = Tab::Chat;
                self.content_alpha = 0.0;
            }
            Some(crate::downloads::HubAction::Downloaded) => {
                self.chat.rescan(&self.base.ws);
            }
            None => {}
        }
    }

    fn ui_settings(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        let mut dirty = false;
        ui.set_max_width(1040.0);
        page_header(
            ui,
            &self.theme,
            tr("Конфигурация"),
            tr("Настройки"),
            tr("Внешний вид, чат, обучение и пути"),
        );

        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Внешний вид")));
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Тема")));
                let cur = if self.theme_oled {
                    "OLED"
                } else if self.theme_dark {
                    tr("Тёмная")
                } else {
                    tr("Светлая")
                };
                if let Some(v) = theme::segmented(
                    ui,
                    &self.theme,
                    &[tr("Светлая"), tr("Тёмная"), "OLED"],
                    cur,
                ) {
                    let (dark, oled) = if v == "OLED" {
                        (true, true)
                    } else if v == tr("Тёмная") {
                        (true, false)
                    } else {
                        (false, false)
                    };
                    if dark != self.theme_dark || oled != self.theme_oled {
                        let from = self.theme.pal;
                        self.theme_dark = dark;
                        self.theme_oled = oled;
                        self.theme_anim = Some((from, 0.0));
                        dirty = true;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Язык интерфейса")));
                let cur = match self.settings.lang.as_str() {
                    "en" => "EN",
                    "es" => "ES",
                    _ => "RU",
                };
                if let Some(v) = theme::segmented(ui, &self.theme, &["RU", "EN", "ES"], cur) {
                    let lang = match v.as_str() {
                        "EN" => "en",
                        "ES" => "es",
                        _ => "ru",
                    };
                    if lang != self.settings.lang {
                        self.settings.lang = lang.into();
                        crate::i18n::set_lang(&self.settings.lang);
                        dirty = true;
                    }
                }
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(self.theme.label(tr("Цвет схемы")));
                if theme::button(ui, &self.theme, tr("Системный"), ButtonKind::Tonal, true).clicked() {
                    let from = self.theme.pal;
                    self.settings.seed = "system".into();
                    let new_seed = crate::settings::resolve_seed("system");
                    if new_seed != self.seed {
                        self.seed = new_seed;
                        self.theme_anim = Some((from, 0.0));
                    }
                    dirty = true;
                }
                for hex in ["#0e9f6e", "#006fc7", "#7c4dff", "#f57c00", "#d32f2f", "#c2185b"] {
                    let rgb = crate::settings::parse_seed(hex).unwrap_or([0, 0, 0]);
                    let selected = self.seed == rgb;
                    // Круглые свотчи M3: 32×32, выбранный — с тональным кольцом.
                    let swatch = egui::Button::new("")
                        .fill(egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]))
                        .rounding(egui::Rounding::same(16.0))
                        .min_size(egui::vec2(32.0, 32.0))
                        .stroke(if selected {
                            egui::Stroke::new(2.0_f32, p.on_surface)
                        } else {
                            egui::Stroke::new(1.0_f32, p.outline_variant)
                        });
                    if ui.add(swatch).clicked() {
                        let from = self.theme.pal;
                        self.seed = rgb;
                        self.settings.seed = hex.to_string();
                        self.theme_anim = Some((from, 0.0));
                        dirty = true;
                    }
                }
                // Кастомный свотч — такая же круглая пилюля 32×32, как остальные;
                // по клику открывается M3-диалог выбора цвета.
                let mut custom = self.seed;
                let mut custom_changed = false;
                color_seed_swatch(ui, &self.theme, &mut custom, &mut custom_changed);
                if custom_changed {
                    let from = self.theme.pal;
                    self.seed = custom;
                    self.settings.seed = crate::settings::seed_hex(custom);
                    self.theme_anim = Some((from, 0.0));
                    dirty = true;
                }
            });
        });

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Что вам нравится?")));
            ui.label(self.theme.label(tr(
                "От этого зависят стартовые настройки — их всегда можно изменить ниже.",
            )));
            ui.horizontal_wrapped(|ui| {
                ui.label(self.theme.label(tr("Профиль")));
                let chat = crate::tf!("Общаться с ИИ", "Chat with AI", "Charlar con IA");
                let experiment = crate::tf!("Экспериментировать", "Experiment", "Experimentar");
                let train = crate::tf!("Обучать", "Train", "Entrenar");
                let cur = match self.settings.profile.as_str() {
                    "experiment" => experiment.as_str(),
                    "train" => train.as_str(),
                    _ => chat.as_str(),
                };
                if let Some(v) = theme::segmented(
                    ui,
                    &self.theme,
                    &[chat.as_str(), experiment.as_str(), train.as_str()],
                    cur,
                ) {
                    let profile = if v == experiment {
                        "experiment"
                    } else if v == train {
                        "train"
                    } else {
                        "chat"
                    };
                    crate::settings::apply_profile(&mut self.settings, profile);
                    self.form.preset = self.settings.train_preset.clone();
                    dirty = true;
                }
            });
            let hint = match self.settings.profile.as_str() {
                "experiment" => crate::tf!(
                    "Агент и Think включены; профиль нагрузки work, хаб — Unsloth.",
                    "Agent and Think enabled; load profile work, hub — Unsloth.",
                    "Agente y Think activados; perfil work, hub — Unsloth."
                ),
                "train" => crate::tf!(
                    "Профиль нагрузки max, хаб — под железо; агент и Think выключены.",
                    "Load profile max, hub — runnable; agent and Think off.",
                    "Perfil max, hub — ejecutable; agente y Think desactivados."
                ),
                _ => crate::tf!(
                    "Чат, модели и хаб: агент, Think и веб-поиск выключены.",
                    "Chat, models and hub: agent, Think and web search are off.",
                    "Chat, modelos y hub: agente, Think y búsqueda web desactivados."
                ),
            };
            ui.label(self.theme.label(hint));
        });

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Чат")));
            ui.horizontal_wrapped(|ui| {
                ui.label(self.theme.label(tr("Потоки")));
                if ui.add(egui::DragValue::new(&mut self.settings.chat_threads).range(1..=64)).changed() {
                    dirty = true;
                }
                ui.add_space(10.0);
                ui.label(self.theme.label(tr("Контекст")));
                if ui.add(egui::DragValue::new(&mut self.settings.chat_ctx).range(256..=32768)).changed() {
                    dirty = true;
                }
                ui.add_space(10.0);
                ui.label(self.theme.label(tr("Макс. токенов")));
                if ui.add(egui::DragValue::new(&mut self.settings.chat_max_tokens).range(16..=4096)).changed() {
                    dirty = true;
                }
                ui.add_space(10.0);
                ui.label(self.theme.label("temp"));
                if ui.add(egui::DragValue::new(&mut self.settings.chat_temp).range(0.0..=2.0).speed(0.01)).changed() {
                    dirty = true;
                }
                ui.add_space(10.0);
                ui.label(self.theme.label(tr("KV-кэш")));
                let cur = self.settings.chat_kv.clone();
                egui::ComboBox::from_id_salt("set_kv").selected_text(cur).show_ui(ui, |ui| {
                    for kv in ["f16", "q8_0", "q4_0"] {
                        if ui.selectable_value(&mut self.settings.chat_kv, kv.to_string(), kv).changed() {
                            dirty = true;
                        }
                    }
                });
            });
            ui.add_space(8.0);
            if ui
                .checkbox(
                    &mut self.settings.chat_moe_lazy,
                    tr("MoE: грузить только используемые эксперты (эксперимент)"),
                )
                .changed()
            {
                dirty = true;
            }
            if self.settings.chat_moe_lazy {
                ui.label(self.theme.label(tr(
                    "Экспериментально: transformers — эксперты читаются с SSD по требованию; GGUF — mmap без прогрева и сброс страниц после ответа. Сильно нагружает диск и CPU.",
                )));
            }
        });

        ui.add_space(10.0);
        let mut recheck_env = false;
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Устройство")));
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Считать на")));
                let cur = match self.settings.device.as_str() {
                    "cpu" => "CPU",
                    "cuda" | "gpu" => "GPU",
                    _ => tr("Авто"),
                };
                if let Some(v) =
                    theme::segmented(ui, &self.theme, &[tr("Авто"), "CPU", "GPU"], cur)
                {
                    let mode = if v == "CPU" {
                        "cpu"
                    } else if v == "GPU" {
                        "cuda"
                    } else {
                        "auto"
                    };
                    if mode != self.settings.device {
                        self.settings.device = mode.to_string();
                        dirty = true;
                    }
                }
                if theme::button(ui, &self.theme, tr("Проверить окружение"), ButtonKind::Text, true)
                    .clicked()
                {
                    recheck_env = true;
                }
            });
            if let Some(cuda) = self.setup.report.as_ref().and_then(|r| r.cuda) {
                if cuda {
                    let ver = self
                        .setup
                        .report
                        .as_ref()
                        .and_then(|r| r.torch_cuda.clone())
                        .unwrap_or_else(|| "?".into());
                    let gpu = self
                        .setup
                        .report
                        .as_ref()
                        .and_then(|r| r.gpu.clone())
                        .unwrap_or_else(|| "GPU".into());
                    ui.label(self.theme.label(&crate::tf!(
                        "CUDA доступна: {ver} · {gpu}",
                        "CUDA available: {ver} · {gpu}", "CUDA disponible: {ver} · {gpu}"
                    )));
                } else {
                    ui.label(
                        egui::RichText::new(tr(
                            "PyTorch CPU-only: GPU-режим не заработает без CUDA-сборки PyTorch.",
                        ))
                        .color(warn_color()),
                    );
                }
            }
            ui.label(self.theme.label(tr(
                "GPU требует CUDA-сборку PyTorch и драйвер NVIDIA; для GGUF — CUDA-сборку llama.cpp. В релизе llama.cpp CPU-сборка, поэтому GGUF останется на CPU.",
            )));
        });
        if recheck_env {
            self.start_setup_check(true);
        }

        ui.add_space(10.0);
        self.ui_loaded_models(ui);

        ui.add_space(10.0);
        self.ui_mods(ui);

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Хаб моделей")));
            text_row(
                ui,
                &self.theme,
                tr("Автор релизов на Hugging Face"),
                &mut self.settings.hf_user,
                "YoSaNoo",
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Кванты в ленте")));
                let cur = if self.settings.hub_quants == "runnable" {
                    tr("Под железо")
                } else {
                    "Unsloth"
                };
                if let Some(v) =
                    theme::segmented(ui, &self.theme, &["Unsloth", tr("Под железо")], cur)
                {
                    let mode = if v == tr("Под железо") { "runnable" } else { "unsloth" };
                    if mode != self.settings.hub_quants {
                        self.settings.hub_quants = mode.to_string();
                        dirty = true;
                    }
                }
            });
        });

        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Обучение по умолчанию")));
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Профиль нагрузки")));
                if let Some(v) = theme::segmented(
                    ui,
                    &self.theme,
                    &["game", "work", "max", "turbo"],
                    &self.settings.train_preset.clone(),
                ) {
                    self.settings.train_preset = v.clone();
                    self.form.preset = v;
                    dirty = true;
                }
            });
        });

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Пути")));
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Python (пусто — авто)")));
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut self.settings.python)
                            .desired_width(320.0)
                            .hint_text("python.exe"),
                    )
                    .changed()
                {
                    dirty = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Движок (пусто — авто)")));
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut self.settings.engine)
                            .desired_width(320.0)
                            .hint_text(tr("папка с main.py")),
                    )
                    .changed()
                {
                    dirty = true;
                }
            });
            ui.label(
                self.theme
                    .label(crate::tf!("Рабочая папка: {}", "Working folder: {}", "Carpeta de trabajo: {}", self.base.ws.display())),
            );
        });

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Папки моделей")));
            ui.label(self.theme.label(tr(
                "Модели из Ollama и LM Studio; папки можно подключать и отключать.",
            )));
            if self.settings.extra_model_dirs.is_empty() {
                ui.label(self.theme.label(tr("Дополнительные папки не подключены.")));
            } else {
                let dirs = self.settings.extra_model_dirs.clone();
                for path in dirs {
                    ui.horizontal(|ui| {
                        if theme::button(ui, &self.theme, tr("Убрать"), ButtonKind::Text, true)
                            .clicked()
                        {
                            self.settings.extra_model_dirs.retain(|x| x != &path);
                            dirty = true;
                        }
                        ui.add(
                            egui::Label::new(
                                RichText::new(&path)
                                    .font(egui::FontId::monospace(11.5))
                                    .color(p.on_surface_variant),
                            )
                            .wrap(),
                        );
                    });
                }
            }
            ui.add_space(4.0);
            if theme::button(
                ui,
                &self.theme,
                tr("Найти LM Studio / Ollama"),
                ButtonKind::Tonal,
                true,
            )
            .clicked()
            {
                for source in crate::model_sources::detect_sources() {
                    let path = source.path.to_string_lossy().to_string();
                    if !self.settings.extra_model_dirs.iter().any(|x| x == &path) {
                        self.settings.extra_model_dirs.push(path);
                        dirty = true;
                    }
                }
            }
        });

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            if theme::button(ui, &self.theme, tr("Сбросить настройки"), ButtonKind::Tonal, true).clicked() {
                let welcome_done = self.settings.welcome_done;
                self.settings = crate::settings::AppSettings::default();
                // Сброс настроек не делает пользователя «первым запуском».
                self.settings.welcome_done = welcome_done;
                self.theme_dark = false;
                self.theme_oled = false;
                self.seed = crate::settings::resolve_seed("system");
                self.theme = Theme::from_seed_mode(self.seed, false, false);
                self.theme_anim = None;
                self.apply_settings();
                self.persist_settings();
            }
            ui.label(self.theme.label(tr("Тема, цвет, параметры чата и пути.")));
        });

        ui.add_space(10.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("О программе")));
            ui.label(self.theme.label(crate::tf!(
                "Local Forge {} · публичная бета",
                "Local Forge {} · public beta", "Local Forge {} · beta pública",
                env!("CARGO_PKG_VERSION")
            )));
            ui.label(self.theme.label(tr("Локальный запуск GGUF-моделей, хаб, обучение и публичный API. Без облака.")));
            ui.label(self.theme.label(tr("Бета: возможны ошибки. Публичный API — только через Radmin VPN, ключ фиксированный.")));
        });

        ui.add_space(10.0);
        let mut deps_recheck = false;
        let mut deps_download = false;
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Зависимости")));
            if let Some(r) = self.setup.report.clone() {
                let python_bad = !r.python_ok || !r.missing.is_empty();
                if python_bad {
                    ui.add(
                        egui::Label::new(
                            RichText::new(tr(
                                "Без Python-зависимостей программа не будет работать. Настройки при этом сохраняются — установите зависимости и нажмите «Проверить снова».",
                            ))
                            .color(self.theme.pal.error),
                        )
                        .wrap(),
                    );
                    if !r.python_ok {
                        ui.label(self.theme.label(crate::tf!(
                            "Python не запускается: {}",
                            "Python did not start: {}", "Python no se inició: {}",
                            r.error.clone().unwrap_or_else(|| r.python.clone())
                        )));
                    }
                    if !r.missing.is_empty() {
                        ui.label(self.theme.label(tr("Не найдены модули Python:")));
                        for m in &r.missing {
                            ui.label(self.theme.mono(m.clone(), 12.0));
                        }
                    }
                } else {
                    ui.label(self.theme.label(tr("Python-зависимости установлены.")));
                }
                if !r.llama_ok {
                    ui.label(
                        RichText::new(tr(
                            "llama-server не найден в llama_bin — GGUF-чат не запустится.",
                        ))
                        .color(warn_color()),
                    );
                }
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if !r.python_ok
                        && theme::button(
                            ui,
                            &self.theme,
                            tr("Скачать Python"),
                            ButtonKind::Tonal,
                            true,
                        )
                        .clicked()
                    {
                        deps_download = true;
                    }
                    if python_bad
                        && theme::button(
                            ui,
                            &self.theme,
                            tr("Установить зависимости"),
                            ButtonKind::Tonal,
                            true,
                        )
                        .clicked()
                    {
                        run_setup(&self.base.ws);
                    }
                    if theme::button(
                        ui,
                        &self.theme,
                        tr("Проверить снова"),
                        ButtonKind::Text,
                        true,
                    )
                    .clicked()
                    {
                        deps_recheck = true;
                    }
                });
            } else {
                ui.label(self.theme.label(tr("Проверяю зависимости…")));
            }
        });
        if deps_download {
            open_url("https://www.python.org/downloads/");
        }
        if deps_recheck {
            self.start_setup_check(true);
        }

        if dirty {
            self.apply_settings();
            self.persist_settings();
        }
    }

    /// Карточка «Моды и MCP»: список модов, папка и шаблон MCP-сервера.
    fn ui_mods(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        let dir = crate::mods::mods_dir();
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(crate::tf!("Моды и MCP", "Mods and MCP", "Mods y MCP")));
            ui.label(self.theme.label(crate::tf!(
                "Моды дают агенту дополнительные инструменты: каждая папка в mods — это mod.json и MCP-сервер (stdio, JSON-RPC). Свой MCP можно создать вручную по кнопке ниже или попросить агента в чате — он вызовет create_mcp_tool и инструменты появятся на следующем шаге.",
                "Mods add custom tools to the agent: each folder in mods holds a mod.json and an MCP server (stdio, JSON-RPC). Create your own MCP manually with the button below, or ask the agent in chat — it calls create_mcp_tool and the tools appear on the next step.", "Los mods añaden herramientas personalizadas al agente: cada carpeta en mods contiene un mod.json y un servidor MCP (stdio, JSON-RPC). Crea tu propio MCP manualmente con el botón de abajo o pide al agente en el chat que lo cree: llama a create_mcp_tool y las herramientas aparecen en el siguiente paso."
            )));
            ui.label(
                RichText::new(dir.display().to_string())
                    .font(egui::FontId::monospace(11.0))
                    .color(p.on_surface_variant),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let open_label = crate::tf!("Открыть папку модов", "Open mods folder", "Abrir carpeta de mods");
                if theme::button(ui, &self.theme, &open_label, ButtonKind::Tonal, true).clicked() {
                    match crate::mods::ensure_dir().and_then(|d| crate::mods::open_dir(&d)) {
                        Ok(()) => self.mods_note = None,
                        Err(e) => self.mods_note = Some(e),
                    }
                }
                let create_label = crate::tf!("Создать пример MCP", "Create MCP example", "Crear ejemplo MCP");
                if theme::button(ui, &self.theme, &create_label, ButtonKind::Tonal, true).clicked() {
                    match crate::mods::create_example() {
                        Ok(path) => {
                            let _ = crate::mods::open_dir(&path);
                            self.mods_note = Some(crate::tf!(
                                "Создан пример: {}",
                                "Created example: {}", "Ejemplo creado: {}",
                                path.display()
                            ));
                        }
                        Err(e) => self.mods_note = Some(e),
                    }
                }
            });
            if let Some(note) = &self.mods_note {
                ui.label(RichText::new(note.clone()).size(11.5).color(p.on_surface_variant));
            }
            ui.add_space(6.0);
            let mods = crate::mods::scan();
            if mods.is_empty() {
                ui.label(self.theme.label(crate::tf!(
                    "Модов пока нет. Инструменты появятся у агента после добавления папки с mod.json; движок подхватит их при следующем запуске агента.",
                    "No mods yet. Tools become available to the agent after you add a folder with a mod.json; the engine picks them up the next time the agent runs.", "Aún no hay mods. Las herramientas estarán disponibles para el agente cuando añadas una carpeta con un mod.json; el motor las recogerá la próxima vez que se ejecute el agente."
                )));
            } else {
                for m in mods {
                    ui.horizontal_wrapped(|ui| {
                        let title = if m.version.is_empty() {
                            format!("{}  ({})", m.name, m.folder)
                        } else {
                            format!("{} {}  ({})", m.name, m.version, m.folder)
                        };
                        ui.label(
                            RichText::new(title)
                                .font(theme::title_font(12.5))
                                .color(p.on_surface),
                        );
                        let status = if !m.enabled {
                            crate::tf!("отключён", "disabled", "desactivado").to_string()
                        } else if m.mcp_ok {
                            "MCP".to_string()
                        } else {
                            crate::tf!("нет MCP", "no MCP", "sin MCP").to_string()
                        };
                        theme::chip(ui, &self.theme, &status);
                        ui.label(
                            RichText::new(format!("id: {}", m.id))
                                .size(11.0)
                                .color(p.on_surface_variant),
                        );
                        if let Some(err) = &m.error {
                            ui.label(RichText::new(err.clone()).size(11.0).color(p.error));
                        } else if !m.description.is_empty() {
                            ui.label(self.theme.label(m.description.clone()));
                        }
                    });
                }
            }
            ui.add_space(4.0);
            ui.label(self.theme.label(crate::tf!(
                "Инструменты модов получают в агенте префикс mcp_<id>__ и видны модели как обычные tools. Ошибки MCP-серверов пишутся в журнал чата.",
                "Mod tools get the prefix mcp_<id>__ and are presented to the model as regular tools. MCP server errors go to the chat log.", "Las herramientas de mods reciben el prefijo mcp_<id>__ y se muestran al modelo como herramientas normales. Los errores del servidor MCP van al registro del chat."
            )));
        });
    }

    /// Карточка «Загруженные модели»: свои чат и обучение + то, что
    /// сканер нашёл в Ollama, llama.cpp и других процессах.
    fn ui_loaded_models(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(self.theme.section(tr("Загруженные модели")));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::button(
                        ui,
                        &self.theme,
                        tr("Обновить"),
                        ButtonKind::Text,
                        !self.loaded_models.busy(),
                    )
                    .clicked()
                    {
                        self.loaded_models
                            .start(&self.base.python, &self.base.engine, &self.base.ws);
                    }
                    if self.loaded_models.busy() {
                        ui.add(egui::Spinner::new().size(14.0).color(p.primary));
                    }
                });
            });
            ui.label(self.theme.label(tr(
                "Что сейчас находится в памяти: этот Local Forge, Ollama и другие llama.cpp.",
            )));
            ui.add_space(6.0);

            // Свои модели: это окно знает их состояние напрямую.
            let mut shown_own = false;
            let chat_loaded = matches!(
                self.chat.status,
                crate::chat::Status::Ready | crate::chat::Status::Generating
            );
            if chat_loaded && !self.chat.model.is_empty() {
                let name = file_name(&self.chat.model);
                let details = if self.chat.info.is_empty() {
                    String::new()
                } else {
                    self.chat.info.clone()
                };
                loaded_row(ui, &self.theme, &name, tr("Local Forge · чат"), &details, p.primary);
                shown_own = true;
            } else if self.chat.status == crate::chat::Status::Loading && !self.chat.model.is_empty() {
                let name = file_name(&self.chat.model);
                loaded_row(
                    ui,
                    &self.theme,
                    &name,
                    tr("Local Forge · чат"),
                    tr("загружается…"),
                    p.secondary,
                );
                shown_own = true;
            }
            if self.phase == Phase::Running && !self.form.model.is_empty() {
                let name = file_name(&self.form.model);
                loaded_row(
                    ui,
                    &self.theme,
                    &name,
                    tr("Local Forge · обучение"),
                    tr("идёт обучение"),
                    p.primary,
                );
                shown_own = true;
            }

            if let Some(err) = self.loaded_models.error() {
                ui.label(RichText::new(err).size(12.5).color(p.error));
            }

            let mut extra = 0usize;
            if let Some(report) = self.loaded_models.report() {
                for m in &report.models {
                    let (badge, color) = match m.source.as_str() {
                        "ollama" => ("Ollama", p.tertiary),
                        "python" => (tr("Local Forge · обучение"), p.tertiary),
                        _ => ("llama.cpp", p.secondary),
                    };
                    let mut parts: Vec<String> = Vec::new();
                    if let Some(pid) = m.pid {
                        parts.push(crate::tf!("PID {}", "PID {}", "PID {}", pid));
                    }
                    if let Some(mb) = m.size_mb {
                        parts.push(crate::tf!("{:.0} МБ", "{:.0} MB", "{:.0} MB", mb));
                    }
                    if let Some(v) = m.vram_mb {
                        parts.push(crate::tf!("VRAM {:.0} МБ", "VRAM {:.0} MB", "VRAM {:.0} MB", v));
                    }
                    if let Some(ctx) = m.ctx {
                        parts.push(crate::tf!("контекст {}", "context {}", "contexto {}", ctx));
                    }
                    if let Some(port) = m.port {
                        parts.push(crate::tf!("порт {}", "port {}", "puerto {}", port));
                    }
                    loaded_row(ui, &self.theme, &m.name, badge, &parts.join(" · "), color);
                    extra += 1;
                }
            } else if self.loaded_models.busy() && !shown_own {
                ui.label(self.theme.label(tr("Проверяю загруженные модели…")));
            }

            if !shown_own
                && extra == 0
                && !self.loaded_models.busy()
                && self.loaded_models.error().is_none()
            {
                if self.loaded_models.report().is_some() {
                    ui.label(self.theme.label(tr("Сейчас нет загруженных моделей.")));
                } else {
                    ui.label(self.theme.label(tr("Проверяю загруженные модели…")));
                }
            }
        });
    }

    fn start_docs_check(&mut self) {
        if matches!(self.docs_check, DocsCheckState::Running(_)) {
            return;
        }
        let python = self.base.python.clone();
        let engine = self.base.engine.clone();
        let ws = self.base.ws.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(gpu_check::run(&python, &engine, &ws));
        });
        self.docs_check = DocsCheckState::Running(rx);
    }

    fn poll_docs_check(&mut self) {
        let result = match &self.docs_check {
            DocsCheckState::Running(rx) => match rx.try_recv() {
                Ok(res) => Some(res),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Err(tr("Проверка прервана").to_string()))
                }
            },
            _ => None,
        };
        if let Some(res) = result {
            self.docs_check = match res {
                Ok(info) => DocsCheckState::Done(info),
                Err(e) => DocsCheckState::Failed(e),
            };
        }
    }

    fn ui_docs(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        ui.label(
            RichText::new(tr("Инструкции"))
                .font(egui::FontId::new(30.0, theme::bold_family()))
                .color(p.on_surface),
        );
        ui.label(
            RichText::new(tr("Пошаговые ответы на частые вопросы по железу и запуску"))
                .size(13.0)
                .color(p.on_surface_variant),
        );
        ui.add_space(12.0);

        if docs::DOCS.len() > 1 {
            for (idx, doc) in docs::DOCS.iter().enumerate() {
                let selected = idx == self.docs_selected;
                let kind = if selected { ButtonKind::Filled } else { ButtonKind::Outlined };
                if theme::button(ui, &self.theme, docs::title(doc), kind, true).clicked() {
                    self.docs_selected = idx;
                }
            }
            ui.add_space(10.0);
        }

        let idx = self.docs_selected.min(docs::DOCS.len().saturating_sub(1));
        let Some(doc) = docs::DOCS.get(idx) else {
            return;
        };
        ui.label(
            RichText::new(docs::title(doc))
                .font(egui::FontId::new(23.0, theme::bold_family()))
                .color(p.on_surface),
        );
        ui.add_space(8.0);

        if doc.id == "nvidia-gpu" {
            self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.ui_gpu_check(ui);
            });
            ui.add_space(10.0);
        }

        let body = docs::body(doc);
        let body = body.split_once('\n').map(|(_, rest)| rest).unwrap_or(body);
        self.render_markdown(ui, body);
    }

    fn ui_gpu_check(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Проверка NVIDIA GPU"))
                    .font(egui::FontId::new(16.5, theme::bold_family()))
                    .color(p.on_surface),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let running = matches!(self.docs_check, DocsCheckState::Running(_));
                if theme::button(
                    ui,
                    &self.theme,
                    tr("Проверить GPU и драйвер"),
                    ButtonKind::Tonal,
                    !running,
                )
                .clicked()
                {
                    self.start_docs_check();
                }
            });
        });
        ui.add_space(4.0);

        match &self.docs_check {
            DocsCheckState::Idle => {
                ui.label(
                    RichText::new(tr("Нажми кнопку — Local Forge определит карту и сравнит драйвер с базой NVIDIA."))
                        .size(12.5)
                        .color(p.on_surface_variant),
                );
            }
            DocsCheckState::Running(_) => {
                ui.label(RichText::new(tr("Проверяю GPU и драйвер…")).color(p.primary).size(13.0));
            }
            DocsCheckState::Failed(e) => {
                ui.label(RichText::new(e).color(p.error).size(12.5));
            }
            DocsCheckState::Done(info) => {
                if !info.ok {
                    ui.label(
                        RichText::new(info.error.clone().unwrap_or_else(|| tr("NVIDIA GPU не найден").into()))
                            .color(p.error)
                            .size(13.0),
                    );
                } else {
                    if let Some(gpu) = &info.gpu {
                        ui.label(RichText::new(gpu).size(14.0).color(p.on_surface));
                    }
                    if let Some(laptop) = info.laptop {
                        ui.label(
                            RichText::new(if laptop {
                                tr("Ноутбучная видеокарта")
                            } else {
                                tr("Настольная видеокарта")
                            })
                            .size(12.0)
                            .color(p.on_surface_variant),
                        );
                    }
                    ui.horizontal_wrapped(|ui| {
                        if let Some(v) = &info.installed {
                            ui.label(RichText::new(crate::tf!("Установлено: {}", "Installed: {}", "Instalados: {}", v)).size(12.5).color(p.on_surface_variant));
                        }
                        if let Some(v) = &info.latest {
                            ui.label(RichText::new(crate::tf!("Последняя: {}", "Latest: {}", "Última: {}", v)).size(12.5).color(p.on_surface_variant));
                        }
                    });
                    match info.update_available {
                        Some(true) => {
                            ui.label(RichText::new(tr("Доступно обновление драйвера")).color(warn_color()).size(13.0));
                        }
                        Some(false) => {
                            ui.label(RichText::new(tr("Драйвер актуален")).color(ok_color()).size(13.0));
                        }
                        None => {}
                    }
                    if let Some(err) = &info.latest_error {
                        ui.label(RichText::new(err).size(11.5).color(p.on_surface_variant));
                    }
                    if let Some(src) = &info.source {
                        ui.label(
                            RichText::new(crate::tf!("Источник: {}", "Source: {}", "Fuente: {}", src))
                                .size(11.0)
                                .color(p.on_surface_variant),
                        );
                    }
                    if let Some(url) = &info.driver_url {
                        if theme::button(ui, &self.theme, tr("Открыть страницу драйвера"), ButtonKind::Outlined, true).clicked() {
                            gpu_check::open_driver_page(url);
                        }
                    }
                }
            }
        }
    }

    fn render_markdown(&self, ui: &mut egui::Ui, body: &str) {
        let p = self.theme.pal;
        let mut code = false;
        for raw in body.lines() {
            let line = raw.trim_end();
            if line.trim_start().starts_with("```") {
                code = !code;
                ui.add_space(3.0);
                continue;
            }
            if code {
                ui.add(
                    egui::Label::new(RichText::new(line).monospace().size(12.0).color(p.on_surface))
                        .wrap_mode(egui::TextWrapMode::Wrap),
                );
                continue;
            }
            let t = line.trim_start();
            if t.is_empty() {
                ui.add_space(6.0);
            } else if let Some(rest) = t.strip_prefix("## ") {
                ui.add_space(8.0);
                ui.label(
                    RichText::new(strip_md(rest))
                        .font(egui::FontId::new(17.0, theme::bold_family()))
                        .color(p.on_surface),
                );
            } else if let Some(rest) = t.strip_prefix("- ") {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("•").color(p.primary));
                    ui.add(
                        egui::Label::new(RichText::new(strip_md(rest)).size(13.5).color(p.on_surface_variant))
                            .wrap_mode(egui::TextWrapMode::Wrap),
                    );
                });
            } else {
                ui.add(
                    egui::Label::new(RichText::new(strip_md(t)).size(13.5).color(p.on_surface_variant))
                        .wrap_mode(egui::TextWrapMode::Wrap),
                );
            }
        }
    }

    fn ui_preview(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let (status_text, status_color) = match &self.check {
                CheckState::Done(rep) if rep.errors > 0 => {
                    (crate::tf!("ошибок: {}", "errors: {}", "errores: {}", rep.errors), p.error)
                }
                CheckState::Done(rep) if rep.warnings > 0 => {
                    (crate::tf!("предупреждений: {}", "warnings: {}", "avisos: {}", rep.warnings), warn_color())
                }
                CheckState::Done(_) => (tr("проверка пройдена").to_string(), ok_color()),
                CheckState::Running(_) => (tr("проверяю…").to_string(), p.primary),
                _ => (tr("не проверено").to_string(), p.on_surface_variant),
            };
            ui.label(
                RichText::new(tr("Предпросмотр запуска"))
                    .font(egui::FontId::new(18.0, theme::bold_family()))
                    .color(p.on_surface),
            );
            ui.label(RichText::new(status_text).size(12.0).color(status_color));
            ui.add_space(8.0);
            let cfg = self.form.clone();
            self.preview_row(ui, tr("Модель"), cfg.model.clone());
            self.preview_row(ui, tr("Датасет"), cfg.train_file.clone());
            self.preview_row(ui, tr("Метод"), format!("{}", cfg.tune_mode));
            self.preview_row(ui, "LoRA r", if cfg.lora_r.is_empty() { tr("авто").into() } else { cfg.lora_r.clone() });
            self.preview_row(ui, tr("Контекст"), if cfg.max_length.is_empty() { tr("авто").into() } else { cfg.max_length.clone() });
            self.preview_row(ui, "Batch", if cfg.batch_size.is_empty() { tr("авто").into() } else { cfg.batch_size.clone() });
            self.preview_row(ui, "Grad accum", if cfg.grad_accum.is_empty() { tr("авто").into() } else { cfg.grad_accum.clone() });
            self.preview_row(ui, "LR", cfg.lr.clone());
            self.preview_row(ui, tr("Оптимизатор"), cfg.optimizer.clone());
            if let CheckState::Done(rep) = &self.check {
                let hw = &rep.hardware;
                self.preview_row(ui, tr("Оборудование"), if hw.cuda.unwrap_or(false) {
                    crate::tf!("{} / {:.1} ГБ VRAM", "{} / {:.1} GB VRAM", "{} / {:.1} GB VRAM", hw.gpu.clone().unwrap_or_default(), hw.vram_gb.unwrap_or(0.0))
                } else {
                    crate::tf!("CPU {} потоков", "CPU {} threads", "CPU: {} hilos", hw.cpu.unwrap_or(0))
                });
                self.preview_row(ui, tr("RAM свободно"), crate::tf!("{:.1} ГБ", "{:.1} GB", "{:.1} GB", hw.ram_avail_gb.unwrap_or(0.0)));
                // Суммарная оценка из forge_plan (уровень "memory").
                if let Some(m) = rep.checks.iter().find(|c| c.field == "memory") {
                    let color = match m.level.as_str() {
                        "warn" => warn_color(),
                        "error" => p.error,
                        "ok" => ok_color(),
                        _ => p.on_surface_variant,
                    };
                    ui.label(RichText::new(&m.message).size(12.0).color(color));
                }
            }
        });
    }

    fn ui_actions(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        match self.phase {
            Phase::Setup => {
                let checking = matches!(self.check, CheckState::Running(_));
                if theme::button(ui, &self.theme, tr("Проверить"), ButtonKind::Tonal, !checking).clicked() {
                    self.start_check();
                }
                if theme::button(ui, &self.theme, tr("Начать обучение"), ButtonKind::Filled, !checking)
                    .clicked()
                {
                    self.start_clicked();
                }
                if checking {
                    ui.label(self.theme.label(tr("Проверяю настройки…")));
                } else if let CheckState::Done(r) = &self.check {
                    if r.errors > 0 {
                        ui.label(RichText::new(crate::tf!("Ошибок: {}", "Errors: {}", "Errores: {}", r.errors)).color(p.error).size(13.0));
                    } else if r.warnings > 0 {
                        ui.label(
                            RichText::new(crate::tf!("Предупреждений: {}", "Warnings: {}", "Avisos: {}", r.warnings))
                                .color(warn_color())
                                .size(13.0),
                        );
                    } else {
                        ui.label(RichText::new(tr("Проверка пройдена")).color(p.primary).size(13.0));
                    }
                }
                if let Some(err) = &self.error {
                    ui.label(RichText::new(err).color(p.error).size(13.0));
                }
            }
            Phase::Running => {
                let profile = self.stats.profile.clone().unwrap_or_else(|| self.form.preset.clone());
                if let Some(picked) =
                    theme::segmented(ui, &self.theme, &["game", "work", "max", "turbo"], &profile)
                {
                    self.send(&picked);
                }
                if self.paused {
                    if theme::button(ui, &self.theme, tr("Продолжить"), ButtonKind::Tonal, !self.quitting).clicked() {
                        self.paused = false;
                        self.send("resume");
                    }
                } else if theme::button(ui, &self.theme, tr("Пауза"), ButtonKind::Tonal, !self.quitting).clicked() {
                    self.paused = true;
                    self.send("pause");
                }
                if theme::button(ui, &self.theme, tr("Сохранить"), ButtonKind::Tonal, !self.quitting).clicked() {
                    self.send("save");
                }
                if theme::button(ui, &self.theme, tr("Стоп"), ButtonKind::Danger, !self.quitting).clicked() {
                    self.quitting = true;
                    self.send("stop");
                }
            }
            Phase::Done => {
                if theme::button(ui, &self.theme, tr("Открыть папку"), ButtonKind::Tonal, true).clicked() {
                    let dir = self.base.ws.join(self.form.out.trim());
                    #[cfg(windows)]
                    {
                        let _ = std::process::Command::new("explorer").arg(&dir).spawn();
                    }
                    #[cfg(target_os = "linux")]
                    {
                        let _ = std::process::Command::new("xdg-open").arg(&dir).spawn();
                    }
                    #[cfg(target_os = "macos")]
                    {
                        let _ = std::process::Command::new("open").arg(&dir).spawn();
                    }
                }
                if theme::button(ui, &self.theme, tr("Ещё раз"), ButtonKind::Filled, true).clicked() {
                    self.phase = Phase::Setup;
                    self.runner = None;
                }
            }
        }
    }

    fn ui_setup(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        ui.set_max_width(860.0);
        if self.scroll_top && self.tab == Tab::Train {
            // Форма длинная: при первом показе возвращаем прокрутку наверх.
            ui.scroll_to_cursor(Some(egui::Align::Min));
            self.scroll_top = false;
        }
        page_header(
            ui,
            &self.theme,
            tr("Пайплайн"),
            tr("Обучение"),
            tr("Настройки, проверка под железо и запуск на CPU"),
        );

        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Своя команда")));
            ui.label(self.theme.label(
                tr("Вставь команду main.py — флаги заполнят настройки ниже и запустят проверку."),
            ));
            ui.add_space(4.0);
            egui::Frame::none()
                .fill(p.surface_container_highest)
                .rounding(egui::Rounding::same(8.0))
                .inner_margin(egui::Margin::symmetric(12.0, 8.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(
                        egui::TextEdit::multiline(&mut self.cmd_input)
                            .frame(false)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text(
                                "python main.py --model models/gemma_base --epochs 2 --packing",
                            ),
                    );
                });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let can = !self.cmd_input.trim().is_empty();
                if theme::button(ui, &self.theme, tr("Применить"), ButtonKind::Filled, can).clicked() {
                    self.apply_training_command();
                }
                if theme::button(
                    ui,
                    &self.theme,
                    tr("Очистить"),
                    ButtonKind::Text,
                    !self.cmd_input.is_empty(),
                )
                .clicked()
                {
                    self.cmd_input.clear();
                    self.cmd_status.clear();
                }
                if !self.cmd_status.is_empty() {
                    ui.label(self.theme.label(&self.cmd_status));
                }
            });
        });
        ui.add_space(12.0);

        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Модель и данные")));
            text_row(ui, &self.theme, tr("Модель (папка с safetensors)"), &mut self.form.model, "models/gemma_base");
            text_row(ui, &self.theme, tr("Обучающий датасет (jsonl)"), &mut self.form.train_file, "database/train_11.jsonl");
            text_row(ui, &self.theme, tr("Валидация (не влияет на обучение)"), &mut self.form.val_file, tr("необязательно"));
            text_row(ui, &self.theme, tr("Куда сохранять"), &mut self.form.out, "output_model");
            text_row(ui, &self.theme, tr("Файл личности (подмешивание)"), &mut self.form.identity_file, tr("необязательно"));
        });

        ui.add_space(12.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Метод")));
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Цель")));
                if let Some(v) = theme::segmented(ui, &self.theme, &["sft", "orpo", "heretic"], &self.form.objective) {
                    self.form.objective = v;
                }
            });
            if self.form.objective == "heretic" {
                pair(ui, &self.theme, "Heretic: trials", &mut self.form.heretic_trials, "3", "Startup trials", &mut self.form.heretic_startup_trials, "1");
                combo_row(ui, &self.theme, tr("Heretic: квантование"), &mut self.form.heretic_quant, &["auto", "none", "bnb4"]);
                ui.label(self.theme.label(tr("Heretic меняет веса через ARA, без градиентного обучения. Обучающий датасет и SFT-поля ниже не используются. Нужна merged HF-модель, а не LoRA-чекпоинт.")));
                ui.add_space(4.0);
                let candle = ui.add(
                    egui::Label::new(
                        RichText::new(theme::icons::CANDLE)
                            .font(theme::icon_font(15.0))
                            .color(self.theme.pal.outline),
                    )
                    .sense(egui::Sense::click()),
                );
                if candle.on_hover_text(tr("Прощание")).clicked() {
                    self.heretic_memorial = true;
                }
            }
        });

        if self.form.objective != "heretic" {
        ui.add_space(12.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Параметры обучения")));
            pair(ui, &self.theme, tr("Эпохи"), &mut self.form.epochs, "1", "Learning rate", &mut self.form.lr, "2e-5");
            pair(ui, &self.theme, "Max grad norm", &mut self.form.max_grad_norm, "1.0", tr("Warmup (доля)"), &mut self.form.warmup_ratio, "0.05");
            pair(ui, &self.theme, tr("Контекст (токенов)"), &mut self.form.max_length, tr("авто"), tr("Сэмплов (пусто — все)"), &mut self.form.max_samples, tr("авто"));
            pair(ui, &self.theme, "Batch size", &mut self.form.batch_size, tr("авто"), "Grad accumulation", &mut self.form.grad_accum, tr("авто"));
            pair(ui, &self.theme, tr("Сохранять каждые N шагов"), &mut self.form.save_steps, "50", "LoRA r", &mut self.form.lora_r, "8");
            pair(ui, &self.theme, "LoRA alpha", &mut self.form.lora_alpha, "16", tr("LoRA+ (0 = выкл)"), &mut self.form.lora_plus_ratio, "0");
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Режим весов")));
                if let Some(v) = theme::segmented(ui, &self.theme, &["lora", "full"], &self.form.tune_mode) {
                    self.form.tune_mode = v;
                }
            });
        });

        ui.add_space(12.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.label(tr("ТОЧНОСТЬ, ПАМЯТЬ И ЖЕЛЕЗО")));
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Профиль нагрузки")));
                if let Some(v) = theme::segmented(ui, &self.theme, &["game", "work", "max", "turbo"], &self.form.preset) {
                    self.form.preset = v;
                }
            });
            ui.add_space(4.0);
            combo_row(ui, &self.theme, tr("Оптимизатор"), &mut self.form.optimizer, &["auto", "adamw", "adamw8bit", "adafactor", "sgd", "galore"]);
            combo_row(ui, &self.theme, tr("Точность весов (dtype)"), &mut self.form.dtype, &["auto", "bf16", "fp16", "fp32"]);
            combo_row(ui, &self.theme, "AMP dtype", &mut self.form.amp_dtype, &["auto", "bf16", "fp16"]);
            combo_row(ui, &self.theme, tr("4-битные веса (QLoRA)"), &mut self.form.quant4, &["auto", "on", "off"]);
            ui.checkbox(&mut self.form.moe_lazy, tr("MoE: потоковые эксперты с SSD (эксперимент, только LoRA)"));
            if self.form.moe_lazy {
                ui.label(self.theme.label(tr("Эксперты читаются с SSD на каждом шаге: очень медленно и сильно грузит диск. Работает только с LoRA.")));
            }
            ui.checkbox(&mut self.form.cpuandgpu, tr("CPU+GPU: часть слоёв на GPU, часть на CPU (эксперимент)"));
            if self.form.cpuandgpu {
                ui.label(self.theme.label(tr("Нужна CUDA-сборка PyTorch. Медленнее чистой GPU, но быстрее CPU, если модель не влезает в VRAM. Только LoRA, без compile и MoE-стриминга.")));
            }
            ui.checkbox(&mut self.form.amp, tr("AMP — смешанная точность"));
            ui.checkbox(&mut self.form.grad_checkpointing, tr("Gradient checkpointing (меньше RAM, медленнее)"));
            pair(ui, &self.theme, tr("LISA: слоёв (0 = все)"), &mut self.form.lisa_layers, "0", tr("LISA: интервал"), &mut self.form.lisa_interval, "50");
        });

        ui.add_space(12.0);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(self.theme.section(tr("Данные и режимы")));
            ui.checkbox(&mut self.form.group_by_length, tr("Length grouping — сортировка по длине (меньше padding)"));
            ui.checkbox(&mut self.form.packing, tr("Packing — склейка диалогов в окно"));
            ui.checkbox(&mut self.form.kd, tr("Дистилляция KD — KL-лосс по top-k шансам учителя"));
            if self.form.kd {
                pair(ui, &self.theme, tr("Вес KD"), &mut self.form.kd_weight, "0.5", tr("Top-k учителя"), &mut self.form.kd_top_k, "8");
                ui.label(self.theme.label(tr("Нужен датасет с полем soft (train_distill.kd.jsonl.gz); packing отключится. Длинные ответы будут пропущены — подними контекст.")));
            }
            ui.checkbox(&mut self.form.cache, tr("Кэш токенизации"));
            pair(ui, &self.theme, tr("Репетиция: файл (anti-forget)"), &mut self.form.replay_file, tr("необязательно"), tr("Доля репетиции"), &mut self.form.replay_ratio, "0.2");
            pair(ui, &self.theme, tr("KL-якорь к базе (0 = выкл)"), &mut self.form.kl_anchor, "0", "ORPO beta", &mut self.form.orpo_beta, "0.1");
            if self.form.objective == "orpo" {
                text_row(ui, &self.theme, tr("Файл пар chosen/rejected"), &mut self.form.orpo_file, "database/orpo.jsonl");
            }
        });
        }

        ui.add_space(12.0);
        egui::CollapsingHeader::new(tr("Дополнительно (экспертные флаги)"))
            .id_salt("advanced")
            .show(ui, |ui| {
                self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    combo_row(ui, &self.theme, tr("Внимание (attn)"), &mut self.form.attn, &["auto", "sdpa", "fa2"]);
                    ui.checkbox(&mut self.form.liger, tr("Liger ядра (Linux+CUDA)"));
                    ui.checkbox(&mut self.form.compile, tr("torch.compile (нужен C++ компилятор)"));
                    text_row(ui, &self.theme, tr("Доп. аргументы main.py (через пробел)"), &mut self.form.extra, "--threads 8 ...");
                });
            });

        ui.add_space(12.0);
        self.ui_checks(ui);
    }

    fn ui_checks(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(self.theme.section(tr("Проверка под железо")));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let busy = matches!(self.check, CheckState::Running(_));
                    if theme::button(ui, &self.theme, tr("Перепроверить"), ButtonKind::Outlined, !busy).clicked() {
                        self.start_check();
                    }
                });
            });
            match &self.check {
                CheckState::Idle => {
                    ui.label(self.theme.label(tr("Нажми «Перепроверить», чтобы сверить настройки с железом.")));
                }
                CheckState::Running(_) => {
                    ui.label(self.theme.label(tr("Считаю план и проверяю настройки…")));
                }
                CheckState::Failed(e) => {
                    ui.label(RichText::new(crate::tf!("Проверка не удалась: {e}", "Check failed: {e}", "Error en la comprobación: {e}")).color(p.error));
                }
                CheckState::Done(r) => {
                    let hw = &r.hardware;
                    let gpu = if hw.cuda.unwrap_or(false) {
                        crate::tf!("{} / {:.1} ГБ VRAM", "{} / {:.1} GB VRAM", "{} / {:.1} GB VRAM",
                            hw.gpu.clone().unwrap_or_default(),
                            hw.vram_gb.unwrap_or(0.0)
                        )
                    } else {
                        tr("CPU (без CUDA)").to_string()
                    };
                    ui.label(self.theme.label(crate::tf!("CPU {} | RAM {:.1}/{:.1} ГБ | {} | диск {:.0} ГБ | torch {}", "CPU {} | RAM {:.1}/{:.1} GB | {} | disk {:.0} GB | torch {}", "CPU {} | RAM {:.1}/{:.1} GB | {} | disco {:.0} GB | torch {}",
                        hw.cpu.unwrap_or(0),
                        hw.ram_avail_gb.unwrap_or(0.0),
                        hw.ram_total_gb.unwrap_or(0.0),
                        gpu,
                        hw.disk_free_gb.unwrap_or(0.0),
                        hw.torch.clone().unwrap_or_else(|| "?".into())
                    )))
                    .on_hover_text(format!("python: {}", hw.python.clone().unwrap_or_default()));
                    if let Some(strategy) = &r.plan.strategy {
                        ui.label(self.theme.label(crate::tf!("автоплан: {}, веса {:.1} ГБ, контекст {}, accum {}, оптимизатор {}", "auto plan: {}, weights {:.1} GB, context {}, accum {}, optimizer {}", "plan automático: {}, pesos {:.1} GB, contexto {}, acumulación {}, optimizador {}",
                            strategy,
                            r.plan.weights_gb.unwrap_or(0.0),
                            r.plan.max_length.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                            r.plan.grad_accum.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                            r.plan.optimizer.clone().unwrap_or_else(|| "—".into())
                        )));
                    }
                    ui.add_space(6.0);
                    ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        for c in r.sorted() {
                            let (mark, color) = match c.level.as_str() {
                                "error" => ("✕", p.error),
                                "warn" => ("!", warn_color()),
                                "ok" => ("✓", ok_color()),
                                _ => ("i", p.on_surface_variant),
                            };
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(mark).color(color).strong());
                                ui.label(
                                    RichText::new(format!("[{}] {}", c.field, c.message))
                                        .size(13.0)
                                        .color(color),
                                );
                            });
                        }
                    });
                }
            }
        });
    }

    fn ui_running(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        ui.set_max_width(860.0);
        let s = &self.stats;

        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let (label, color) = if self.quitting {
                    (tr("Останавливаю и сохраняю…"), p.error)
                } else if self.paused {
                    (tr("Пауза"), p.secondary)
                } else {
                    (tr("Обучение идёт"), p.primary)
                };
                ui.label(RichText::new(label).font(egui::FontId::new(15.0, theme::medium_family())).color(color));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let eta = s.eta().map(human_duration).unwrap_or_else(|| "—".into());
                    ui.label(self.theme.label(crate::tf!("осталось {eta}", "{eta} left", "{eta} restante")));
                });
            });
            ui.add_space(2.0);
            let total = s.total_steps.unwrap_or(0);
            let big = if total > 0 {
                crate::tf!("Шаг {} из {}", "Step {} of {}", "Paso {} de {}", s.step, total)
            } else {
                crate::tf!("Шаг {}", "Step {}", "Paso {}", s.step)
            };
            ui.label(RichText::new(big).font(egui::FontId::new(30.0, theme::medium_family())).color(p.on_surface));
            ui.add_space(6.0);
            theme::progress(ui, &self.theme, s.progress() as f32, 10.0);
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(self.theme.label(format!("{:.1}%", s.progress() * 100.0)));
                ui.label(self.theme.label(crate::tf!("эпоха {}", "epoch {}", "época {}",
                    s.epoch.map(|e| e.to_string()).unwrap_or_else(|| "—".into())
                )));
                ui.label(self.theme.label(crate::tf!("сохранений {}", "saves {}", "guardados {}", s.saves)));
            });
        });

        ui.add_space(12.0);
        let loss = s.loss.map(|v| format!("{v:.4}")).unwrap_or_else(|| "—".into());
        let lr = s.lr.map(|v| format!("{v:.2e}")).unwrap_or_else(|| "—".into());
        let ram = s.ram_mb.map(|v| format!("{v}")).unwrap_or_else(|| "—".into());
        let threads = s.threads.map(|v| v.to_string()).unwrap_or_else(|| "—".into());
        let profile = s.profile.clone().unwrap_or_else(|| self.form.preset.clone());
        let cards = [
            ("Loss", loss),
            ("LR", lr),
            (tr("RAM, МБ"), ram),
            (tr("Потоки"), threads),
            (tr("Профиль"), profile),
        ];
        ui.columns(5, |cols| {
            for (i, (label, value)) in cards.iter().enumerate() {
                cols[i].set_width(cols[i].available_width());
                self.theme
                    .card(p.surface_container_high, 20.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 10.0))
                    .show(&mut cols[i], |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(self.theme.label(*label));
                        ui.label(self.theme.value(value.clone()));
                    });
            }
        });

        ui.add_space(12.0);
        self.ui_log(ui, 260.0);
    }

    fn ui_done(&mut self, ui: &mut egui::Ui) {
        let p = self.theme.pal;
        ui.set_max_width(860.0);
        let code = self.exit_code.unwrap_or(-1);
        self.theme.card(p.surface_container_low, 20.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(if code == 0 { tr("Готово") } else { tr("Остановлено") })
                    .font(egui::FontId::new(26.0, theme::medium_family()))
                    .color(if code == 0 { p.primary } else { p.error }),
            );
            ui.add_space(4.0);
            let loss = self.stats.loss.map(|v| format!("{v:.4}")).unwrap_or_else(|| "—".into());
            ui.label(self.theme.label(crate::tf!("шагов {}, loss {}, сохранений {}", "steps {}, loss {}, saves {}", "pasos {}, pérdida {}, guardados {}",
                self.stats.step, loss, self.stats.saves
            )));
            ui.label(self.theme.label(crate::tf!("адаптеры: {}/final_model", "adapters: {}/final_model", "adaptadores: {}/final_model", self.form.out)));
        });
        ui.add_space(12.0);
        self.ui_log(ui, 280.0);
    }

    fn ui_log(&mut self, ui: &mut egui::Ui, height: f32) {
        let p = self.theme.pal;
        self.theme.card(p.surface_container_lowest, 16.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(self.theme.label(tr("Журнал")));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::button(ui, &self.theme, tr("Копировать"), ButtonKind::Text, true)
                        .clicked()
                    {
                        let text = self.log.iter().cloned().collect::<Vec<_>>().join("\n");
                        ui.output_mut(|o| o.copied_text = text);
                    }
                });
            });
            ScrollArea::vertical()
                .max_height(height)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let skip = self.log.len().saturating_sub(200);
                    for line in self.log.iter().skip(skip) {
                        ui.add(
                            egui::Label::new(
                                RichText::new(line)
                                    .monospace()
                                    .size(12.0)
                                    .color(p.on_surface_variant),
                            )
                            .selectable(true),
                        );
                    }
                });
        });
    }
}

/// M3 filled text field: тональный контейнер + скругление 16.
/// Круглый свотч «Свой цвет»: по клику открывает отдельное окно с палитрой.
fn color_seed_swatch(
    ui: &mut egui::Ui,
    theme: &Theme,
    seed: &mut [u8; 3],
    changed: &mut bool,
) {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0, 32.0), egui::Sense::click());
    let color = egui::Color32::from_rgb(seed[0], seed[1], seed[2]);
    if resp.hovered() {
        ui.painter()
            .circle_filled(rect.center(), 17.0, p.surface_container_highest);
    }
    ui.painter().circle_filled(rect.center(), 15.0, color);
    ui.painter().circle_stroke(
        rect.center(),
        15.0,
        egui::Stroke::new(1.0_f32, p.outline_variant),
    );
    let resp = resp.on_hover_text(tr("Свой цвет"));

    let state = egui::Id::new("lf_seed_picker_open");
    let mut open = ui
        .memory(|m| m.data.get_temp::<bool>(state).unwrap_or(false));
    if resp.clicked() {
        open = !open;
        ui.memory_mut(|m| m.data.insert_temp(state, open));
    }
    if !open {
        return;
    }
    let mut wopen = true;
    egui::Window::new(tr("Свой цвет"))
        .id(egui::Id::new("lf_seed_picker_window"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .open(&mut wopen)
        .show(ui.ctx(), |ui| {
            let mut rgb = egui::Color32::from_rgb(seed[0], seed[1], seed[2]);
            if egui::color_picker::color_picker_color32(
                ui,
                &mut rgb,
                egui::color_picker::Alpha::Opaque,
            ) {
                let next = [rgb.r(), rgb.g(), rgb.b()];
                if next != *seed {
                    *seed = next;
                    *changed = true;
                }
            }
        });
    if !wopen {
        ui.memory_mut(|m| m.data.insert_temp(state, false));
    }
}

/// M3 filled text field: тональная подложка surface_container_highest,
/// скруглённые верхние углы 8 и нижний индикатор, который становится
/// primary при фокусе.
fn text_field(ui: &mut egui::Ui, theme: &Theme, value: &mut String, hint: &str, width: Option<f32>) {
    let p = theme.pal;
    let w = width.unwrap_or(ui.available_width());
    let frame = egui::Frame::none()
        .fill(p.surface_container_highest)
        .rounding(egui::Rounding { nw: 8.0, ne: 8.0, sw: 0.0, se: 0.0 })
        .inner_margin(egui::Margin::symmetric(12.0, 6.0));
    let out = frame.show(ui, |ui| {
        ui.set_width((w - 24.0).max(24.0));
        ui.add(
            egui::TextEdit::singleline(value)
                .frame(false)
                .text_color(p.on_surface)
                .margin(egui::Margin::symmetric(0.0, 4.0))
                .hint_text(RichText::new(hint).color(p.on_surface_variant))
                .desired_width(f32::INFINITY),
        )
    });
    let rect = out.response.rect;
    let focused = out.inner.has_focus();
    ui.painter().line_segment(
        [rect.left_bottom(), rect.right_bottom()],
        egui::Stroke::new(
            if focused { 2.0_f32 } else { 1.0_f32 },
            if focused { p.primary } else { p.outline },
        ),
    );
}

fn text_row(ui: &mut egui::Ui, theme: &Theme, label: &str, value: &mut String, hint: &str) {
    ui.label(theme.label(label));
    text_field(ui, theme, value, hint, None);
    ui.add_space(6.0);
}

fn pair(
    ui: &mut egui::Ui,
    theme: &Theme,
    l1: &str,
    v1: &mut String,
    h1: &str,
    l2: &str,
    v2: &mut String,
    h2: &str,
) {
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 16.0) / 2.0;
        ui.vertical(|ui| {
            ui.set_width(width);
            text_row(ui, theme, l1, v1, h1);
        });
        ui.vertical(|ui| {
            ui.set_width(width);
            text_row(ui, theme, l2, v2, h2);
        });
    });
}

/// M3 filled dropdown: тот же тональный контейнер, что и у text_field.
fn combo_row(ui: &mut egui::Ui, theme: &Theme, label: &str, value: &mut String, options: &[&str]) {
    ui.label(theme.label(label));
    let p = theme.pal;
    let resp = ui
        .scope(|ui| {
            let v = &mut ui.visuals_mut().widgets;
            v.inactive.weak_bg_fill = p.surface_container_highest;
            v.inactive.bg_fill = p.surface_container_highest;
            v.inactive.rounding = egui::Rounding {
                nw: 8.0,
                ne: 8.0,
                sw: 0.0,
                se: 0.0,
            };
            v.hovered.weak_bg_fill = p.surface_container_highest;
            v.hovered.rounding = egui::Rounding {
                nw: 8.0,
                ne: 8.0,
                sw: 0.0,
                se: 0.0,
            };
            egui::ComboBox::from_id_salt(label)
                .selected_text(RichText::new(value.clone()).color(p.on_surface))
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for opt in options {
                        ui.selectable_value(value, (*opt).to_string(), *opt);
                    }
                })
                .response
        })
        .inner;
    ui.painter().line_segment(
        [resp.rect.left_bottom(), resp.rect.right_bottom()],
        egui::Stroke::new(1.0_f32, p.outline),
    );
    ui.add_space(6.0);
}

pub fn run(base: Launch, autostart: bool, start_tab: &str, theme_name: Option<&str>) -> Result<(), String> {
    let st = crate::settings::load();
    crate::i18n::set_lang(&st.lang);
    // Material You: seed по умолчанию — системный акцент.
    let seed = crate::settings::resolve_seed(&st.seed);
    let (dark, oled, explicit) = match theme_name {
        Some("dark") => (true, false, true),
        Some("oled") => (true, true, true),
        Some("light") => (false, false, true),
        _ => (st.dark, st.dark && st.oled, false),
    };
    let mut st = st;
    if explicit {
        st.dark = dark;
        st.oled = dark && oled;
        crate::settings::save(&st);
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([900.0, 620.0])
            // Своя M3-шапка вместо нативной рамки Windows.
            .with_decorations(false)
            .with_title("Local Forge"),
        ..Default::default()
    };
    eframe::run_native(
        "Local Forge",
        options,
        Box::new(move |cc| {
            let mut app = GuiApp::new(cc, base);
    app.seed = seed;
    app.settings = st;
    app.chats = ChatStore::load();
    app.theme_dark = dark;
    app.set_theme_mode(dark, oled);
    app.apply_settings();
    if app.settings.welcome_done {
        app.restore_last_chat();
    }
            if !app.settings.welcome_done {
                app.welcome = Some(crate::onboarding::Onboarding::new(dark, oled));
                app.splash_alpha = 0.0;
                app.splash_fading = false;
                app.initializing = false;
            }
            app.start_setup_check(false);
            app.theme.apply(&cc.egui_ctx);
            app.tab = match start_tab {
                "train" => Tab::Train,
                "download" => Tab::Download,
                "docs" | "guides" | "instructions" => Tab::Docs,
                "settings" => Tab::Settings,
                _ => Tab::Chat,
            };
            if start_tab == "agent" {
                app.chat.agent = true;
            }
            if app.tab == Tab::Train {
                app.start_check();
            }
            if autostart {
                app.tab = Tab::Train;
                app.start_clicked();
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| crate::tf!("не удалось открыть окно: {e}", "failed to open the window: {e}", "no se pudo abrir la ventana: {e}"))
}

#[cfg(test)]
mod command_tests {
    use super::command_flags;

    #[test]
    fn parses_training_flags() {
        let flags = command_flags(
            "python main.py --model models/gemma_base --epochs 2 --packing \
             --lr=0.0003 --data \"database/train 1.jsonl\" --no_amp --kd \
             --kd_weight 0.7 --kd_top_k 12 --unknown value",
        );
        let get = |k: &str| {
            flags
                .iter()
                .find(|(key, _)| key == k)
                .cloned()
                .unwrap_or_else(|| panic!("{}", crate::tf!("нет флага {k}", "no flag {k}", "no existe la opción {k}")))
        };
        assert_eq!(get("model").1.as_deref(), Some("models/gemma_base"));
        assert_eq!(get("epochs").1.as_deref(), Some("2"));
        assert_eq!(get("lr").1.as_deref(), Some("0.0003"));
        assert_eq!(get("data").1.as_deref(), Some("database/train 1.jsonl"));
        assert_eq!(get("packing").1, None);
        assert_eq!(get("no_amp").1, None);
        assert_eq!(get("kd").1, None);
        assert_eq!(get("kd_weight").1.as_deref(), Some("0.7"));
        assert_eq!(get("kd_top_k").1.as_deref(), Some("12"));
        assert_eq!(get("unknown").1.as_deref(), Some("value"));
    }
}
