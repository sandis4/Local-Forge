//! Первый запуск: короткое интро с глазами и четыре шага настройки.
//!
//! Тексты онбординга намеренно английские: язык интерфейса ещё не подтверждён.
//! После завершения выбранный язык/тема/папки применяются к приложению.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align2, Color32, FontId, RichText, Rounding, Sense, Stroke, Vec2,
};

use crate::model_sources;
use crate::theme::{self, ButtonKind, Theme};

const SETUP_WIDTH: f32 = 700.0;
const INTRO_OPEN_END: f32 = 0.8;
const INTRO_LOOK_END: f32 = 2.0;
const INTRO_MERGE_END: f32 = 2.9;
const INTRO_PILL_END: f32 = 3.6;
const INTRO_VERSION_END: f32 = 4.1;
const INTRO_TOTAL: f32 = 4.1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Intro,
    Language,
    Focus,
    Appearance,
    Folders,
}

pub struct FolderChoice {
    pub app: String,
    pub path: PathBuf,
    pub count: usize,
    pub selected: bool,
}

pub struct Onboarding {
    step: Step,
    intro_start: Instant,
    lang: String,
    detected: &'static str,
    profile: String,
    dark: bool,
    oled: bool,
    folders: Vec<FolderChoice>,
    folders_scanned: bool,
}

pub enum Action {
    None,
    Theme { dark: bool, oled: bool },
    Finish {
        lang: String,
        dark: bool,
        oled: bool,
        extra_dirs: Vec<String>,
        profile: String,
    },
}

impl Onboarding {
    pub fn new(dark: bool, oled: bool) -> Self {
        let detected = system_language();
        Self {
            step: Step::Intro,
            intro_start: Instant::now(),
            lang: detected.to_string(),
            detected,
            profile: "chat".to_string(),
            dark,
            oled,
            folders: Vec::new(),
            folders_scanned: false,
        }
    }

    fn ensure_folders(&mut self) {
        if self.folders_scanned {
            return;
        }
        self.folders_scanned = true;
        self.folders = model_sources::detect_sources()
            .into_iter()
            .map(|s| FolderChoice {
                app: s.app.to_string(),
                path: s.path,
                count: s.count,
                selected: s.count > 0,
            })
            .collect();
    }

    fn finish_action(&self) -> Action {
        Action::Finish {
            lang: self.lang.clone(),
            dark: self.dark,
            oled: self.oled,
            extra_dirs: self
                .folders
                .iter()
                .filter(|f| f.selected)
                .map(|f| f.path.to_string_lossy().to_string())
                .collect(),
            profile: self.profile.clone(),
        }
    }

    pub fn draw(&mut self, ui: &mut egui::Ui, theme: &Theme) -> Action {
        match self.step {
            Step::Intro => self.draw_intro(ui, theme),
            _ => self.draw_setup(ui, theme),
        }
    }

    fn draw_intro(&mut self, ui: &mut egui::Ui, theme: &Theme) -> Action {
        let t = self.intro_start.elapsed().as_secs_f32();
        let mut go_next = false;

        ui.horizontal(|ui| {
            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::button(ui, theme, "Skip", ButtonKind::Text, true).clicked() {
                    go_next = true;
                }
            });
        });

        let remaining = ui.available_height();
        let top = ((remaining - 300.0) * 0.42).clamp(8.0, 150.0);
        ui.add_space(top);
        ui.vertical_centered(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(560.0, 240.0), Sense::hover());
            paint_intro(ui.painter(), rect, theme, t);
            if t >= INTRO_TOTAL {
                ui.add_space(6.0);
                if theme::button(ui, theme, "Continue", ButtonKind::Filled, true).clicked() {
                    go_next = true;
                }
            }
        });

        if t < INTRO_TOTAL {
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
        if go_next {
            self.step = Step::Language;
        }
        Action::None
    }

    fn draw_setup(&mut self, ui: &mut egui::Ui, theme: &Theme) -> Action {
        let p = theme.pal;
        if self.step == Step::Folders {
            self.ensure_folders();
        }
        let has_folders = !self.folders.is_empty();
        let any_selected = self.folders.iter().any(|f| f.selected);

        let detected_name = match self.detected {
            "ru" => "Russian",
            "es" => "Spanish",
            _ => "English",
        };
        let (title, subtitle) = match self.step {
            Step::Language => (
                "Language",
                format!(
                    "We detected {detected_name} from your system. Choose the interface language."
                ),
            ),
            Step::Focus => (
                "What do you enjoy?",
                "We will set up Local Forge for that. You can change this later in Settings."
                    .to_string(),
            ),
            Step::Appearance => (
                "Appearance",
                "Choose how Local Forge looks. OLED uses true black to save power on OLED displays."
                    .to_string(),
            ),
            Step::Folders => (
                if has_folders {
                    "Model folders"
                } else {
                    "Model app required"
                },
                if has_folders {
                    "Local Forge uses models from Ollama and LM Studio. Choose at least one app folder; the files stay where they are. You can change this later in Settings."
                } else {
                    "Local Forge uses models from Ollama or LM Studio. Install one, download a model, then press Check again."
                }
                .to_string(),
            ),
            Step::Intro => ("", String::new()),
        };
        let next_label = match self.step {
            Step::Folders if !has_folders => "Check again",
            Step::Folders => "Finish",
            _ => "Continue",
        };
        let primary_enabled = !(matches!(self.step, Step::Folders) && has_folders && !any_selected);
        let show_back = !matches!(self.step, Step::Intro);
        let mut back = false;
        let mut next = false;
        let mut theme_click: Option<(bool, bool)> = None;

        // Карточка примерно одной высоты на всех шагах, поэтому центрируем
        // её по вертикали, а не прижимаем к заголовку.
        let expected_h = match self.step {
            Step::Language => 460.0,
            Step::Focus => 430.0,
            Step::Folders => 430.0,
            _ => 390.0,
        };
        ui.add_space(((ui.available_height() - expected_h) * 0.5).clamp(8.0, 240.0));
        let total_w = ui.available_width();
        let card_w = (total_w - 40.0).clamp(340.0, SETUP_WIDTH);
        let inner_w = (card_w - 64.0).max(260.0);
        let pad = ((total_w - card_w) * 0.5).max(0.0);

        ui.horizontal(|ui| {
            ui.add_space(pad);
            ui.vertical(|ui| {
                ui.set_width(card_w);
                egui::Frame::none()
                    .fill(p.surface_container_low)
                    .rounding(Rounding::same(28.0))
                    .inner_margin(egui::Margin::symmetric(32.0, 28.0))
                    .show(ui, |ui| {
                    ui.set_width(inner_w);
                    ui.label(theme.overline("SETUP"));
                    ui.add_space(2.0);
                    ui.label(theme.display(title, 32.0));
                    ui.add_space(6.0);
                    ui.label(theme.label(subtitle.as_str()));
                    ui.add_space(18.0);

                    match self.step {
                        Step::Language => {
                            let en_selected = self.lang == "en";
                            if language_choice(
                                ui,
                                theme,
                                "English",
                                "English interface",
                                en_selected,
                            ) {
                                self.lang = "en".into();
                            }
                            ui.add_space(10.0);
                            if language_choice(
                                ui,
                                theme,
                                "Russian",
                                "Russian interface",
                                self.lang == "ru",
                            ) {
                                self.lang = "ru".into();
                            }
                            ui.add_space(10.0);
                            if language_choice(
                                ui,
                                theme,
                                "Spanish",
                                "Spanish interface",
                                self.lang == "es",
                            ) {
                                self.lang = "es".into();
                            }
                        }
                        Step::Focus => {
                            if language_choice(
                                ui,
                                theme,
                                "Chatting with AI",
                                "Chat, models and the hub",
                                self.profile == "chat",
                            ) {
                                self.profile = "chat".into();
                            }
                            ui.add_space(10.0);
                            if language_choice(
                                ui,
                                theme,
                                "Experimenting",
                                "Agent, reasoning and web search",
                                self.profile == "experiment",
                            ) {
                                self.profile = "experiment".into();
                            }
                            ui.add_space(10.0);
                            if language_choice(
                                ui,
                                theme,
                                "Training",
                                "Fine-tuning and maximum load",
                                self.profile == "train",
                            ) {
                                self.profile = "train".into();
                            }
                        }
                        Step::Appearance => {
                            let gap = 12.0;
                            ui.spacing_mut().item_spacing.x = gap;
                            ui.horizontal(|ui| {
                                let w = ((ui.available_width() - gap * 2.0) / 3.0).max(80.0);
                                if theme_choice(
                                    ui,
                                    theme,
                                    w,
                                    "Light",
                                    "Bright surfaces",
                                    Color32::from_rgb(246, 248, 244),
                                    !self.dark && !self.oled,
                                ) {
                                    self.dark = false;
                                    self.oled = false;
                                    theme_click = Some((false, false));
                                }
                                if theme_choice(
                                    ui,
                                    theme,
                                    w,
                                    "Dark",
                                    "Dim surfaces",
                                    Color32::from_rgb(24, 28, 25),
                                    self.dark && !self.oled,
                                ) {
                                    self.dark = true;
                                    self.oled = false;
                                    theme_click = Some((true, false));
                                }
                                if theme_choice(
                                    ui,
                                    theme,
                                    w,
                                    "OLED",
                                    "True black",
                                    Color32::BLACK,
                                    self.dark && self.oled,
                                ) {
                                    self.dark = true;
                                    self.oled = true;
                                    theme_click = Some((true, true));
                                }
                            });
                        }
                        Step::Folders => {
                            for folder in &mut self.folders {
                                egui::Frame::none()
                                    .fill(p.surface_container)
                                    .rounding(Rounding::same(16.0))
                                    .inner_margin(egui::Margin::symmetric(16.0, 12.0))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&folder.app)
                                                    .font(theme::title_font(16.0))
                                                    .color(p.on_surface),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    theme::switch(
                                                        ui,
                                                        theme,
                                                        &mut folder.selected,
                                                        "Use",
                                                    );
                                                },
                                            );
                                        });
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(folder.path.display().to_string())
                                                    .font(FontId::monospace(11.0))
                                                    .color(p.on_surface_variant),
                                            )
                                            .wrap(),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{} {} found",
                                                folder.count,
                                                if folder.count == 1 { "model" } else { "models" }
                                            ))
                                            .size(12.0)
                                            .color(p.on_surface_variant),
                                        );
                                    });
                                ui.add_space(8.0);
                            }
                            if !has_folders {
                                ui.label(
                                    RichText::new(
                                        "No model app found. Install Ollama or LM Studio and download at least one model, then press Check again.",
                                    )
                                    .size(12.5)
                                    .color(p.error),
                                );
                            } else if !any_selected {
                                ui.label(
                                    RichText::new("Select at least one app to continue.")
                                        .size(12.5)
                                        .color(p.error),
                                );
                            }
                        }
                        Step::Intro => {}
                    }

                    ui.add_space(20.0);
                    ui.horizontal(|ui| {
                        if show_back
                            && theme::button(ui, theme, "Back", ButtonKind::Text, true).clicked()
                        {
                            back = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if theme::button(
                                ui,
                                theme,
                                next_label,
                                ButtonKind::Filled,
                                primary_enabled,
                            )
                            .clicked()
                            {
                                next = true;
                            }
                        });
                    });
                    });
            });
        });

        if let Some((dark, oled)) = theme_click {
            return Action::Theme { dark, oled };
        }

        match self.step {
            Step::Language => {
                if back {
                    self.step = Step::Intro;
                } else if next {
                    self.step = Step::Focus;
                }
            }
            Step::Focus => {
                if back {
                    self.step = Step::Language;
                } else if next {
                    self.step = Step::Appearance;
                }
            }
            Step::Appearance => {
                if back {
                    self.step = Step::Focus;
                } else if next {
                    self.step = Step::Folders;
                }
            }
            Step::Folders => {
                if back {
                    self.step = Step::Appearance;
                } else if next {
                    if self.folders.is_empty() {
                        // Пользователь установил Ollama/LM Studio, пока окно
                        // было открыто: ищем папки заново.
                        self.folders_scanned = false;
                        self.ensure_folders();
                    } else if self.folders.iter().any(|f| f.selected) {
                        return self.finish_action();
                    }
                }
            }
            Step::Intro => {}
        }
        Action::None
    }
}

fn clamp01(t: f32) -> f32 {
    t.clamp(0.0, 1.0)
}

fn smooth(t: f32) -> f32 {
    let t = clamp01(t);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn with_alpha(c: Color32, alpha: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        c.r(),
        c.g(),
        c.b(),
        (255.0 * clamp01(alpha)).round() as u8,
    )
}

fn look_offset(t: f32) -> f32 {
    let ease = |a: f32, b: f32| smooth((t - a) / (b - a));
    if t < INTRO_OPEN_END {
        0.0
    } else if t < 1.15 {
        lerp(0.0, -1.0, ease(INTRO_OPEN_END, 1.15))
    } else if t < 1.55 {
        lerp(-1.0, 1.0, ease(1.15, 1.55))
    } else if t < INTRO_LOOK_END {
        lerp(1.0, 0.0, ease(1.55, INTRO_LOOK_END))
    } else {
        0.0
    }
}

fn paint_intro(painter: &egui::Painter, rect: egui::Rect, theme: &Theme, t: f32) {
    let p = theme.pal;
    let center = rect.center();
    let cy = center.y - 6.0;
    let open = smooth(t / INTRO_OPEN_END);
    let merge = smooth((t - INTRO_LOOK_END) / (INTRO_MERGE_END - INTRO_LOOK_END));
    let eye_w = 86.0;
    let eye_h = lerp(8.0, 96.0, open);
    let sep = 64.0 * (1.0 - merge);

    if t < INTRO_MERGE_END {
        for sign in [-1.0_f32, 1.0_f32] {
            let cx = center.x + sign * sep;
            let eye = egui::Rect::from_center_size(
                egui::pos2(cx, cy),
                Vec2::new(eye_w, eye_h),
            );
            painter.rect_filled(eye, Rounding::same(999.0), p.primary);
            let pupil_alpha = (1.0 - smooth((t - INTRO_LOOK_END) / 0.55)) * open;
            if pupil_alpha > 0.02 {
                let look = look_offset(t);
                let pw = 30.0 * open * (1.0 - merge);
                let ph = 30.0 * open * (1.0 - merge);
                if pw > 1.0 && ph > 1.0 {
                    let pupil = egui::Rect::from_center_size(
                        egui::pos2(cx + look * 20.0, cy + 2.0),
                        Vec2::new(pw, ph),
                    );
                    painter.rect_filled(
                        pupil,
                        Rounding::same(999.0),
                        with_alpha(p.on_primary, pupil_alpha),
                    );
                }
            }
        }
    } else {
        let pill = smooth((t - INTRO_MERGE_END) / (INTRO_PILL_END - INTRO_MERGE_END));
        let font = FontId::new(30.0, theme::medium_family());
        let measure = painter.layout_no_wrap("Local Forge".to_string(), font.clone(), p.on_primary);
        let final_w = (measure.size().x + 64.0).max(180.0);
        let w = lerp(eye_w, final_w, pill);
        let h = lerp(96.0, 64.0, pill);
        let pill_rect = egui::Rect::from_center_size(egui::pos2(center.x, cy), Vec2::new(w, h));
        painter.rect_filled(pill_rect, Rounding::same(999.0), p.primary);

        let text_alpha = smooth((t - 3.15) / 0.45);
        if text_alpha > 0.02 {
            let galley = painter.layout_no_wrap(
                "Local Forge".to_string(),
                font,
                with_alpha(p.on_primary, text_alpha),
            );
            let pos = pill_rect.center() - galley.size() * 0.5;
            painter.galley(pos, galley, p.on_primary);
        }
    }

    let version_alpha = smooth((t - INTRO_PILL_END) / (INTRO_VERSION_END - INTRO_PILL_END));
    if version_alpha > 0.02 {
        let font = FontId::new(16.0, theme::medium_family());
        let galley = painter.layout_no_wrap(
            display_version(),
            font,
            with_alpha(p.on_surface_variant, version_alpha),
        );
        let pos = egui::pos2(
            center.x - galley.size().x * 0.5,
            cy + 52.0 + 6.0 * (1.0 - version_alpha),
        );
        painter.galley(pos, galley, p.on_surface_variant);
    }
}

fn language_choice(
    ui: &mut egui::Ui,
    theme: &Theme,
    title: &str,
    subtitle: &str,
    selected: bool,
) -> bool {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), 64.0),
        Sense::click(),
    );
    let fill = if selected {
        p.secondary_container
    } else if resp.hovered() {
        p.surface_container_high
    } else {
        p.surface_container
    };
    let stroke = if selected {
        Stroke::new(1.5_f32, p.primary)
    } else {
        Stroke::new(1.0_f32, p.outline_variant)
    };
    ui.painter().rect(rect, Rounding::same(16.0), fill, stroke);
    let radio = egui::pos2(rect.left() + 28.0, rect.center().y);
    if selected {
        ui.painter().circle_filled(radio, 9.0, p.primary);
        ui.painter().circle_filled(radio, 4.0, p.on_primary);
    } else {
        ui.painter().circle_stroke(radio, 9.0, Stroke::new(1.5_f32, p.outline));
    }
    let title_color = if selected {
        p.on_secondary_container
    } else {
        p.on_surface
    };
    ui.painter().text(
        egui::pos2(rect.left() + 58.0, rect.center().y - 8.0),
        Align2::LEFT_CENTER,
        title,
        FontId::new(16.0, theme::medium_family()),
        title_color,
    );
    ui.painter().text(
        egui::pos2(rect.left() + 58.0, rect.center().y + 11.0),
        Align2::LEFT_CENTER,
        subtitle,
        FontId::new(12.0, theme::medium_family()),
        p.on_surface_variant,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

fn theme_choice(
    ui: &mut egui::Ui,
    theme: &Theme,
    width: f32,
    title: &str,
    subtitle: &str,
    preview_bg: Color32,
    selected: bool,
) -> bool {
    let p = theme.pal;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 132.0), Sense::click());
    let fill = if selected {
        p.secondary_container
    } else if resp.hovered() {
        p.surface_container_high
    } else {
        p.surface_container
    };
    let stroke = if selected {
        Stroke::new(1.5_f32, p.primary)
    } else {
        Stroke::new(1.0_f32, p.outline_variant)
    };
    ui.painter().rect(rect, Rounding::same(20.0), fill, stroke);
    let preview_center = egui::pos2(rect.center().x, rect.top() + 36.0);
    ui.painter().circle_filled(preview_center, 20.0, preview_bg);
    ui.painter().circle_stroke(
        preview_center,
        20.0,
        Stroke::new(1.0_f32, p.outline_variant),
    );
    ui.painter()
        .circle_filled(preview_center, 6.0, p.primary);
    ui.painter().text(
        egui::pos2(rect.center().x, rect.top() + 70.0),
        Align2::CENTER_TOP,
        title,
        FontId::new(15.0, theme::medium_family()),
        if selected {
            p.on_secondary_container
        } else {
            p.on_surface
        },
    );
    ui.painter().text(
        egui::pos2(rect.center().x, rect.top() + 93.0),
        Align2::CENTER_TOP,
        subtitle,
        FontId::new(11.0, theme::medium_family()),
        p.on_surface_variant,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

/// Версия для интро в человеческом виде: `0.3.0-beta.2` -> `0.3-Beta.2`.
fn display_version() -> String {
    let v = env!("CARGO_PKG_VERSION");
    if let Some((core, pre)) = v.split_once('-') {
        let core = core.strip_suffix(".0").unwrap_or(core);
        let pre = pre
            .strip_prefix("beta.")
            .map(|rest| format!("Beta.{rest}"))
            .unwrap_or_else(|| pre.to_string());
        format!("{core}-{pre}")
    } else {
        v.to_string()
    }
}

/// Язык ОС. Поддерживаемые языки приложения — русский и английский.
pub fn system_language() -> &'static str {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetUserDefaultUILanguage() -> u16;
        }
        let primary = unsafe { GetUserDefaultUILanguage() } & 0x03ff;
        match primary {
            0x0019 => "ru",
            0x000A => "es",
            _ => "en",
        }
    }
    #[cfg(not(windows))]
    {
        for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(value) = std::env::var(key) {
                let value = value.to_ascii_lowercase();
                if value.starts_with("ru") {
                    return "ru";
                }
                if value.starts_with("es") {
                    return "es";
                }
            }
        }
        "en"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finish_carries_profile_choice() {
        let mut o = Onboarding::new(false, false);
        assert_eq!(o.profile, "chat");
        o.lang = "es".into();
        o.profile = "train".into();
        match o.finish_action() {
            Action::Finish { lang, profile, dark, oled, extra_dirs } => {
                assert_eq!(lang, "es");
                assert_eq!(profile, "train");
                assert!(!dark);
                assert!(!oled);
                assert!(extra_dirs.is_empty());
            }
            _ => panic!("expected Finish"),
        }
    }
}
