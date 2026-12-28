//! Дневная активность Local Forge: минуты обучения (CPU / GPU / mixed) и
//! токены по моделям.
//!
//! Данные пишет Python (`python/activity.py`) в
//! `%APPDATA%\LocalForge\activity.jsonl` — append-only JSON Lines.  Здесь файл
//! только читается: GUI строит из событий карту за последние 12 месяцев и
//! рисует её на пустом экране нового чата.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration as StdDuration, Instant, SystemTime};

use chrono::{DateTime, Datelike, Duration as ChronoDuration, Local, Months, NaiveDate, Utc};
use eframe::egui::{self, Align2, Color32, FontId, Label, RichText, Rounding, Sense, Stroke, Vec2};
use serde::Deserialize;

use crate::theme::{self, lerp_color, Palette, Theme};

#[derive(Clone, Default)]
pub struct DayStat {
    pub cpu_sec: f64,
    pub gpu_sec: f64,
    pub mixed_sec: f64,
    pub tokens: BTreeMap<String, u64>,
}

impl DayStat {
    fn train_total(&self) -> f64 {
        self.cpu_sec + self.gpu_sec + self.mixed_sec
    }

    fn tokens_total(&self) -> u64 {
        self.tokens.values().copied().sum()
    }

    /// Общая «активность» дня для цвета клетки.  Минуты обучения и токены
    /// складываются в условные единицы; точные числа — в подсказке/подписи.
    fn score(&self) -> f64 {
        self.train_total() / 60.0 + self.tokens_total() as f64 / 1000.0
    }
}

pub struct Activity {
    days: BTreeMap<NaiveDate, DayStat>,
    selected: Option<NaiveDate>,
    last_check: Option<Instant>,
    mtime: Option<SystemTime>,
}

impl Default for Activity {
    fn default() -> Self {
        Self {
            days: BTreeMap::new(),
            selected: None,
            last_check: None,
            mtime: None,
        }
    }
}

impl Activity {
    pub fn new() -> Self {
        let mut a = Self::default();
        a.refresh();
        a
    }

    /// Перечитать файл, если он изменился (но не чаще раза в 1.5 с).
    fn refresh(&mut self) {
        let now = Instant::now();
        if let Some(t) = self.last_check {
            if now.duration_since(t) < StdDuration::from_millis(1500) {
                return;
            }
        }
        self.last_check = Some(now);
        let Some(path) = log_path() else { return };
        let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if mtime != self.mtime {
            self.mtime = mtime;
            self.days = parse_file(&path);
        }
    }

    /// Карточка «Активность за 12 месяцев» для пустого экрана чата.
    pub fn ui(&mut self, ui: &mut egui::Ui, theme: &Theme) {
        self.refresh();
        let p = theme.pal;
        let today = Local::now().date_naive();
        let range_start = today
            .checked_sub_months(Months::new(12))
            .unwrap_or_else(|| today - ChronoDuration::days(365));

        // Клетки выравниваем по понедельникам, как в GitHub-контрибуции.
        let week_start =
            range_start - ChronoDuration::days(range_start.weekday().num_days_from_monday() as i64);
        let weeks = ((today - week_start).num_days() / 7 + 1) as usize;

        // Год — это 53–54 колонки. Клетки чуть меньше, чтобы карточка
        // оставалась компактной и помещалась рядом с приветствием.
        let cell = 9.0_f32;
        let gap = 2.0_f32;
        let label_w = 24.0_f32;
        let month_h = 14.0_f32;
        let grid_w = weeks as f32 * (cell + gap) - gap;
        let grid_h = 7.0 * (cell + gap) - gap;
        let total_w = label_w + grid_w + 2.0;

        // Заранее собираем дни сетки и максимум активности для цвета.
        let mut cells: Vec<(NaiveDate, Option<DayStat>, i32, i32)> = Vec::with_capacity(weeks * 7);
        let mut max_score = 0.0_f64;
        for col in 0..weeks {
            for row in 0..7 {
                let date = week_start + ChronoDuration::days((col as i64) * 7 + row as i64);
                if date < range_start || date > today {
                    continue;
                }
                let stat = self.days.get(&date).cloned();
                if let Some(s) = &stat {
                    max_score = max_score.max(s.score());
                }
                cells.push((date, stat, col as i32, row as i32));
            }
        }

        egui::Frame::none()
            .fill(p.surface_container_low)
            .rounding(Rounding::same(20.0))
            .inner_margin(egui::Margin::symmetric(14.0, 12.0))
            .show(ui, |ui| {
                // Внутри горизонтального родителя карточка должна оставаться
                // вертикальной: заголовок -> сетка -> подписи дня.
                ui.vertical(|ui| {
                    ui.set_width(total_w);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(crate::tf!("Активность", "Activity", "Actividad"))
                                .font(theme::title_font(14.0))
                                .color(p.on_surface),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(crate::tf!("за 12 месяцев", "last 12 months", "últimos 12 meses"))
                                .size(11.0)
                                .color(p.on_surface_variant),
                        );
                    });
                    ui.add_space(4.0);

                    let (rect, _) = ui.allocate_exact_size(
                        Vec2::new(total_w, month_h + grid_h),
                        Sense::hover(),
                    );
                    let painter = ui.painter_at(rect);
                    let origin = rect.min;
                    let grid_origin = egui::pos2(origin.x + label_w, origin.y + month_h);

                    // Месяцы над колонками. Стартовый неполный месяц подписываем
                    // только если в нём ещё есть хотя бы неделя — иначе его
                    // подпись наезжает на следующий месяц.
                    let first_col = ((range_start - week_start).num_days() / 7) as usize;
                    let mut labels: Vec<(usize, u32)> = Vec::new();
                    if days_left_in_month(range_start) >= 7 {
                        labels.push((first_col, range_start.month()));
                    }
                    for col in 0..weeks {
                        for row in 0..7 {
                            let date =
                                week_start + ChronoDuration::days((col as i64) * 7 + row as i64);
                            if date < range_start || date > today {
                                continue;
                            }
                            if date.day() == 1
                                && labels.last().map(|(_, m)| *m) != Some(date.month())
                            {
                                labels.push((col, date.month()));
                            }
                        }
                    }
                    labels.sort_by_key(|(col, _)| *col);
                    let mut shown: Vec<(usize, u32)> = Vec::new();
                    for label in labels {
                        if shown
                            .last()
                            .map(|(col, _)| label.0.saturating_sub(*col) < 2)
                            .unwrap_or(false)
                        {
                            shown.pop();
                        }
                        shown.push(label);
                    }
                    for (col, month) in shown {
                        painter.text(
                            egui::pos2(
                                grid_origin.x + col as f32 * (cell + gap),
                                origin.y,
                            ),
                            Align2::LEFT_TOP,
                            month_short(month),
                            FontId::proportional(10.0),
                            p.on_surface_variant,
                        );
                    }

                    // Дни недели слева (пн / ср / пт).
                    for row in [0usize, 2, 4] {
                        painter.text(
                            egui::pos2(
                                grid_origin.x - 5.0,
                                grid_origin.y + row as f32 * (cell + gap) + cell * 0.5,
                            ),
                            Align2::RIGHT_CENTER,
                            weekday_short(row as u32),
                            FontId::proportional(9.0),
                            p.on_surface_variant,
                        );
                    }

                    let selected_before = self.selected;
                    let mut hovered = None;
                    let mut clicked = None;

                    for (date, stat, col, row) in &cells {
                        let pos = grid_origin
                            + Vec2::new(*col as f32 * (cell + gap), *row as f32 * (cell + gap));
                        let cell_rect = egui::Rect::from_min_size(pos, Vec2::splat(cell));
                        let level = activity_level(stat.as_ref(), max_score);
                        painter.rect_filled(
                            cell_rect,
                            Rounding::same(3.0),
                            level_color(level, &p),
                        );

                        let resp = ui.interact(
                            cell_rect,
                            ui.make_persistent_id(("activity-day", *date)),
                            Sense::click(),
                        );
                        let is_hovered = resp.hovered();
                        if is_hovered {
                            hovered = Some(*date);
                        }
                        if resp.clicked() {
                            clicked = Some(*date);
                        }
                        if is_hovered || selected_before == Some(*date) {
                            painter.rect_stroke(
                                cell_rect,
                                Rounding::same(3.0),
                                Stroke::new(1.0_f32, p.on_surface),
                            );
                        }
                        if is_hovered {
                            resp.on_hover_text(day_text(*date, stat.as_ref()));
                        }
                    }

                    if let Some(day) = clicked {
                        self.selected = Some(day);
                    }

                    let detail_day = hovered.or(self.selected).unwrap_or(today);
                    let detail_stat = self.days.get(&detail_day);

                    ui.add_space(4.0);
                    ui.add(
                        Label::new(
                            RichText::new(format!(
                                "{} · {}",
                                detail_day.format("%d.%m.%Y"),
                                training_text(detail_stat)
                            ))
                            .size(11.0)
                            .color(p.on_surface_variant),
                        )
                        .wrap(),
                    );
                    ui.add(
                        Label::new(
                            RichText::new(tokens_text(detail_stat))
                                .size(11.0)
                                .color(p.on_surface_variant),
                        )
                        .wrap(),
                    );
                });
            });

        // Раз в 2 секунды обновляем карту, пока открыт пустой экран чата.
        ui.ctx()
            .request_repaint_after(StdDuration::from_secs(2));
    }
}

#[derive(Deserialize)]
struct Event {
    ts: f64,
    kind: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    tokens: u64,
    #[serde(default)]
    device: String,
    #[serde(default)]
    seconds: f64,
}

pub fn data_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("APPDATA") {
        if !v.trim().is_empty() {
            return Some(PathBuf::from(v).join("LocalForge"));
        }
    }
    if let Ok(v) = std::env::var("XDG_CONFIG_HOME") {
        if !v.trim().is_empty() {
            return Some(PathBuf::from(v).join("LocalForge"));
        }
    }
    if let Ok(v) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        if !v.trim().is_empty() {
            return Some(PathBuf::from(v).join(".config").join("LocalForge"));
        }
    }
    None
}

fn log_path() -> Option<PathBuf> {
    Some(data_dir()?.join("activity.jsonl"))
}

fn parse_file(path: &std::path::Path) -> BTreeMap<NaiveDate, DayStat> {
    match fs::read_to_string(path) {
        Ok(text) => parse_text(&text),
        Err(_) => BTreeMap::new(),
    }
}

fn parse_text(text: &str) -> BTreeMap<NaiveDate, DayStat> {
    let mut days: BTreeMap<NaiveDate, DayStat> = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Event>(line) else {
            continue;
        };
        let Some(date) = local_date(ev.ts) else { continue };
        let stat = days.entry(date).or_default();
        match ev.kind.as_str() {
            "tokens" if ev.tokens > 0 => {
                *stat.tokens.entry(ev.model).or_insert(0) += ev.tokens;
            }
            "training" if ev.seconds > 0.0 => match ev.device.as_str() {
                "gpu" => stat.gpu_sec += ev.seconds,
                "mixed" => stat.mixed_sec += ev.seconds,
                _ => stat.cpu_sec += ev.seconds,
            },
            _ => {}
        }
    }
    days
}

fn local_date(ts: f64) -> Option<NaiveDate> {
    if !ts.is_finite() {
        return None;
    }
    let secs = ts.floor() as i64;
    let nanos = ((ts - ts.floor()).max(0.0) * 1_000_000_000.0) as u32;
    let dt = DateTime::<Utc>::from_timestamp(secs, nanos.min(999_999_999))?;
    Some(dt.with_timezone(&Local).date_naive())
}

/// Сколько дней месяца (включая сам день) осталось от `date`.
fn days_left_in_month(date: NaiveDate) -> i64 {
    let next = if date.month() == 12 {
        NaiveDate::from_ymd_opt(date.year() + 1, 1, 1)
    } else {
        NaiveDate::from_ymd_opt(date.year(), date.month() + 1, 1)
    };
    next.map(|d| (d - date).num_days()).unwrap_or(0)
}

fn activity_level(stat: Option<&DayStat>, max_score: f64) -> usize {
    let Some(stat) = stat else { return 0 };
    let score = stat.score();
    if score <= 0.0 || max_score <= 0.0 {
        return 0;
    }
    ((score / max_score * 4.0).ceil() as usize).clamp(1, 4)
}

fn level_color(level: usize, p: &Palette) -> Color32 {
    let base = p.surface_container_high;
    match level {
        0 => base,
        1 => lerp_color(base, p.primary, 0.25),
        2 => lerp_color(base, p.primary, 0.45),
        3 => lerp_color(base, p.primary, 0.68),
        _ => p.primary,
    }
}

fn training_text(stat: Option<&DayStat>) -> String {
    let Some(stat) = stat else {
        return crate::tf!("Обучение: —", "Training: —", "Entrenamiento: —").to_string();
    };
    let total = stat.train_total();
    if total <= 0.0 {
        return crate::tf!("Обучение: —", "Training: —", "Entrenamiento: —").to_string();
    }
    // CPU и GPU показываем всегда, даже нулями: так видно, где именно шло
    // обучение в этот день.
    let mut parts = vec![
        format!("CPU {}", fmt_minutes(stat.cpu_sec)),
        format!("GPU {}", fmt_minutes(stat.gpu_sec)),
    ];
    if stat.mixed_sec > 0.0 {
        parts.push(format!("CPU+GPU {}", fmt_minutes(stat.mixed_sec)));
    }
    crate::tf!(
        "Обучение: {} мин ({})",
        "Training: {} min ({})", "Entrenamiento: {} min ({})",
        fmt_minutes(total),
        parts.join(" · ")
    )
}

fn tokens_text(stat: Option<&DayStat>) -> String {
    let Some(stat) = stat else {
        return crate::tf!("Токены: —", "Tokens: —", "Tokens: —").to_string();
    };
    let total = stat.tokens_total();
    if total == 0 {
        return crate::tf!("Токены: —", "Tokens: —", "Tokens: —").to_string();
    }
    let mut out = crate::tf!("Токены: {}", "Tokens: {}", "Tokens: {}", fmt_count(total));
    let mut items: Vec<(&String, u64)> = stat
        .tokens
        .iter()
        .filter(|(_, n)| **n > 0)
        .map(|(model, n)| (model, *n))
        .collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    if !items.is_empty() {
        let models: Vec<String> = items
            .into_iter()
            .map(|(model, n)| format!("{model} — {}", fmt_count(n)))
            .collect();
        out.push_str(" · ");
        out.push_str(&models.join(" · "));
    }
    out
}

fn day_text(date: NaiveDate, stat: Option<&DayStat>) -> String {
    format!(
        "{}\n{}\n{}",
        date.format("%d.%m.%Y"),
        training_text(stat),
        tokens_text(stat)
    )
}

fn month_short(month: u32) -> &'static str {
    const RU: [&str; 12] = [
        "янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек",
    ];
    const EN: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const ES: [&str; 12] = [
        "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic",
    ];
    let arr = match crate::i18n::lang() {
        "en" => &EN,
        "es" => &ES,
        _ => &RU,
    };
    arr[(month as usize).saturating_sub(1).min(11)]
}

fn weekday_short(mon0: u32) -> &'static str {
    const RU: [&str; 7] = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"];
    const EN: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const ES: [&str; 7] = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"];
    let arr = match crate::i18n::lang() {
        "en" => &EN,
        "es" => &ES,
        _ => &RU,
    };
    arr[(mon0 as usize).min(6)]
}

fn fmt_minutes(secs: f64) -> String {
    let minutes = (secs / 60.0).max(0.0);
    if minutes == 0.0 {
        "0".to_string()
    } else if minutes < 10.0 {
        format!("{minutes:.1}")
    } else {
        format!("{minutes:.0}")
    }
}

fn fmt_count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_token_and_training_events() {
        let now = Local::now().timestamp() as f64;
        let text = format!(
            "{{\"ts\":{now},\"kind\":\"tokens\",\"model\":\"Forge-1\",\"tokens\":100}}\n\
             {{\"ts\":{now},\"kind\":\"tokens\",\"model\":\"Forge-1\",\"tokens\":50}}\n\
             {{\"ts\":{now},\"kind\":\"tokens\",\"model\":\"Dory2\",\"tokens\":25}}\n\
             {{\"ts\":{now},\"kind\":\"training\",\"device\":\"gpu\",\"seconds\":60}}\n\
             {{\"ts\":{now},\"kind\":\"training\",\"device\":\"cpu\",\"seconds\":30}}\n"
        );
        let days = parse_text(&text);
        let today = Local::now().date_naive();
        let stat = days.get(&today).expect("today present");
        assert_eq!(stat.tokens_total(), 175);
        assert_eq!(stat.gpu_sec, 60.0);
        assert_eq!(stat.cpu_sec, 30.0);
        assert_eq!(stat.tokens.get("Forge-1").copied(), Some(150));
    }

    #[test]
    fn formats_numbers_and_minutes() {
        assert_eq!(fmt_count(999), "999");
        assert_eq!(fmt_count(1_234_567), "1 234 567");
        assert_eq!(fmt_minutes(30.0), "0.5");
        assert_eq!(fmt_minutes(600.0), "10");
    }
}
