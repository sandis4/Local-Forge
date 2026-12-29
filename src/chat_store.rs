//! Сохранённые диалоги. Лежат рядом с settings.json в chats.json.

use crate::chat::Msg;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Serialize, Deserialize)]
pub struct ChatSession {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub title: String,
    /// Путь рабочего пространства. Пусто — диалог попал в «Разгруппировано».
    #[serde(default)]
    pub workspace: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub created: u64,
    #[serde(default)]
    pub updated: u64,
    /// Закреплённый чат показывается в блоке «Закреплённые».
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub messages: Vec<Msg>,
}

#[derive(Default, Serialize, Deserialize)]
pub struct ChatStore {
    #[serde(default)]
    pub sessions: Vec<ChatSession>,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn path() -> Option<PathBuf> {
    Some(crate::settings::path()?.with_file_name("chats.json"))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:x}-{seq:x}")
}

fn parse(text: &str) -> ChatStore {
    serde_json::from_str(text.trim_start_matches('\u{feff}')).unwrap_or_default()
}

impl ChatStore {
    pub fn load() -> Self {
        let Some(p) = path() else {
            return Self::default();
        };
        let text = std::fs::read_to_string(p).unwrap_or_default();
        parse(&text)
    }

    pub fn save(&self) {
        let Some(p) = path() else {
            return;
        };
        if let Ok(text) = serde_json::to_string_pretty(self) {
            let tmp = p.with_extension("json.tmp");
            if std::fs::write(&tmp, &text).is_ok() {
                if std::fs::rename(&tmp, &p).is_err() {
                    let _ = std::fs::write(&p, text);
                }
            }
        }
    }

    pub fn find(&self, id: &str) -> Option<&ChatSession> {
        self.sessions.iter().find(|s| s.id == id)
    }

    /// Переключить закрепление; возвращает новое состояние.
    pub fn toggle_pin(&mut self, id: &str) -> Option<bool> {
        let session = self.sessions.iter_mut().find(|s| s.id == id)?;
        session.pinned = !session.pinned;
        Some(session.pinned)
    }

    /// Обновить текущий диалог. Возвращает (id, были ли изменения).
    /// В файл попадают только сообщения user/assistant.
    pub fn upsert(
        &mut self,
        id: Option<&str>,
        workspace: &str,
        model: &str,
        messages: &[Msg],
    ) -> (String, bool) {
        let stored = stored_messages(messages);
        if stored.is_empty() {
            return (id.unwrap_or_default().to_string(), false);
        }
        let title = title_from_messages(&stored);
        if let Some(id) = id {
            if let Some(session) = self.sessions.iter_mut().find(|s| s.id == id) {
                if session.messages == stored && session.title == title {
                    if session.model != model {
                        session.model = model.to_string();
                        return (session.id.clone(), true);
                    }
                    return (session.id.clone(), false);
                }
                session.messages = stored;
                session.title = title;
                session.model = model.to_string();
                session.updated = now_secs();
                return (session.id.clone(), true);
            }
        }
        let id = new_id();
        let now = now_secs();
        self.sessions.push(ChatSession {
            id: id.clone(),
            title,
            workspace: workspace.to_string(),
            model: model.to_string(),
            created: now,
            updated: now,
            pinned: false,
            messages: stored,
        });
        (id, true)
    }
}

/// Только пользовательские и финальные ответы; reasoning/агентские шаги не
/// раздувают историю и не уходят в контекст следующего запроса.
pub fn stored_messages(messages: &[Msg]) -> Vec<Msg> {
    messages
        .iter()
        .filter(|m| {
            (m.role == "user" || m.role == "assistant") && !m.content.trim().is_empty()
        })
        .cloned()
        .collect()
}

pub fn title_from_messages(messages: &[Msg]) -> String {
    for message in messages {
        if message.role != "user" {
            continue;
        }
        let text = message
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if text.is_empty() {
            continue;
        }
        if text.chars().count() <= 80 {
            return text;
        }
        return format!("{}…", text.chars().take(79).collect::<String>());
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Msg {
        Msg {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn title_is_first_user_message() {
        let messages = vec![
            msg("reasoning", "hidden"),
            msg("user", "  привет,\n  как дела?  "),
            msg("user", "второе"),
            msg("assistant", "ответ"),
        ];
        assert_eq!(title_from_messages(&messages), "привет, как дела?");
    }

    #[test]
    fn title_is_truncated() {
        let long = "x".repeat(120);
        let title = title_from_messages(&[msg("user", &long)]);
        assert!(title.ends_with('…'));
        assert_eq!(title.chars().count(), 80);
    }

    #[test]
    fn upsert_keeps_one_session_and_updates_answer() {
        let mut store = ChatStore::default();
        let question = vec![msg("user", "привет")];
        let (id, changed) = store.upsert(None, r"C:\work", "model.gguf", &question);
        assert!(changed);
        assert_eq!(store.sessions.len(), 1);
        assert_eq!(store.find(&id).unwrap().title, "привет");

        let (same_id, changed) = store.upsert(Some(&id), r"C:\work", "model.gguf", &question);
        assert_eq!(same_id, id);
        assert!(!changed);

        let answered = vec![msg("user", "привет"), msg("assistant", "привет!")];
        let (same_id, changed) = store.upsert(Some(&id), r"C:\work", "model.gguf", &answered);
        assert_eq!(same_id, id);
        assert!(changed);
        assert_eq!(store.sessions.len(), 1);
        assert_eq!(store.find(&id).unwrap().messages.len(), 2);
    }

    #[test]
    fn model_switch_does_not_bump_activity_time() {
        let mut store = ChatStore::default();
        let messages = vec![msg("user", "привет")];
        let (id, _) = store.upsert(None, r"C:\work", "first.gguf", &messages);
        store.sessions[0].updated = 123;
        let (_, changed) = store.upsert(Some(&id), r"C:\work", "second.gguf", &messages);
        assert!(changed);
        assert_eq!(store.sessions[0].model, "second.gguf");
        assert_eq!(store.sessions[0].updated, 123);
    }

    #[test]
    fn stored_messages_skip_reasoning_and_empty() {
        let messages = vec![
            msg("user", "вопрос"),
            msg("reasoning", "мысли"),
            msg("assistant", ""),
            msg("assistant", "ответ"),
            msg("tools", "шаг"),
        ];
        let stored = stored_messages(&messages);
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[0].role, "user");
        assert_eq!(stored[1].role, "assistant");
    }

    #[test]
    fn pin_toggles_and_survives_upsert() {
        let mut store = ChatStore::default();
        let messages = vec![msg("user", "привет")];
        let (id, _) = store.upsert(None, r"C:\work", "model.gguf", &messages);
        assert!(!store.find(&id).unwrap().pinned);
        assert_eq!(store.toggle_pin(&id), Some(true));
        assert!(store.find(&id).unwrap().pinned);
        assert_eq!(store.toggle_pin("unknown"), None);
        // Новый ответ не должен сбрасывать закрепление.
        let answered = vec![msg("user", "привет"), msg("assistant", "ответ")];
        store.upsert(Some(&id), r"C:\work", "model.gguf", &answered);
        assert!(store.find(&id).unwrap().pinned);
    }

    #[test]
    fn old_sessions_load_as_unpinned() {
        let store = parse(
            r#"{"sessions":[{"id":"a","title":"t","workspace":"w","model":"","created":1,"updated":2,"messages":[]}]}"#,
        );
        assert!(!store.sessions[0].pinned);
    }

    #[test]
    fn broken_json_is_empty_store() {
        assert!(parse("not json").sessions.is_empty());
    }
}
