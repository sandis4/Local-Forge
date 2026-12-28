//! Готовые промпты для пустого экрана чата.
//!
//! На экране показываются 4 случайные кнопки из общего набора; нажатие
//! подставляет в поле ввода уже собранный промпт, а не только короткую
//! подпись. Набор пересобирается при каждом новом чате.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct PromptIdea {
    ru_label: &'static str,
    en_label: &'static str,
    ru_prompt: &'static str,
    en_prompt: &'static str,
}

pub fn label(idea: &PromptIdea) -> &'static str {
    if crate::i18n::lang() == "en" {
        idea.en_label
    } else {
        idea.ru_label
    }
}

pub fn prompt(idea: &PromptIdea) -> &'static str {
    if crate::i18n::lang() == "en" {
        idea.en_prompt
    } else {
        idea.ru_prompt
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn sample(count: usize) -> Vec<&'static PromptIdea> {
    let mut pool: Vec<usize> = (0..PROMPTS.len()).collect();
    let mut seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    seed ^= COUNTER
        .fetch_add(1, Ordering::Relaxed)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if seed == 0 {
        seed = 0x1234_5678_9ABC_DEF1;
    }
    for i in (1..pool.len()).rev() {
        seed = xorshift64(seed);
        let j = (seed as usize) % (i + 1);
        pool.swap(i, j);
    }
    pool.into_iter()
        .take(count.min(PROMPTS.len()))
        .map(|i| &PROMPTS[i])
        .collect()
}

fn xorshift64(mut x: u64) -> u64 {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

const PROMPTS: [PromptIdea; 40] = [
    PromptIdea {
        ru_label: "Объясни код",
        en_label: "Explain code",
        ru_prompt: "Объясни, что делает этот код, по шагам. Сначала коротко о его назначении, затем разбери ключевые строки и возможные подводные камни:\n\n```\n[вставь код]\n```",
        en_prompt: "Explain what this code does, step by step. Start with a short summary of its purpose, then walk through the key lines and any pitfalls:\n\n```\n[paste code]\n```",
    },
    PromptIdea {
        ru_label: "Напиши план",
        en_label: "Write a plan",
        ru_prompt: "Составь пошаговый план для задачи: [опиши задачу]. Укажи цель, шаги, зависимости, риски и критерий готовности.",
        en_prompt: "Create a step-by-step plan for this task: [describe the task]. Include the goal, steps, dependencies, risks, and a definition of done.",
    },
    PromptIdea {
        ru_label: "Переведи текст",
        en_label: "Translate text",
        ru_prompt: "Переведи текст ниже на [язык], сохранив смысл, тон и форматирование. Если есть неоднозначные места, предложи 2 варианта:\n\n[вставь текст]",
        en_prompt: "Translate the text below into [language], preserving the meaning, tone, and formatting. If anything is ambiguous, offer 2 variants:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Придумай идею",
        en_label: "Brainstorm idea",
        ru_prompt: "Предложи 10 идей для: [тема или проблема]. Раздели их на практичные, неожиданные и экспериментальные; для каждой дай короткое обоснование.",
        en_prompt: "Suggest 10 ideas for: [topic or problem]. Split them into practical, surprising, and experimental; give a short rationale for each.",
    },
    PromptIdea {
        ru_label: "Найди баг",
        en_label: "Find a bug",
        ru_prompt: "Найди ошибки в этом коде и объясни, почему они возникают. Предложи исправленный вариант и тест, который воспроизводит проблему:\n\n```\n[вставь код]\n```",
        en_prompt: "Find the bugs in this code and explain why they happen. Suggest a fixed version and a test that reproduces the problem:\n\n```\n[paste code]\n```",
    },
    PromptIdea {
        ru_label: "Напиши код",
        en_label: "Write code",
        ru_prompt: "Напиши код на [язык] для задачи: [что нужно сделать]. Добавь краткие комментарии, укажи зависимости и приведи пример использования.",
        en_prompt: "Write code in [language] for this task: [what it should do]. Add brief comments, list dependencies, and include a usage example.",
    },
    PromptIdea {
        ru_label: "Улучши код",
        en_label: "Refactor code",
        ru_prompt: "Отрефактори этот код: улучши читаемость и структуру, не меняя поведения. Объясни, что изменил, и покажи итоговый вариант:\n\n```\n[вставь код]\n```",
        en_prompt: "Refactor this code: improve readability and structure without changing behaviour. Explain what you changed and show the final version:\n\n```\n[paste code]\n```",
    },
    PromptIdea {
        ru_label: "Объясни просто",
        en_label: "Explain simply",
        ru_prompt: "Объясни [тема] простыми словами, как для новичка. Используй одну понятную аналогию и короткий пример.",
        en_prompt: "Explain [topic] in simple terms for a beginner. Use one clear analogy and a short example.",
    },
    PromptIdea {
        ru_label: "Суммируй текст",
        en_label: "Summarize",
        ru_prompt: "Сделай краткое резюме текста ниже: 5 главных тезисов, затем 2-3 вывода. Не добавляй того, чего нет в тексте:\n\n[вставь текст]",
        en_prompt: "Summarize the text below: 5 main points, then 2-3 conclusions. Do not add anything that is not in the text:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Улучши текст",
        en_label: "Improve writing",
        ru_prompt: "Улучши текст ниже: сделай его яснее, короче и убедительнее, сохрани смысл и факты. Покажи итог и коротко объясни правки:\n\n[вставь текст]",
        en_prompt: "Improve the text below: make it clearer, shorter, and more convincing while preserving meaning and facts. Show the result and briefly explain the edits:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Напиши письмо",
        en_label: "Write an email",
        ru_prompt: "Напиши письмо на тему: [тема]. Кому: [получатель], тон: [тон]. Структура: тема, приветствие, суть, просьба или следующий шаг, подпись.",
        en_prompt: "Write an email about: [topic]. To: [recipient], tone: [tone]. Structure: subject, greeting, main point, request or next step, signature.",
    },
    PromptIdea {
        ru_label: "Сократи текст",
        en_label: "Shorten text",
        ru_prompt: "Сократи текст ниже в 2 раза, сохранив все важные факты и логику. Покажи сокращённый вариант:\n\n[вставь текст]",
        en_prompt: "Cut the text below in half while keeping all important facts and the logic. Show the shortened version:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Сравни варианты",
        en_label: "Compare options",
        ru_prompt: "Сравни варианты: [вариант A] и [вариант B] по критериям [критерии]. Сделай таблицу и закончи рекомендацией для [ситуация].",
        en_prompt: "Compare these options: [option A] and [option B] by [criteria]. Make a table and finish with a recommendation for [situation].",
    },
    PromptIdea {
        ru_label: "Составь список",
        en_label: "Make checklist",
        ru_prompt: "Составь чек-лист для [процесс или задача]. Разбей на этапы, отметь обязательные и необязательные пункты.",
        en_prompt: "Make a checklist for [process or task]. Break it into stages and mark required and optional items.",
    },
    PromptIdea {
        ru_label: "Дай шаги",
        en_label: "Step-by-step",
        ru_prompt: "Напиши пошаговую инструкцию для [задача] для новичка. Для каждого шага укажи действие, результат и частую ошибку.",
        en_prompt: "Write a step-by-step guide for [task] for a beginner. For each step, give the action, the result, and a common mistake.",
    },
    PromptIdea {
        ru_label: "Напиши тесты",
        en_label: "Write tests",
        ru_prompt: "Напиши тесты для этого кода на [язык/фреймворк]. Покрой обычные случаи, граничные значения и ошибки. Объясни, что проверяет каждый тест:\n\n```\n[вставь код]\n```",
        en_prompt: "Write tests for this code in [language/framework]. Cover normal cases, edge cases, and errors. Explain what each test verifies:\n\n```\n[paste code]\n```",
    },
    PromptIdea {
        ru_label: "Разбери ошибку",
        en_label: "Explain error",
        ru_prompt: "Объясни эту ошибку и как её исправить: [текст ошибки или лог]. Дай причину, быстрое решение и надёжное решение.",
        en_prompt: "Explain this error and how to fix it: [error text or log]. Give the cause, a quick fix, and a durable fix.",
    },
    PromptIdea {
        ru_label: "Плюсы и минусы",
        en_label: "Pros and cons",
        ru_prompt: "Разбери плюсы и минусы [решение или подход]. Для каждого пункта добавь короткий аргумент и итоговую рекомендацию.",
        en_prompt: "Analyze the pros and cons of [solution or approach]. Add a short argument for each point and an overall recommendation.",
    },
    PromptIdea {
        ru_label: "Напиши README",
        en_label: "Write README",
        ru_prompt: "Напиши README для проекта [название или описание]. Разделы: о проекте, установка, быстрый старт, пример использования, настройки, лицензия.",
        en_prompt: "Write a README for the project [name or description]. Sections: about, installation, quick start, usage example, configuration, license.",
    },
    PromptIdea {
        ru_label: "Коммит и журнал",
        en_label: "Commit & changelog",
        ru_prompt: "Напиши сообщение коммита и changelog по списку изменений ниже. Формат: короткий заголовок, затем пункты по существу:\n\n[список изменений]",
        en_prompt: "Write a commit message and a changelog for the changes below. Format: a short subject line, then substantive bullet points:\n\n[list of changes]",
    },
    PromptIdea {
        ru_label: "План обучения",
        en_label: "Study plan",
        ru_prompt: "Составь план обучения [тема] на [срок]. Укажи темы по неделям, практические задания и способ проверки результата.",
        en_prompt: "Create a study plan for [topic] over [time period]. Include weekly topics, hands-on exercises, and a way to verify progress.",
    },
    PromptIdea {
        ru_label: "Проверь меня",
        en_label: "Quiz me",
        ru_prompt: "Проверь меня по теме [тема]: задай 5 вопросов по одному, дождись ответа и объясни, что я понял неверно.",
        en_prompt: "Quiz me on [topic]: ask 5 questions one at a time, wait for my answer, and explain what I got wrong.",
    },
    PromptIdea {
        ru_label: "Вопросы интервью",
        en_label: "Interview questions",
        ru_prompt: "Составь 10 вопросов для собеседования на позицию [должность или уровень]. Для 3 самых важных дай короткий эталонный ответ.",
        en_prompt: "Create 10 interview questions for a [role or level] position. For the 3 most important, give a short model answer.",
    },
    PromptIdea {
        ru_label: "Придумай названия",
        en_label: "Name ideas",
        ru_prompt: "Предложи 15 названий для [проект или продукт]. Раздели по стилям: простые, технические, креативные; отметь, какие могут быть заняты.",
        en_prompt: "Suggest 15 names for [project or product]. Group them by style: simple, technical, creative; note which may already be taken.",
    },
    PromptIdea {
        ru_label: "Пост в соцсети",
        en_label: "Social post",
        ru_prompt: "Напиши пост для [площадка] на тему [тема]. Зацепка в первой строке, 3-5 коротких абзацев, призыв к действию. Добавь 3 варианта заголовка.",
        en_prompt: "Write a post for [platform] about [topic]. Hook in the first line, 3-5 short paragraphs, a call to action. Add 3 headline options.",
    },
    PromptIdea {
        ru_label: "Описание продукта",
        en_label: "Product description",
        ru_prompt: "Напиши описание продукта [название] для [аудитория]. Укажи проблему, решение, 3 выгоды и одно возражение с ответом.",
        en_prompt: "Write a product description for [name] aimed at [audience]. State the problem, the solution, 3 benefits, and one objection with an answer.",
    },
    PromptIdea {
        ru_label: "Разбери данные",
        en_label: "Analyze data",
        ru_prompt: "Проанализируй данные ниже: найди тренды, выбросы и возможные причины. Предложи 3 вывода и 3 следующих шага:\n\n[вставь данные]",
        en_prompt: "Analyze the data below: find trends, outliers, and possible causes. Suggest 3 conclusions and 3 next steps:\n\n[paste data]",
    },
    PromptIdea {
        ru_label: "Выдели главное",
        en_label: "Key takeaways",
        ru_prompt: "Выдели из текста ниже главное: 1) 5 ключевых фактов, 2) что из них следует, 3) что осталось неясным:\n\n[вставь текст]",
        en_prompt: "Extract the key points from the text below: 1) 5 key facts, 2) what follows from them, 3) what remains unclear:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Сделай таблицу",
        en_label: "Make a table",
        ru_prompt: "Сведи информацию ниже в таблицу с колонками [колонки]. Если данных не хватает, отметь это в ячейках:\n\n[вставь данные]",
        en_prompt: "Put the information below into a table with columns [columns]. If data is missing, mark it in the cells:\n\n[paste data]",
    },
    PromptIdea {
        ru_label: "Напиши SQL",
        en_label: "Write SQL",
        ru_prompt: "Напиши SQL-запрос для [описание задачи]. Таблицы: [схема]. Сначала коротко объясни логику, затем дай запрос и 1-2 способа его упростить.",
        en_prompt: "Write an SQL query for [task description]. Tables: [schema]. Briefly explain the logic first, then give the query and 1-2 ways to simplify it.",
    },
    PromptIdea {
        ru_label: "Официальный тон",
        en_label: "Formal tone",
        ru_prompt: "Перепиши текст ниже в официально-деловом тоне: сохрани смысл, убери разговорные выражения, добавь ясную структуру:\n\n[вставь текст]",
        en_prompt: "Rewrite the text below in a formal business tone: keep the meaning, remove colloquialisms, and add clear structure:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Исправь текст",
        en_label: "Proofread",
        ru_prompt: "Проверь текст ниже на ошибки, опечатки и двусмысленности. Дай исправленный вариант и список правок:\n\n[вставь текст]",
        en_prompt: "Proofread the text below for errors, typos, and ambiguity. Give the corrected version and a list of edits:\n\n[paste text]",
    },
    PromptIdea {
        ru_label: "Архитектура",
        en_label: "Architecture",
        ru_prompt: "Предложи архитектуру для проекта [описание]. Опиши компоненты, поток данных, хранение, внешние сервисы и риски; дай вариант MVP.",
        en_prompt: "Propose an architecture for the project [description]. Describe components, data flow, storage, external services, and risks; include an MVP option.",
    },
    PromptIdea {
        ru_label: "План тестов",
        en_label: "Test plan",
        ru_prompt: "Составь план тестирования для [продукт или функция]. Укажи сценарии, граничные случаи, негативные проверки и приоритеты.",
        en_prompt: "Create a test plan for [product or feature]. Include scenarios, edge cases, negative checks, and priorities.",
    },
    PromptIdea {
        ru_label: "Сравни алгоритмы",
        en_label: "Compare algorithms",
        ru_prompt: "Сравни алгоритмы [A] и [B] по сложности, памяти, точности и простоте реализации. Когда какой выбирать? Приведи короткий пример.",
        en_prompt: "Compare algorithms [A] and [B] by complexity, memory, accuracy, and implementation simplicity. When should each be used? Give a short example.",
    },
    PromptIdea {
        ru_label: "Объясни на примере",
        en_label: "Explain with example",
        ru_prompt: "Объясни [концепция] с примером из [область]. Сначала определение, потом пример, затем типичная ошибка.",
        en_prompt: "Explain [concept] with an example from [domain]. Start with a definition, then an example, then a common mistake.",
    },
    PromptIdea {
        ru_label: "Напиши regex",
        en_label: "Write a regex",
        ru_prompt: "Напиши регулярное выражение для [что найти]. Приведи примеры строк, которые подходят и не подходят, и коротко объясни части выражения.",
        en_prompt: "Write a regular expression for [what to match]. Give examples of strings that match and do not match, and briefly explain the parts.",
    },
    PromptIdea {
        ru_label: "Команда shell",
        en_label: "Shell command",
        ru_prompt: "Напиши команду для [задача] в [Windows/Linux/macOS]. Объясни параметры и дай безопасный вариант без необратимых действий.",
        en_prompt: "Write a command for [task] on [Windows/Linux/macOS]. Explain the options and give a safe version without irreversible actions.",
    },
    PromptIdea {
        ru_label: "Промпт для ИИ",
        en_label: "Prompt for AI",
        ru_prompt: "Составь подробный промпт для ИИ, чтобы он [задача]. Укажи роль, контекст, ограничения, формат ответа и пример.",
        en_prompt: "Write a detailed AI prompt so that it can [task]. Include the role, context, constraints, response format, and an example.",
    },
    PromptIdea {
        ru_label: "Проверь риски",
        en_label: "Risk review",
        ru_prompt: "Проверь этот план или решение на риски: [описание]. Раздели на технические, временные и внешние; для каждого риска предложи меры снижения.",
        en_prompt: "Review this plan or decision for risks: [description]. Split them into technical, schedule, and external; propose a mitigation for each risk.",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn has_forty_unique_prompts() {
        assert_eq!(PROMPTS.len(), 40);
        let mut labels = HashSet::new();
        let mut ru_labels = HashSet::new();
        for idea in PROMPTS.iter() {
            assert!(!idea.ru_label.is_empty());
            assert!(!idea.en_label.is_empty());
            assert!(!idea.ru_prompt.is_empty());
            assert!(!idea.en_prompt.is_empty());
            assert!(labels.insert(idea.en_label), "duplicate label: {}", idea.en_label);
            assert!(ru_labels.insert(idea.ru_label), "duplicate label: {}", idea.ru_label);
        }
    }

    #[test]
    fn sample_returns_unique_ideas() {
        let picked = sample(4);
        assert_eq!(picked.len(), 4);
        let mut seen = HashSet::new();
        for idea in picked {
            assert!(seen.insert(idea as *const PromptIdea as usize));
        }
    }
}
