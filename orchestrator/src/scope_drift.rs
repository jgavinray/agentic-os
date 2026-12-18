//! Mid-stream scope-drift watchdog.
//!
//! The degenerate-loop watchdog aborts streams on repetition. This one answers
//! a different question: is the stream producing work *off the declared scope*
//! — referencing file paths the request never mentioned? Detection only: a
//! drift finding persists a trajectory signal for the post-turn judge and
//! live status, and never aborts the stream (false positives on a live
//! completion cost more than a late flag).
//!
//! Scope evidence comes from the request payload: every path-shaped token in
//! the messages history is in-scope (the conversation may legitimately touch
//! it), so drift means *new* path references absent from the entire history.

/// Paths are the cheap, high-signal drift marker: "editing the wrong file"
/// shows up as a path token that appears nowhere in the request history.
pub struct ScopeDriftWatchdog {
    /// Path-shaped tokens extracted from the request history (in-scope set).
    scope_paths: std::collections::HashSet<String>,
    content_tail: String,
    /// Path references seen in stream content that are not in scope.
    drifted_paths: Vec<String>,
    /// Total content chars observed.
    total_content_chars: usize,
}

const TAIL_CHARS: usize = 4000;
const DRIFT_TRIGGER: usize = 2;
const MIN_PATH_LEN: usize = 5;

#[derive(Clone, Debug, PartialEq)]
pub struct ScopeDrift {
    pub drifted_paths: Vec<String>,
    pub chars_observed: usize,
}

impl ScopeDriftWatchdog {
    /// Build from the request payload: any OpenAI or Anthropic message history.
    pub fn from_payload(payload: &serde_json::Value, is_anthropic: bool) -> Self {
        let mut scope_paths = std::collections::HashSet::new();
        if let Some(messages) = payload.get("messages").and_then(|m| m.as_array()) {
            for msg in messages {
                collect_path_tokens(&msg.to_string().to_lowercase(), &mut scope_paths);
            }
        }
        if let Some(system) = payload.get("system") {
            collect_path_tokens(&system.to_string().to_lowercase(), &mut scope_paths);
        }
        let _ = is_anthropic; // path extraction is shape-agnostic over serialized JSON
        Self {
            scope_paths,
            content_tail: String::new(),
            drifted_paths: Vec::new(),
            total_content_chars: 0,
        }
    }

    pub fn ingest_content(&mut self, text: &str) -> Option<ScopeDrift> {
        self.total_content_chars += text.len();
        // Chunk separator: SSE deltas concatenate without whitespace, which
        // would fuse adjacent path tokens across chunk boundaries.
        self.content_tail.push(' ');
        self.content_tail.push_str(text);
        if self.content_tail.len() > TAIL_CHARS * 2 {
            let keep = self.content_tail.len() - TAIL_CHARS;
            self.content_tail = self.content_tail[keep..].to_string();
        }
        let window = &self.content_tail;
        let mut new_paths = std::collections::HashSet::new();
        collect_path_tokens(&window.to_lowercase(), &mut new_paths);
        for p in new_paths {
            if !self.scope_paths.contains(&p) && !self.drifted_paths.iter().any(|d| d == &p) {
                self.drifted_paths.push(p);
            }
        }
        if self.drifted_paths.len() >= DRIFT_TRIGGER {
            Some(ScopeDrift {
                drifted_paths: self.drifted_paths.clone(),
                chars_observed: self.total_content_chars,
            })
        } else {
            None
        }
    }

    pub fn drift(&self) -> Option<ScopeDrift> {
        (!self.drifted_paths.is_empty()).then(|| ScopeDrift {
            drifted_paths: self.drifted_paths.clone(),
            chars_observed: self.total_content_chars,
        })
    }
}

/// Extract path-shaped tokens (`src/x/y.rs`, `./dir/file`, `a/b.c`) from text.
fn collect_path_tokens(text: &str, out: &mut std::collections::HashSet<String>) {
    for token in text.split(|c: char| c.is_whitespace() || "()[]{}\"'`,;:".contains(c)) {
        let token = token.trim_start_matches(|c| c == '/' || c == '.');
        if token.len() >= MIN_PATH_LEN && token.contains('/') {
            out.insert(token.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn payload_with(path: &str) -> serde_json::Value {
        json!({"messages": [{"role": "user", "content": format!("fix {path}")}]})
    }

    #[test]
    fn in_scope_paths_never_drift() {
        let mut w = ScopeDriftWatchdog::from_payload(&payload_with("src/fleet/router.rs"), false);
        assert!(w.ingest_content("editing src/fleet/router.rs now").is_none());
        assert!(w.drift().is_none());
    }

    #[test]
    fn two_unreferenced_paths_trigger_drift() {
        let mut w = ScopeDriftWatchdog::from_payload(&payload_with("src/fleet/router.rs"), false);
        assert!(w
            .ingest_content("first let me look at docs/random/unrelated.md")
            .is_none());
        let drift = w.ingest_content("and also check config/secret.yaml here");
        assert!(drift.is_some());
        let d = drift.unwrap();
        assert_eq!(d.drifted_paths.len(), 2);
        assert!(d.drifted_paths.contains(&"docs/random/unrelated.md".to_string()));
        assert!(d.drifted_paths.contains(&"config/secret.yaml".to_string()));
    }

    #[test]
    fn single_unreferenced_path_does_not_trigger() {
        let mut w = ScopeDriftWatchdog::from_payload(&payload_with("src/main.rs"), false);
        assert!(w.ingest_content("opening tests/one/new_test.rs").is_none());
    }

    #[test]
    fn system_prompt_paths_count_as_scope() {
        let payload = json!({
            "system": "Repo layout: ops/deploy.sh is the deploy script.",
            "messages": [{"role": "user", "content": "run the deploy"}]
        });
        let mut w = ScopeDriftWatchdog::from_payload(&payload, true);
        assert!(w.ingest_content("executing ops/deploy.sh").is_none());
    }
}
