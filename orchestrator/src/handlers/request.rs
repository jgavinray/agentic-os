use axum::http::HeaderMap;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub(crate) struct HandlerRequestScope {
    pub namespace: String,
    pub repo: String,
    pub task: String,
    /// Whether `x-agent-task` was explicitly declared by the caller (as opposed
    /// to defaulting from `x-agent-id` or the orchestrator default task).
    pub task_explicit: bool,
    /// Swarm identity: `x-agent-id` when the caller declares one. Sessions
    /// key on (repo, task=agent_id) so concurrent agents sharing an API key
    /// get isolated sessions, escalation signals, and trajectories.
    pub agent_id: Option<String>,
    /// `x-conversation-id` when the caller declares one. Feeds the sticky
    /// lookup key so affinity follows the declared conversation, not just
    /// the payload hash.
    pub conversation_id: Option<Uuid>,
}

impl HandlerRequestScope {
    pub(crate) fn from_headers(headers: &HeaderMap, namespace: String, default_task: &str) -> Self {
        let agent_id = headers
            .get("x-agent-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .filter(|s| !s.trim().is_empty());
        // Swarm review item 9: accept ANY non-empty conversation id, not
        // just UUIDs — clients send opaque ids. Non-UUID strings hash to a
        // stable UUID so the affinity key type is unchanged.
        let conversation_id = headers
            .get("x-conversation-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|s| match Uuid::parse_str(s) {
                Ok(id) => Some(id),
                Err(_) => Some(crate::proxy_support::seeded_uuid(&[s.as_bytes()])),
            });
        let repo = headers
            .get("x-agent-repo")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .unwrap_or_else(|| namespace.clone());
        // Swarm identity: with an agent id, the task defaults to the agent id
        // so sessions key on (repo, agent) — one agent's failures never
        // escalate or cut another agent's trajectory.
        let explicit_task = headers
            .get("x-agent-task")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let task_explicit = explicit_task.is_some();
        let task = explicit_task
            .or_else(|| agent_id.clone())
            .unwrap_or_else(|| default_task.to_string());
        Self {
            namespace,
            repo,
            task,
            task_explicit,
            agent_id,
            conversation_id,
        }
    }

    /// Derive the task key used for `agent_sessions` lookup/creation.
    ///
    /// - When the caller declares `x-conversation-id`, always isolate sessions
    ///   per conversation so multiple conversations under the same agent/task
    ///   do not leak escalation state into one another.
    /// - When the caller omits both `x-agent-task` and `x-agent-id` (e.g.
    ///   standalone interactive harnesses like `omp` or Claude Code), scope by
    ///   the content-derived conversation sticky key so fresh windows and
    ///   background helper calls (`<composer-prediction>`, title/summary) do
    ///   not collide in the shared 4-hour default session.
    /// - When the caller explicitly sets `x-agent-task` or `x-agent-id` without
    ///   `x-conversation-id`, keep `self.task` unchanged so `/v1/validations`
    ///   correlates by `(repo, task)`.
    pub(crate) fn session_task_key(&self, conversation_sticky_key: Option<Uuid>) -> String {
        if let Some(conv_key) = conversation_sticky_key {
            if self.conversation_id.is_some() || (!self.task_explicit && self.agent_id.is_none()) {
                return format!("{}:conv:{}", self.task, conv_key);
            }
        }
        self.task.clone()
    }

    pub(crate) fn apply_to_capture(&self, capture: &mut crate::client_capture::RawHttpCapture) {
        capture.namespace = Some(self.namespace.clone());
        capture.repo = Some(self.repo.clone());
        capture.task = Some(self.task.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(
                axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    #[test]
    fn agent_id_isolates_sessions_and_keys_task_on_agent() {
        let h = headers(&[("x-agent-id", "agent-alpha")]);
        let scope = HandlerRequestScope::from_headers(&h, "ns".to_string(), "engineering");
        assert_eq!(scope.agent_id.as_deref(), Some("agent-alpha"));
        // task defaults to agent id: sessions key on (repo, agent)
        assert_eq!(scope.task, "agent-alpha");

        let h2 = headers(&[]);
        let scope2 = HandlerRequestScope::from_headers(&h2, "ns".to_string(), "engineering");
        assert_eq!(scope2.agent_id, None);
        assert_eq!(scope2.task, "engineering");
    }

    #[test]
    fn explicit_task_overrides_agent_id() {
        let h = headers(&[("x-agent-id", "agent-alpha"), ("x-agent-task", "review")]);
        let scope = HandlerRequestScope::from_headers(&h, "ns".to_string(), "engineering");
        assert_eq!(scope.task, "review");
    }

    #[test]
    fn conversation_id_header_parses_uuid() {
        let id = uuid::Uuid::new_v4();
        let h = headers(&[("x-conversation-id", &id.to_string())]);
        let scope = HandlerRequestScope::from_headers(&h, "ns".to_string(), "engineering");
        assert_eq!(scope.conversation_id, Some(id));

        // Swarm review item 9: any non-empty conversation id is accepted —
        // opaque client ids hash to a stable UUID instead of being dropped.
        let opaque = headers(&[("x-conversation-id", "not-a-uuid")]);
        let scope2 = HandlerRequestScope::from_headers(&opaque, "ns".to_string(), "engineering");
        assert!(scope2.conversation_id.is_some());
        // Stable: the same string maps to the same UUID across requests.
        let scope3 = HandlerRequestScope::from_headers(&opaque, "ns".to_string(), "engineering");
        assert_eq!(scope2.conversation_id, scope3.conversation_id);
        // And differs from another string's UUID.
        let other = headers(&[("x-conversation-id", "different-id")]);
        let scope4 = HandlerRequestScope::from_headers(&other, "ns".to_string(), "engineering");
        assert_ne!(scope2.conversation_id, scope4.conversation_id);
    }

    #[test]
    fn empty_agent_id_is_ignored() {
        let h = headers(&[("x-agent-id", "   ")]);
        let scope = HandlerRequestScope::from_headers(&h, "ns".to_string(), "engineering");
        assert_eq!(scope.agent_id, None);
        assert_eq!(scope.task, "engineering");
        assert!(!scope.task_explicit);
    }

    #[test]
    fn session_task_key_isolates_headerless_conversations() {
        let scope = HandlerRequestScope::from_headers(&headers(&[]), "ns".to_string(), "engineering");
        let conv_a = Uuid::new_v4();
        let conv_b = Uuid::new_v4();
        assert_eq!(
            scope.session_task_key(Some(conv_a)),
            format!("engineering:conv:{conv_a}")
        );
        assert_eq!(
            scope.session_task_key(Some(conv_a)),
            scope.session_task_key(Some(conv_a))
        );
        assert_ne!(
            scope.session_task_key(Some(conv_a)),
            scope.session_task_key(Some(conv_b))
        );
        assert_eq!(scope.session_task_key(None), "engineering");
    }

    #[test]
    fn session_task_key_isolates_explicit_conversation_id_even_with_agent_or_task() {
        let conv = Uuid::new_v4();
        let h = headers(&[
            ("x-agent-id", "worker-1"),
            ("x-agent-task", "review"),
            ("x-conversation-id", &conv.to_string()),
        ]);
        let scope = HandlerRequestScope::from_headers(&h, "ns".to_string(), "engineering");
        assert!(scope.task_explicit);
        assert_eq!(
            scope.session_task_key(Some(conv)),
            format!("review:conv:{conv}")
        );
    }

    #[test]
    fn session_task_key_preserves_explicit_task_or_agent_without_conversation_id() {
        let conv_hash = Uuid::new_v4();

        let h_task = headers(&[("x-agent-task", "ci-validation")]);
        let scope_task = HandlerRequestScope::from_headers(&h_task, "ns".to_string(), "engineering");
        assert!(scope_task.task_explicit);
        assert_eq!(scope_task.session_task_key(Some(conv_hash)), "ci-validation");

        let h_agent = headers(&[("x-agent-id", "agent-alpha")]);
        let scope_agent =
            HandlerRequestScope::from_headers(&h_agent, "ns".to_string(), "engineering");
        assert!(!scope_agent.task_explicit);
        assert_eq!(scope_agent.session_task_key(Some(conv_hash)), "agent-alpha");
    }
}
