use axum::http::HeaderMap;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub(crate) struct HandlerRequestScope {
    pub namespace: String,
    pub repo: String,
    pub task: String,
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
        let task = headers
            .get("x-agent-task")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .or_else(|| agent_id.clone())
            .unwrap_or_else(|| default_task.to_string());
        Self {
            namespace,
            repo,
            task,
            agent_id,
            conversation_id,
        }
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
    }
}
