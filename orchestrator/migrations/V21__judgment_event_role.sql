-- Allow the `judgment` event role for persisted post-turn judge events.
-- The Rust enum (trajectory::types::EventRole) gained a Judgment variant;
-- this keeps the DB check constraint in sync so typesafe_post_turn_judgment
-- events with trajectory lineage can persist (previously rejected with
-- "db error" / check constraint violation).

ALTER TABLE agent_events
    DROP CONSTRAINT IF EXISTS ck_agent_events_event_role;

ALTER TABLE agent_events
    ADD CONSTRAINT ck_agent_events_event_role
    CHECK (
        event_role IS NULL OR event_role IN (
            'request',
            'context_pack',
            'model_response',
            'tool_call',
            'tool_result',
            'validation',
            'patch',
            'failure',
            'remediation',
            'trajectory_result',
            'judgment'
        )
    );
