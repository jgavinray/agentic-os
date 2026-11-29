use deadpool_postgres::Pool;
use serde_json::Value;
use uuid::Uuid;

pub async fn init(pool: &Pool) -> Result<(), anyhow::Error> {
    let conn = pool.get().await?;
    conn.batch_execute(
        "CREATE TABLE IF NOT EXISTS typesafe_judgments (
            judgment_id UUID PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            phase TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT 'typesafe',
            exchange_id UUID,
            attempt_id UUID,
            trajectory_id UUID,
            session_id TEXT,
            repo TEXT,
            endpoint TEXT NOT NULL,
            model_requested TEXT NOT NULL,
            model_resolved TEXT,
            questions_version TEXT NOT NULL,
            questions_sha256 TEXT NOT NULL,
            request_payload JSONB NOT NULL,
            response_payload JSONB,
            http_status INT,
            latency_ms INT NOT NULL,
            input_tokens INT,
            output_tokens INT,
            decision_taken TEXT NOT NULL,
            decision_metadata JSONB,
            error_message TEXT
        );
        ALTER TABLE typesafe_judgments
            ADD COLUMN IF NOT EXISTS provider TEXT NOT NULL DEFAULT 'typesafe';
        CREATE INDEX IF NOT EXISTS typesafe_judgments_created_at_idx
            ON typesafe_judgments(created_at DESC);
        CREATE INDEX IF NOT EXISTS typesafe_judgments_exchange_id_idx
            ON typesafe_judgments(exchange_id);
        CREATE INDEX IF NOT EXISTS typesafe_judgments_trajectory_id_idx
            ON typesafe_judgments(trajectory_id);
        CREATE INDEX IF NOT EXISTS typesafe_judgments_phase_repo_idx
            ON typesafe_judgments(phase, repo, created_at DESC);
        CREATE INDEX IF NOT EXISTS typesafe_judgments_exchange_phase_provider_idx
            ON typesafe_judgments(exchange_id, phase, provider);",
    )
    .await?;
    Ok(())
}

#[derive(Clone, Debug)]
pub struct TypeSafeJudgmentRecord {
    pub judgment_id: Uuid,
    pub phase: String,
    pub provider: String,
    pub exchange_id: Option<Uuid>,
    pub attempt_id: Option<Uuid>,
    pub trajectory_id: Option<Uuid>,
    pub session_id: Option<String>,
    pub repo: Option<String>,
    pub endpoint: String,
    pub model_requested: String,
    pub model_resolved: Option<String>,
    pub questions_version: String,
    pub questions_sha256: String,
    pub request_payload: Value,
    pub response_payload: Option<Value>,
    pub http_status: Option<i32>,
    pub latency_ms: i32,
    pub input_tokens: Option<i32>,
    pub output_tokens: Option<i32>,
    pub decision_taken: String,
    pub decision_metadata: Option<Value>,
    pub error_message: Option<String>,
}

pub async fn insert(pool: &Pool, record: &TypeSafeJudgmentRecord) -> Result<(), anyhow::Error> {
    let conn = pool.get().await?;
    conn.execute(
        "INSERT INTO typesafe_judgments
         (judgment_id, phase, provider, exchange_id, attempt_id, trajectory_id, session_id, repo,
          endpoint, model_requested, model_resolved, questions_version, questions_sha256,
          request_payload, response_payload, http_status, latency_ms, input_tokens,
          output_tokens, decision_taken, decision_metadata, error_message)
         VALUES
         ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22)",
        &[
            &record.judgment_id,
            &record.phase,
            &record.provider,
            &record.exchange_id,
            &record.attempt_id,
            &record.trajectory_id,
            &record.session_id,
            &record.repo,
            &record.endpoint,
            &record.model_requested,
            &record.model_resolved,
            &record.questions_version,
            &record.questions_sha256,
            &record.request_payload,
            &record.response_payload,
            &record.http_status,
            &record.latency_ms,
            &record.input_tokens,
            &record.output_tokens,
            &record.decision_taken,
            &record.decision_metadata,
            &record.error_message,
        ],
    )
    .await?;
    Ok(())
}

pub async fn insert_best_effort(pool: Option<&Pool>, record: TypeSafeJudgmentRecord) {
    let Some(pool) = pool else {
        return;
    };
    if let Err(e) = insert(pool, &record).await {
        tracing::warn!(
            judgment_id = %record.judgment_id,
            phase = %record.phase,
            "failed to persist typesafe judgment record: {e}"
        );
    }
}
