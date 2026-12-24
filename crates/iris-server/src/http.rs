use crate::{App, ws};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, Request, State, WebSocketUpgrade},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use iris_runtime::{Error, ErrorCode, Event, Level, Prompt};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Largest request body or WebSocket message.
pub const MAX_MESSAGE: usize = 2 << 20;

type Shared = State<Arc<App>>;

pub struct Failure(pub Error);
impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let status = match self.0.code {
            ErrorCode::Invalid | ErrorCode::TooLong => StatusCode::BAD_REQUEST,
            ErrorCode::NotFound => StatusCode::NOT_FOUND,
            ErrorCode::Busy | ErrorCode::Unloaded => StatusCode::SERVICE_UNAVAILABLE,
            ErrorCode::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, Json(json!({ "error": self.0 }))).into_response()
    }
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/ws", get(socket))
        .route("/v1/models", get(models))
        .route("/v1/models/{model}/prewarm", post(prewarm))
        .route("/v1/models/{model}/unload", post(unload))
        .route("/v1/models/{model}/prefixes", post(bake))
        .route("/v1/models/{model}/prefixes/{prefix}", delete(forget))
        .route("/v1/generate", post(generate))
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .route("/health", get(|| async { "ok" }))
        .layer(DefaultBodyLimit::max(MAX_MESSAGE))
        .with_state(app)
}

/// Checks the token. Without one the server only listens locally, and then the danger is a web page
/// in the developer's browser, so requests that come from another site are turned away.
async fn guard(State(app): Shared, req: Request, next: Next) -> Response {
    if allowed(req.headers(), app.token.as_deref()) {
        return next.run(req).await;
    }
    let error = json!({ "error": { "code": "unauthorized", "message": "missing or wrong token" } });
    (StatusCode::UNAUTHORIZED, Json(error)).into_response()
}

fn allowed(headers: &HeaderMap, token: Option<&str>) -> bool {
    let get = |n| headers.get(n).and_then(|v| v.to_str().ok());
    match token {
        Some(t) => get(header::AUTHORIZATION).and_then(|v| v.strip_prefix("Bearer ")).is_some_and(|v| same(v, t)),
        None => local(get(header::HOST), get(header::ORIGIN)),
    }
}

/// Compares without revealing through timing how much matched.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn local(host: Option<&str>, origin: Option<&str>) -> bool {
    fn is_local(authority: &str) -> bool {
        let host = if authority.starts_with('[') {
            authority.split_inclusive(']').next().unwrap_or("")
        } else {
            authority.split(':').next().unwrap_or("")
        };
        matches!(host, "localhost" | "127.0.0.1" | "[::1]")
    }
    // A missing Host is not something browsers do. Origin may lack a scheme in game clients.
    host.is_none_or(is_local) && origin.is_none_or(|o| is_local(o.split_once("://").map_or(o, |p| p.1)))
}

/// Runs something that may wait on the engine or the disk without holding up the network.
pub async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, Error> + Send + 'static) -> Result<T, Error> {
    let failed = |e: tokio::task::JoinError| Error { code: ErrorCode::Internal, message: e.to_string() };
    tokio::task::spawn_blocking(f).await.map_err(failed)?
}

async fn socket(State(app): Shared, up: WebSocketUpgrade) -> Response {
    up.max_message_size(MAX_MESSAGE).on_upgrade(move |s| ws::run(s, app))
}

async fn models(State(app): Shared) -> Result<Json<Value>, Failure> {
    let models = blocking(move || app.engine.status()).await.map_err(Failure)?;
    Ok(Json(json!({ "models": models })))
}

#[derive(Deserialize)]
struct Prewarm {
    #[serde(default = "ready")]
    level: Level,
}
fn ready() -> Level {
    Level::Ready
}

async fn prewarm(
    State(app): Shared,
    Path(model): Path<String>,
    body: Option<Json<Prewarm>>,
) -> Result<StatusCode, Failure> {
    let level = body.map_or(Level::Ready, |b| b.0.level);
    blocking(move || app.engine.prewarm(&model, level)).await.map_err(Failure)?;
    Ok(StatusCode::ACCEPTED)
}

async fn unload(State(app): Shared, Path(model): Path<String>) -> Result<StatusCode, Failure> {
    blocking(move || app.engine.unload(&model)).await.map_err(Failure)?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct Bake {
    name: String,
    #[serde(flatten)]
    prompt: Prompt,
    #[serde(default)]
    loops: Option<usize>,
}

async fn bake(State(app): Shared, Path(model): Path<String>, Json(b): Json<Bake>) -> Result<Json<Value>, Failure> {
    let (tx, rx) = mpsc::unbounded_channel();
    let sink = move |e| drop(tx.send(e));
    let _running =
        blocking(move || app.engine.bake(&model, &b.name, &b.prompt, b.loops, sink)).await.map_err(Failure)?;
    collect(rx).await.map(|(_, done)| Json(json!({ "tokens": done["prompt_tokens"], "total_ms": done["total_ms"] })))
}

async fn forget(State(app): Shared, Path((model, prefix)): Path<(String, String)>) -> Result<StatusCode, Failure> {
    let existed = blocking(move || app.engine.forget(&model, &prefix)).await.map_err(Failure)?;
    Ok(if existed { StatusCode::NO_CONTENT } else { StatusCode::NOT_FOUND })
}

async fn generate(State(app): Shared, Json(r): Json<iris_runtime::Request>) -> Result<Json<Value>, Failure> {
    let (tx, rx) = mpsc::unbounded_channel();
    // Dropped, and so cancelled, if the client hangs up.
    let _running = blocking(move || app.engine.generate(r, move |e| drop(tx.send(e)))).await.map_err(Failure)?;
    let (text, mut done) = collect(rx).await?;
    done["text"] = text.into();
    Ok(Json(done))
}

async fn collect(mut rx: mpsc::UnboundedReceiver<Event>) -> Result<(String, Value), Failure> {
    let mut text = String::new();
    while let Some(e) = rx.recv().await {
        match e {
            Event::Text(t) => text += &t,
            Event::Done(d) => return Ok((text, json!(d))),
            Event::Error(e) => return Err(Failure(e)),
        }
    }
    Err(Failure(Error { code: ErrorCode::Internal, message: "the engine stopped".into() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_pages_are_kept_out() {
        assert!(local(Some("127.0.0.1:7878"), None));
        assert!(local(Some("localhost:7878"), Some("http://localhost:3000")));
        assert!(local(Some("[::1]:7878"), Some("127.0.0.1")));
        assert!(!local(Some("127.0.0.1:7878"), Some("https://evil.example")));
        assert!(!local(Some("evil.example:7878"), None)); // DNS rebinding
        assert!(!local(Some("localhost.evil.example"), None));
        assert!(!local(Some("localhost"), Some("null")));
    }

    #[test]
    fn tokens_must_match_exactly() {
        assert!(same("abc", "abc") && !same("abc", "abd") && !same("abc", "ab") && !same("", "a"));
    }
}
