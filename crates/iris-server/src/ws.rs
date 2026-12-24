//! One WebSocket connection: any number of requests at once, plus leases on models. Everything it
//! started ends when it closes, so a crashed game never leaves a model loaded.
use crate::{App, http::blocking};
use axum::extract::ws::{Message, WebSocket};
use iris_runtime::{Error, ErrorCode, Event, Lease, Request, Running};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio::{
    sync::mpsc,
    time::{Instant, interval, timeout},
};

const PING: Duration = Duration::from_secs(10);
/// A client silent for this long is gone.
const SILENCE: Duration = Duration::from_secs(30);
/// Most requests one connection may have in progress.
const MAX_RUNNING: usize = 256;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Incoming {
    /// Load a model and keep it loaded.
    Open {
        model: String,
    },
    Close {
        model: String,
    },
    Generate {
        id: String,
        #[serde(flatten)]
        request: Box<Request>,
    },
    Cancel {
        id: String,
    },
}

pub async fn run(mut socket: WebSocket, app: Arc<App>) {
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let mut leases: HashMap<String, Lease> = HashMap::new();
    let mut running: HashMap<String, Running> = HashMap::new();
    let mut ping = interval(PING);
    let mut heard = Instant::now();
    loop {
        let out = tokio::select! {
            m = socket.recv() => {
                heard = Instant::now();
                match m {
                    Some(Ok(Message::Text(t))) => {
                        if let Err((id, e)) = handle(&t, &app, &tx, &mut leases, &mut running).await {
                            let _ = tx.send(json!({ "type": "error", "id": id, "error": e }));
                        }
                        continue;
                    }
                    Some(Ok(Message::Binary(_))) => {
                        Message::text(json!({ "type": "error", "id": null, "error": invalid("send text, not binary") }).to_string())
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                    Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                }
            }
            v = rx.recv() => {
                let v = v.expect("tx is alive");
                if matches!(v["type"].as_str(), Some("done" | "error")) && let Some(id) = v["id"].as_str() {
                    running.remove(id);
                }
                Message::text(v.to_string())
            }
            _ = ping.tick() => {
                if heard.elapsed() > SILENCE {
                    break;
                }
                Message::Ping(Default::default())
            }
        };
        // A client that stops reading must not pile up messages here.
        if !matches!(timeout(SILENCE, socket.send(out)).await, Ok(Ok(()))) {
            break;
        }
    }
}

fn invalid(message: impl ToString) -> Error {
    Error { code: ErrorCode::Invalid, message: message.to_string() }
}

async fn handle(
    text: &str,
    app: &Arc<App>,
    tx: &mpsc::UnboundedSender<Value>,
    leases: &mut HashMap<String, Lease>,
    running: &mut HashMap<String, Running>,
) -> Result<(), (Option<String>, Error)> {
    let raw: Value = serde_json::from_str(text).map_err(|e| (None, invalid(e)))?;
    let id = raw["id"].as_str().map(str::to_string);
    // Errors for an id already in use must not look like the end of the earlier request.
    let msg: Incoming =
        serde_json::from_value(raw).map_err(|e| (id.filter(|i| !running.contains_key(i)), invalid(e)))?;
    match msg {
        Incoming::Open { model } => {
            if leases.contains_key(&model) {
                return Ok(());
            }
            let (app, tx, name) = (app.clone(), tx.clone(), model.clone());
            let lease = blocking(move || {
                let n = name.clone();
                app.engine.lease(&name, move |state, error| {
                    let _ = tx.send(json!({ "type": "model", "model": n, "state": state, "error": error }));
                })
            });
            leases.insert(model, lease.await.map_err(|e| (None, e))?);
        }
        Incoming::Close { model } => drop(leases.remove(&model)),
        Incoming::Cancel { id } => {
            if let Some(r) = running.get(&id) {
                r.cancel();
            }
        }
        Incoming::Generate { id, request } => {
            if running.contains_key(&id) {
                return Err((None, invalid(format!("id {id:?} is already in use"))));
            }
            if running.len() >= MAX_RUNNING {
                let message = format!("this connection already has {MAX_RUNNING} requests in progress");
                return Err((Some(id), Error { code: ErrorCode::Busy, message }));
            }
            let (app, tx, name) = (app.clone(), tx.clone(), id.clone());
            let started = blocking(move || {
                app.engine.generate(*request, move |e| {
                    let _ = tx.send(match e {
                        Event::Text(t) => json!({ "type": "text", "id": name, "text": t }),
                        Event::Done(d) => {
                            let mut v = json!(d);
                            v["type"] = "done".into();
                            v["id"] = name.clone().into();
                            v
                        }
                        Event::Error(e) => json!({ "type": "error", "id": name, "error": e }),
                    });
                })
            });
            match started.await {
                Ok(r) => drop(running.insert(id, r)),
                Err(e) => return Err((Some(id), e)),
            }
        }
    }
    Ok(())
}
