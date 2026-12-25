//! Talks to a real server over the network, as a game would.
use futures_util::{SinkExt, StreamExt};
use iris_runtime::{Config, Registry};
use iris_server::{ServerConfig, serve};
use iris_testkit::{EXAMPLE_ARCHITECTURE, ExampleDecoder, TempDir, tiny_model};
use serde_json::{Value, json};
use std::{net::SocketAddr, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    time::timeout,
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{Message, client::IntoClientRequest},
};

const TOKEN: &str = "correct-horse-battery";

struct Server {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<anyhow::Result<()>>,
    _dir: TempDir,
}

impl Server {
    async fn start(token: Option<&str>) -> Server {
        let dir = TempDir::new().unwrap();
        tiny_model(&dir.0.join("tiny.iris"), 7).unwrap();
        let engine =
            Config { models: dir.0.clone(), cache: dir.0.join("cache"), ctx: 512, hot_idle: 0.2, ..Default::default() };
        let config = ServerConfig { token: token.map(Into::into), engine, ..Default::default() };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        let registry = Registry::new().with(EXAMPLE_ARCHITECTURE, ExampleDecoder);
        let task = tokio::spawn(serve(registry, config, listener, async { drop(stopped.await) }));
        Server { addr, stop: Some(stop), task, _dir: dir }
    }

    async fn http(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        extra: &str,
        body: Option<Value>,
    ) -> (u16, Value) {
        let body = body.map_or(String::new(), |b| b.to_string());
        let auth = token.map_or(String::new(), |t| format!("Authorization: Bearer {t}\r\n"));
        let kind = if body.is_empty() { "" } else { "Content-Type: application/json\r\n" };
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n{auth}{kind}{extra}Content-Length: {}\r\n\r\n",
            self.addr,
            body.len()
        );
        let mut s = TcpStream::connect(self.addr).await.unwrap();
        s.write_all((head + &body).as_bytes()).await.unwrap();
        let mut out = String::new();
        timeout(Duration::from_secs(30), s.read_to_string(&mut out)).await.unwrap().unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap_or(Value::String(body.into())))
    }

    async fn ws(&self, token: Option<&str>) -> Result<Client, tokio_tungstenite::tungstenite::Error> {
        let mut r = format!("ws://{}/v1/ws", self.addr).into_client_request().unwrap();
        if let Some(t) = token {
            r.headers_mut().insert("Authorization", format!("Bearer {t}").parse().unwrap());
        }
        Ok(Client(connect_async(r).await?.0))
    }

    async fn model(&self) -> Value {
        self.http("GET", "/v1/models", Some(TOKEN), "", None).await.1["models"][0].clone()
    }
}

struct Client(WebSocketStream<MaybeTlsStream<TcpStream>>);

impl Client {
    async fn send(&mut self, v: Value) {
        self.0.send(Message::text(v.to_string())).await.unwrap();
    }

    async fn next(&mut self) -> Value {
        loop {
            let m = timeout(Duration::from_secs(30), self.0.next()).await.unwrap().unwrap().unwrap();
            if let Message::Text(t) = m {
                return serde_json::from_str(&t).unwrap();
            }
        }
    }
}

fn generate(id: &str, max: usize) -> Value {
    json!({ "type": "generate", "id": id, "model": "tiny", "prompt": "Hello there", "max_tokens": max,
            "format": { "regex": "[a-z ]{450}" } })
}

#[tokio::test(flavor = "multi_thread")]
async fn streams_several_requests_on_one_connection() {
    let s = Server::start(Some(TOKEN)).await;
    let mut c = s.ws(Some(TOKEN)).await.unwrap();
    c.send(json!({ "type": "open", "model": "tiny" })).await;
    while c.next().await["state"] != "ready" {}
    c.send(generate("a", 30)).await;
    c.send(generate("b", 30)).await;
    c.send(generate("long", 450)).await;
    c.send(generate("long", 5)).await; // duplicate id
    let (mut text, mut done, mut duplicate) = (String::new(), 0, false);
    while done < 3 {
        let m = c.next().await;
        match (m["type"].as_str().unwrap(), m["id"].as_str()) {
            ("text", Some("a")) => text += m["text"].as_str().unwrap(),
            ("text", Some("long")) => c.send(json!({ "type": "cancel", "id": "long" })).await,
            ("text", _) => {}
            ("error", None) => duplicate = true,
            ("done", Some("long")) => (assert_eq!(m["reason"], "cancelled"), done += 1).1,
            ("done", Some(_)) => (assert_eq!(m["output_tokens"], 30), done += 1).1,
            other => panic!("unexpected {other:?}: {m}"),
        }
    }
    assert!(duplicate);
    assert_eq!(text.len(), 30);
    c.send(json!({ "type": "dance" })).await;
    assert_eq!(c.next().await["error"]["code"], "invalid");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lost_client_releases_everything() {
    let s = Server::start(Some(TOKEN)).await;
    let mut c = s.ws(Some(TOKEN)).await.unwrap();
    c.send(json!({ "type": "open", "model": "tiny" })).await;
    while c.next().await["state"] != "ready" {}
    c.send(generate("x", 450)).await;
    while c.next().await["type"] != "text" {}
    assert_eq!((s.model().await["leases"].clone(), s.model().await["state"].clone()), (json!(1), json!("ready")));
    drop(c); // no goodbye, like a crash
    tokio::time::sleep(Duration::from_millis(800)).await;
    let m = s.model().await;
    assert_eq!((&m["leases"], &m["running"], &m["state"]), (&json!(0), &json!(0), &json!("warm")), "{m}");
}

#[tokio::test(flavor = "multi_thread")]
async fn http_covers_the_basics() {
    let s = Server::start(Some(TOKEN)).await;
    let call = |method: &'static str, path: &'static str, body| s.http(method, path, Some(TOKEN), "", body);
    let bake = json!({ "name": "greeter", "prompt": "You greet travellers at the gate. " });
    let (code, v) = call("POST", "/v1/models/tiny/prefixes", Some(bake)).await;
    assert_eq!((code, &v["tokens"]), (200, &json!(34)), "{v}");
    let ask =
        json!({ "model": "tiny", "prefix": "greeter", "prompt": "Hi", "format": { "choice": ["welcome", "go away"] } });
    let (code, v) = call("POST", "/v1/generate", Some(ask)).await;
    assert_eq!((code, &v["cached_tokens"], &v["reason"]), (200, &json!(34), &json!("stop")), "{v}");
    assert!(v["text"] == "welcome" || v["text"] == "go away", "{v}");
    assert_eq!(s.model().await["prefixes"], json!(["greeter"]));
    assert_eq!(call("DELETE", "/v1/models/tiny/prefixes/greeter", None).await.0, 204);
    assert_eq!(call("DELETE", "/v1/models/tiny/prefixes/greeter", None).await.0, 404);
    assert_eq!(call("POST", "/v1/models/tiny/prewarm", None).await.0, 202);
    assert_eq!(call("POST", "/v1/models/tiny/unload", None).await.0, 204);
    assert_eq!(s.model().await["state"], "cold");
    let (code, v) = call("POST", "/v1/generate", Some(json!({ "model": "nope", "prompt": "x" }))).await;
    assert_eq!((code, &v["error"]["code"]), (404, &json!("not_found")));
}

#[tokio::test(flavor = "multi_thread")]
async fn strangers_are_kept_out() {
    let s = Server::start(Some(TOKEN)).await;
    for token in [None, Some("wrong"), Some("correct-horse-batterz")] {
        assert_eq!(s.http("GET", "/v1/models", token, "", None).await.0, 401);
        assert!(s.ws(token).await.is_err());
    }
    assert_eq!(s.http("GET", "/health", None, "", None).await.0, 200);

    let open = Server::start(None).await;
    assert_eq!(open.http("GET", "/v1/models", None, "", None).await.0, 200);
    let from_a_web_page = "Origin: https://evil.example\r\n";
    assert_eq!(open.http("GET", "/v1/models", None, from_a_web_page, None).await.0, 401);

    let listener = TcpListener::bind("0.0.0.0:0").await.unwrap();
    let e = serve(Registry::new(), ServerConfig::default(), listener, async {}).await.unwrap_err();
    assert!(e.to_string().contains("IRIS_TOKEN"), "{e}");
}

#[tokio::test(flavor = "multi_thread")]
async fn shuts_down_with_clients_connected() {
    let mut s = Server::start(Some(TOKEN)).await;
    let mut c = s.ws(Some(TOKEN)).await.unwrap();
    c.send(generate("x", 450)).await;
    while c.next().await["type"] != "text" {}
    s.stop.take().unwrap().send(()).unwrap();
    timeout(Duration::from_secs(10), &mut s.task).await.expect("shutdown hung").unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn trials_run_and_find_broken_rules() {
    let dir = TempDir::new().unwrap();
    for (name, seed) in [("a", 7), ("b", 8)] {
        tiny_model(&dir.0.join(format!("{name}.iris")), seed).unwrap();
    }
    let trial = json!({
        "instructions": ["Pick a number.", "Any will do."],
        "format": { "json_schema": {
            "type": "object", "additionalProperties": false, "required": ["n", "size"],
            "properties": { "n": { "type": "integer", "minimum": 10, "maximum": 99 }, "size": { "enum": ["big", "small"] } },
        } },
        "settings": { "max_tokens": 60 },
        "runs": 2,
        "checks": [{ "field": "n", "min": 10 }],
        "cases": [{ "input": "Now." }, { "input": "Again.", "checks": [{ "field": "n", "max": 5 }] }],
    });
    let config = Config { models: dir.0.clone(), cache: dir.0.join("cache"), ctx: 1024, ..Default::default() };
    let registry = Registry::new().with(EXAMPLE_ARCHITECTURE, ExampleDecoder);
    let report = tokio::task::spawn_blocking(move || {
        let engine = iris_runtime::Engine::start(None, registry, config).unwrap();
        iris_server::run_trial(&engine, &iris_server::Trial::read(&trial.to_string()).unwrap()).unwrap()
    });
    let report = report.await.unwrap();
    assert!(report["instructions"].as_str().unwrap().contains("Any will do.\n\nAnswer with JSON"));
    let results = report["results"].as_array().unwrap();
    assert_eq!(results.len(), 8, "2 models, 2 cases, 2 runs");
    for r in results {
        // The format can't be broken, so only the impossible rule of the second case is.
        let broken = r["problems"].as_array().unwrap();
        assert_eq!(broken.len(), (r["case"] == 2) as usize, "{r}");
        assert!(broken.iter().all(|p| p.as_str().unwrap().ends_with("above 5")), "{r}");
    }
}
