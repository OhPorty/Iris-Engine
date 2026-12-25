//! Tokenizer, chat template and output grammars for one model.
use anyhow::{Context, Result, anyhow, bail, ensure};
use iris_store::Store;
use llguidance::{Matcher, ParserFactory, api::TopLevelGrammar};
use minijinja::{Environment, ErrorKind, syntax::SyntaxConfig, value::Value as Jinja};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::collections::HashSet;
use tokenizers::Tokenizer;
use toktrie_hf_tokenizers::ByteTokenizer;

/// Names of the files a `.iris` file carries.
pub const TOKENIZER: &str = "tokenizer.json";
pub const CHAT_TEMPLATE: &str = "chat_template.jinja";
pub const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
pub const GENERATION_CONFIG: &str = "generation_config.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Restricts what the model can write.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    /// JSON matching this schema.
    JsonSchema(Json),
    Regex(String),
    /// Exactly one of these strings.
    Choice(Vec<String>),
    /// A grammar in llguidance's Lark dialect.
    Grammar(String),
}

pub struct Text {
    tokenizer: Tokenizer,
    factory: ParserFactory,
    template: Option<Environment<'static>>,
    /// Text of tokens such as `<|im_end|>`, which must not come from players.
    special: Vec<String>,
    /// Tokens that end a reply.
    pub ends: HashSet<u32>,
    bos: String,
    eos: String,
}

impl Text {
    pub fn load(store: &Store, vocab: usize) -> Result<Text> {
        let json = store.attachment(TOKENIZER)?.context("the model file has no tokenizer")?;
        let tokenizer = Tokenizer::from_bytes(&json).map_err(|e| anyhow!("reading the tokenizer: {e}"))?;
        let read = |name: &str| -> Result<Json> {
            Ok(match store.attachment(name)? {
                Some(b) => serde_json::from_slice(&b).with_context(|| format!("reading {name}"))?,
                None => Json::Null,
            })
        };
        let (tc, gc) = (read(TOKENIZER_CONFIG)?, read(GENERATION_CONFIG)?);
        // Written either as "text" or as {"content": "text"}.
        let named = |key: &str| tc[key].as_str().or(tc[key]["content"].as_str()).unwrap_or("").to_string();
        let (bos, eos) = (named("bos_token"), named("eos_token"));

        let mut ends: Vec<u32> = vec![];
        for v in [&gc["eos_token_id"], &store.config()["eos_token_id"]] {
            let ids = v.as_array().cloned().unwrap_or_else(|| vec![v.clone()]);
            ends.extend(ids.iter().filter_map(Json::as_u64).map(|v| v as u32));
        }
        ends.extend(tokenizer.token_to_id(&eos));
        ends.retain(|&t| (t as usize) < tokenizer.get_vocab_size(true));
        let mut seen = HashSet::new();
        ends.retain(|&t| seen.insert(t));
        ensure!(!ends.is_empty(), "the model doesn't say which token ends a reply (eos_token_id)");

        let mut special: Vec<String> = tokenizer
            .get_added_tokens_decoder()
            .into_values()
            .filter(|t| !t.content.trim().is_empty())
            .filter(|t| t.special || (t.content.starts_with("<|") && t.content.ends_with("|>")))
            .map(|t| t.content)
            .collect();
        special.sort();

        let mut bytes = ByteTokenizer::from_tokenizer(tokenizer.clone())?;
        bytes.set_eos_tokens(&ends);
        let env = bytes.into_tok_env(Some(vocab)).context("the tokenizer doesn't fit the model")?;
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();

        let source = match store.attachment(CHAT_TEMPLATE)? {
            Some(b) => Some(String::from_utf8(b)?),
            None => tc["chat_template"].as_str().map(str::to_string),
        };
        let template = source.map(compile_template).transpose()?;
        Ok(Text { tokenizer, factory, template, special, ends: ends.into_iter().collect(), bos, eos })
    }

    /// Tokenizes text. Special tokens written in it are honoured, so only pass trusted text.
    pub fn encode(&self, text: &str, start: bool) -> Result<Vec<u32>> {
        let e = self.tokenizer.encode_fast(text, start).map_err(|e| anyhow!("tokenizing: {e}"))?;
        Ok(e.get_ids().to_vec())
    }

    /// The part of a conversation starting with these messages that is the same whatever the user says next.
    ///
    /// Found by trying a few things a user could say. Formatting only the messages isn't enough: some templates refuse
    /// a conversation without a user, and others format it differently.
    pub fn chat_start(&self, messages: &[Message]) -> Result<Vec<u32>> {
        if messages.last().is_none_or(|m| m.role == "user") {
            return self.chat(messages, false, &Default::default());
        }
        let mut same: Option<Vec<u32>> = None;
        for content in ["a", "The", "7", "(", "\"", "é"] {
            let next = Message { role: "user".into(), content: content.into() };
            let whole = self.chat(&[messages, &[next]].concat(), true, &Default::default())?;
            same = Some(match same {
                None => whole,
                Some(s) => s.into_iter().zip(whole).take_while(|(a, b)| a == b).map(|p| p.0).collect(),
            });
        }
        let same = same.unwrap_or_default();
        ensure!(!same.is_empty(), "this model's chat template puts nothing before the user's message");
        Ok(same)
    }

    /// Formats a conversation with the model's own chat template. Special tokens inside messages are
    /// removed, so text typed by a player can't pose as another role.
    /// `options` are passed on to the template, for settings such as `enable_thinking`.
    pub fn chat(&self, messages: &[Message], reply: bool, options: &serde_json::Map<String, Json>) -> Result<Vec<u32>> {
        let env = self.template.as_ref().context("this model has no chat template; send `prompt` instead")?;
        ensure!(!messages.is_empty(), "messages is empty");
        let clean: Vec<_> = messages
            .iter()
            .map(|m| Jinja::from_pairs([("role", self.clean(&m.role)), ("content", self.clean(&m.content))]))
            .collect();
        let own = [
            ("messages", Jinja::from(clean)),
            ("add_generation_prompt", reply.into()),
            ("bos_token", self.bos.as_str().into()),
            ("eos_token", self.eos.as_str().into()),
        ];
        // The template's own variables can't be replaced.
        let given = options.iter().filter(|(k, _)| !own.iter().any(|(o, _)| o == k));
        let given: Vec<_> = given.map(|(k, v)| (k.as_str(), plain(v))).collect();
        let context = Jinja::from_pairs(given.into_iter().chain(own));
        let text = env.get_template("chat")?.render(context).context("applying the chat template")?;
        self.encode(&text, false)
    }

    fn clean(&self, text: &str) -> String {
        let mut text = text.to_string();
        // Repeated because removing one token can join the pieces of another.
        while let Some(s) = self.special.iter().find(|s| text.contains(s.as_str())) {
            text = text.replace(s.as_str(), "");
        }
        text
    }

    /// The bytes a token adds to the reply. Special tokens add nothing.
    pub fn bytes(&self, token: u32) -> &[u8] {
        let b = self.factory.tok_env().tok_trie().token(token);
        if b.first() == Some(&toktrie_marker()) { &[] } else { b }
    }

    pub fn matcher(&self, format: &Format) -> Result<Matcher> {
        let grammar = match format {
            Format::JsonSchema(s) => {
                let mut s = s.clone();
                // One line with a space after commas and colons, unless the schema says otherwise. Models are used
                // to this. Leaving the spaces out makes them start texts with stray symbols.
                if let Some(o) = s.as_object_mut() {
                    o.entry("x-guidance").or_insert_with(|| {
                        serde_json::json!({ "whitespace_flexible": false, "item_separator": ", ", "key_separator": ": " })
                    });
                }
                TopLevelGrammar::from_json_schema(s)
            }
            Format::Regex(r) => TopLevelGrammar::from_regex(r),
            Format::Grammar(g) => TopLevelGrammar::from_lark(g.clone()),
            Format::Choice(c) => {
                ensure!(!c.is_empty() && c.iter().all(|s| !s.is_empty()), "choice needs at least one non-empty string");
                let quoted = c.iter().map(serde_json::to_string).collect::<Result<Vec<_>, _>>()?;
                TopLevelGrammar::from_lark(format!("start: {}", quoted.join(" | ")))
            }
        };
        let m = Matcher::new(self.factory.create_parser(grammar));
        if let Some(e) = m.get_error() {
            bail!("invalid output format: {e}");
        }
        Ok(m)
    }
}

/// First byte llguidance gives special tokens; it never appears in UTF-8.
fn toktrie_marker() -> u8 {
    0xFF
}

/// Template options are simple values; anything else is passed as text.
fn plain(v: &Json) -> Jinja {
    match v {
        Json::Null => Jinja::from(()),
        Json::Bool(b) => (*b).into(),
        Json::Number(n) => n.as_i64().map_or_else(|| n.as_f64().unwrap_or(0.0).into(), Jinja::from),
        Json::String(s) => s.as_str().into(),
        other => other.to_string().into(),
    }
}

fn compile_template(source: String) -> Result<Environment<'static>> {
    // Marks the model's own words for training; it has no effect on the text and isn't standard Jinja.
    let mut source = source;
    for name in ["generation", "endgeneration"] {
        for (open, close) in [("{%-", "-%}"), ("{%-", "%}"), ("{%", "-%}"), ("{%", "%}")] {
            // An empty comment with the same dashes trims whitespace the same way.
            let comment = format!("{}{}", open.replace('%', "#"), close.replace('%', "#"));
            source = source.replace(&format!("{open} {name} {close}"), &comment);
        }
    }
    let mut env = Environment::new();
    // The whitespace rules Hugging Face uses.
    env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<Jinja, minijinja::Error> {
        Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_template_owned("chat", source).context("reading the chat template")?;
    Ok(env)
}
