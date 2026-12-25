# Iris protocol, version 1

Everything is JSON over HTTP or WebSocket. Unless the server was started without a token, send
`Authorization: Bearer <token>` with every request, including the one that opens the WebSocket.

Within version 1, fields and message types may be added. Ignore any you don't know.

## WebSocket: `/v1/ws`

Best for games: one connection carries any number of requests at once and streams their text. Send and receive one JSON
object per text message, up to 2 MB. The server pings every 10 seconds and drops clients silent for 30; WebSocket
libraries, including Unreal's, answer pings by themselves.

**Everything a connection started ends when it closes.** A crashed game can't leave a model loaded.

### You send

`open` loads a model and keeps it loaded until `close` or the connection ends. Send it as early as you can, for example
when a menu starts to open or a level loads, and not when the first request is due.

```json
{"type": "open", "model": "small"}
{"type": "close", "model": "small"}
```

`generate` starts a request. `id` is yours to choose and must not be in use on this connection. The model loads by itself
if it has to.

```json
{"type": "generate", "id": "42", "model": "small", "prefix": "event-rules",
 "prompt": "Zone: harbour. Players: 4. Last event: storm.\nNext event:", "max_tokens": 80, "stop": ["\n"]}
```

`cancel` stops a request. It still ends with `done`.

```json
{"type": "cancel", "id": "42"}
```

### You receive

```json
{"type": "model", "model": "small", "state": "ready", "error": null}
{"type": "text", "id": "42", "text": " A smuggler's"}
{"type": "done", "id": "42", "reason": "stop", "prompt_tokens": 412, "cached_tokens": 400, "output_tokens": 31,
  "forced_tokens": 0, "guessed_tokens": 0, "first_token_ms": 14.2, "total_ms": 371.0}
{"type": "error", "id": "42", "error": {"code": "busy", "message": "256 requests are already waiting"}}
```

- `model` arrives for models you opened, once right away and again on every change. States: `cold` (on disk), `warm` (in
  system memory), `loading`, `ready`. `error` says why loading failed.
- `text` always holds whole characters. Join the pieces in order.
- `forced_tokens` were dictated by the format, and `guessed_tokens` were guessed right with extra layers (MTP) or fewer loops. Both save time.
- Each request ends with exactly one `done` or `error`. Text received before either is valid.
- `error` with a null `id` is about a message that doesn't belong to a running request.

| `reason` | Meaning |
|---|---|
| `stop` | The model finished, met a stop string, or completed the format |
| `length` | `max_tokens` or the context limit was reached. JSON may be incomplete |
| `cancelled` | You cancelled it |
| `deadline` | `deadline_ms` ran out |

| `code` | Meaning |
|---|---|
| `invalid` | The request is wrong; retrying won't help |
| `too_long` | The prompt doesn't fit the model's context; see `ctx` in the README |
| `not_found` | No such model or prefix |
| `busy` | Too many requests are waiting; try again shortly |
| `unloaded` | The model was unloaded or replaced meanwhile |
| `internal` | Something went wrong on the server |

## Request fields

| Field | Default | |
|---|---|---|
| `model` | required | File name without `.iris` |
| `prompt` | | Raw text. Special tokens in it count, so **don't put player text here unchecked** |
| `messages` | | Instead of `prompt`: `[{"role": "user", "content": "..."}]`, formatted by the model's chat template. Special tokens inside are removed, so player text can't pose as another role |
| `prefix` | none | Name of a baked prompt to put before `prompt` |
| `max_tokens` | 256 | |
| `stop` | `[]` | Strings that end the reply. They are not included in it |
| `format` | none | See below |
| `temperature` | 0.7 | 0 always picks the likeliest token |
| `top_p` | 0.95 | |
| `top_k` | 0 (off) | |
| `min_p` | 0 (off) | |
| `repetition_penalty` | 1 (off) | |
| `seed` | random | Fixes the random choices. Replies can still differ slightly when requests share a batch |
| `priority` | 0 | Higher goes first |
| `deadline_ms` | none | Stop after this long and keep what was written |
| `loops` | the model's maximum | Passes, for looped models. Fewer are faster and less accurate |
| `template` | none | Options for the model's chat template, for use with `messages`: `{"enable_thinking": false}`. Which ones exist depends on the model. With a `format`, `enable_thinking` is false unless you set it, because a reply in a fixed format has no room for thinking |

### Formats

```json
{"format": {"choice": ["attack", "flee", "talk"]}}
{"format": {"json_schema": {"type": "object", "properties": {"price": {"type": "integer"}}, "required": ["price"]}}}
{"format": {"regex": "[A-Z][a-z]+"}}
{"format": {"grammar": "start: \"yes\" | \"no\""}}
```

JSON comes on one line. The format only limits what the model can write; the model doesn't see it. **Describe the format in your
instructions too**, for example by including the schema, or results will fit it less sensibly. Add `"additionalProperties": false` to objects, and `maxLength` to strings
that must stay short. A format controls the shape of a reply, not its sense: check prices and names in your game code.
Grammars use [llguidance's Lark syntax](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md).

## HTTP

| | |
|---|---|
| `POST /v1/generate` | Same fields. Returns the `done` fields plus `text` once finished. Hanging up cancels it |
| `GET /v1/models` | Every model: `name`, `state`, `bytes`, `spilled` (bytes in system memory for lack of VRAM), `ctx` and `seqs` (longest conversation in tokens and most at once; null unless loaded), `leases`, `running`, `waiting`, `prefixes`, `error` |
| `POST /v1/models/{model}/prewarm` | Starts loading. Body `{"level": "warm"}` stops at system memory |
| `POST /v1/models/{model}/unload` | Frees it now. Its requests end with `unloaded` |
| `POST /v1/models/{model}/prefixes` | Bakes a prompt: `{"name": "event-rules", "prompt": "..."}`, or `messages`. Returns when done |
| `DELETE /v1/models/{model}/prefixes/{name}` | Deletes it |
| `GET /health` | `ok`. Needs no token |

Failures have an HTTP error status and the body `{"error": {"code": "...", "message": "..."}}`.

## Reusing prompts

Iris finds the longest start of your prompt that it has already processed and skips it, so **put what stays the same
first**: rules, then reference data, then the current situation, then the request itself. Follow-ups in a conversation are fast
without any setup, as long as you resend it unchanged.

Bake the parts that are always the same. A baked prompt is saved to disk and survives restarts. It has to be baked again
if the model file is replaced. With `messages`, bake the first messages, usually the system message, and send them unchanged at the start of
each request; there is no need to name the prefix. Iris bakes everything up to where the user's words begin.

**Models with linear attention** can't go back to an earlier point. A conversation continues for free if you resend it unchanged
and add to its end, but a prompt that shares only the beginning starts over. For those, bake the shared beginning.
