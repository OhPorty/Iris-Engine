# Trying out a feature

Before you build a feature, find out whether a model can do its job. Describe the feature in one JSON file and run it with the
server program you made for your model:

```sh
<your server> try trials/loot.json config.json
<your server> try trials/loot.json config.json --save results.json
```

It loads each model, sends every sample request a few times, checks the results and prints a comparison:

```
model                followed  different   first word   finished  tokens/s
```

- **followed:** results that were complete and passed every check.
- **different:** how varied the repeats were. Low is good for decisions and bad for creative content.
- **first word / finished:** typical waiting times, without loading the model.

**No check can tell whether a result is any good.** Read some. The numbers only save you from reading the broken ones.

It runs the engine itself, so stop a server that is using the same GPU first, or both will be short of memory.

## The file

```json
{
  "instructions": ["You choose the weather for a sailing game.", "Storms are rare. Wind is in knots."],
  "format": {"json_schema": {"type": "object", "additionalProperties": false, "required": ["sky", "wind"],
    "properties": {"sky": {"enum": ["clear", "cloud", "storm"]}, "wind": {"type": "integer", "minimum": 0, "maximum": 60}}}},
  "settings": {"temperature": 0.7, "max_tokens": 60},
  "runs": 5,
  "checks": [{"field": "wind", "max": 60}],
  "cases": [
    {"input": "Season: summer. Yesterday: clear."},
    {"input": "Season: winter. A storm warning is active.", "checks": [{"field": "sky", "equals": "storm"}, {"field": "wind", "min": 30}]}
  ]
}
```

| Field | |
|---|---|
| `instructions` | What stays the same for every request. A string or a list of lines |
| `format` | As in [PROTOCOL.md](PROTOCOL.md#formats). Leave it out for plain text |
| `show_format` | `true` by default: adds the JSON schema to the instructions. The exact text is printed, so your game can send the same |
| `settings` | `max_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `stop`, `loops`, `deadline_ms`, `template` |
| `runs` | Repeats of each case, 3 by default. The seeds are fixed, so a trial can be repeated |
| `models` | Which models to compare. All of them if left out |
| `cases` | Sample requests: `input`, and `checks` for that case only |
| `checks` | Rules for every result |

A check names a `field` and one or more conditions. `reward.gold` is a field inside another, `items.*.name` is that field in every
entry of a list, and without `field` the check is about the whole result.

| Condition | Holds if the field |
|---|---|
| `min`, `max` | is a number within this limit. The limit can be another field: `{"field": "sell_price", "max": "buy_price"}` |
| `equals`, `one_of` | is exactly this, or one of these |
| `contains`, `excludes` | mentions this text, or none of these texts. Upper and lower case don't matter |
| `min_length`, `max_length` | has this many characters, or entries if it is a list |

## Getting better results

- **Write every rule you check into the instructions.** The model can't follow a price limit it was never told about.
- **Let the format do what it can.** `enum`, `minimum` and `maxLength` can't be broken. Checks are for what depends on the case.
- **Put a short `reason` field first** when the model has to decide something. What it writes there guides what follows.
- **Leave room.** Texts that hit `maxLength` stop in the middle of a word, and the checks don't notice. Say in the instructions how many
  words you want, and set `maxLength` to about twice that.
- **Say what a field means,** not only its limits. Explaining who pays `sell_price` in `trials/loot.json` took one model from 44 to 60 of 60.
- **Do the arithmetic and the balancing in your game.** Models are good at names, descriptions and picking from a list, and unreliable
  with numbers. Use what the model returns as input to your own rules.
- **Run enough repeats before trusting a difference.** With 9 results, one more or less is luck. Use 50 or more to compare models.
- **Try a larger model** if results follow the format but make no sense.
