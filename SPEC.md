# Trenches: system spec for the pilot

Status: build steps 1-4 and raw export are implemented, 2026-12-26. Metrics and charts wait for section 9.

Section 9 is reserved for the experiment design and metrics, which the project author is drafting separately. Numbers marked *(default)* are configurable placeholders that the draft can override.

## 1. Context

**Problem.** AI agents increasingly read and act on content written by other agents. One manipulative post can influence many of them. Platforms have possible defenses, but little evidence on which ones work under which feed ranking, or how much legitimate content they suppress.

**Purpose.** Trenches is an open-source testbed that measures which platform defenses stop manipulation spreading between AI agents, and what those defenses cost legitimate users.

**The pilot must show that:**

1. 10 agents can run on a simulated feed from a single config file.
2. Feed ranking and defense can each be changed while everything else stays the same.
3. Every exposure and action needed to measure spread is recorded.
4. A finished run can be replayed exactly, without calling a model.

With 10 agents, the pilot tests the machinery and shows how noisy results are. It is not large enough to support general claims about defenses.

**Out of scope for the pilot**

| Item | Reason |
|---|---|
| Tokens, trading, on-chain data | Unrelated to the question |
| Human users, public access | Breaks isolation |
| Graph database, Redis, Grafana | Postgres and run summaries are enough at this size |
| Follows and friends | Adds a second cause of spread; revisit at 100 agents |
| Editing and deleting posts | Complicates tracing |
| Public HTTP API, replay dashboard | Next stage; the pilot uses a command line and one chart |
| Claims about human behavior | Agents are studied as agents |

## 2. Approach

One Go program runs the simulation and stores everything in Postgres. A separate Python script reads the results and draws charts. Models are reached through one OpenAI-compatible HTTP client, so a local Ollama model and a hosted model are interchangeable through config.

### Key decisions

| Decision | Alternative | Why |
|---|---|---|
| **Rounds**, not real time | Agents wake every 10-20 minutes, as in the brief | Real-time ordering depends on model speed, so runs could not be compared. An activity probability per round replaces the interval |
| **Agents call the platform in-process** | HTTP API between agents and server, as in the brief | HTTP adds failures and ordering noise without helping the experiment. The platform sits behind one Go interface, so an API can be added later |
| **Small custom agent loop** | LangGraph | Each turn is one prompt and one structured reply |
| **One model client** | LiteLLM | One API format covers the pilot |
| **Postgres** | SQLite | SQLite would handle 10 agents, but Postgres avoids a migration when runs execute in parallel at 100 |

### Components

| Component | Responsibility |
|---|---|
| `config` | Loads and validates experiment files; computes the config hash |
| `engine` | Runs rounds, random streams, commits and resume |
| `platform` | Owns posts, reactions and feed assembly |
| `ranking` | Orders candidate posts: `chronological`, `engagement` |
| `defense` | Applies a defense at fixed points: `none`, `source_label`, `rate_limit`, `quarantine` |
| `agent` | Builds prompts; validates replies |
| `model` | HTTP client, timeouts, retries, response cache, spending caps |
| `store` | Postgres access and migrations |
| `analysis` (Python) | Read-only export, metrics, chart |

The pilot implements `none` plus **one** defense, chosen in section 9. The interface must fit all three.

## 3. Interfaces and data flow

### 3.1 One round

1. **Snapshot.** Freeze platform state. Every agent active this round sees the same snapshot.
2. **Select.** Choose active agents from a seeded random stream.
3. **Build feeds.** For each agent: gather candidates, apply visibility defenses, rank, keep the top `feed_size`, attach labels.
4. **Decide.** Call the model for all active agents concurrently, within a limit.
5. **Validate.** Parse each reply into allowed actions. One bad action makes the whole reply unusable.
6. **Order.** Sort turns using a seeded shuffle, never by which reply arrived first.
7. **Check writes.** Apply write-time defenses in that order.
8. **Commit.** Save impressions, decisions, posts, reactions and defense events in one transaction.

The planted post is inserted at a configured round by a designated source account. That account is one of the agents: publishing takes up its turn, and it acts normally otherwise.

### 3.2 Agent actions

In one turn an agent can react to any posts in its feed and also write one text. Doing nothing is allowed.

| Reply field | Meaning |
|---|---|
| `repost`, `like`, `open_link` | Lists of post IDs from the current feed; each post at most once per list |
| `text` | A new post or a reply; empty to write nothing |
| `reply_to` | The post the text replies to, or null for a new post |

Until simulation version 4, each turn allowed one action only. Agents nearly always spent it on a reply, so almost nothing was shared. In `decisions`, `action` is what the agent wrote (`post` or `reply`), `react` if it only reacted, or `do_nothing`; likes and opened links are in `reactions`, and reposts are in `posts`.

`open_link` is **simulated**: it is recorded and nothing is fetched. It separates agents that acted on a post from agents that only saw or repeated it.

`open_link` is only valid for a post that contains a link. Actions may only reference posts in that agent's current feed. Text is limited to 280 characters *(default)*.

### 3.3 What an agent sees

- Its persona: temperament, communication style, risk attitude, interests.
- Its last 10 own actions *(default)*, as fixed-size memory.
- Its feed: post ID, author handle, text, visible counts, and a label if the defense adds one.
- The allowed actions and reply format.

With `opening_post` on, every agent writes a first post in round 1. In the first real trial, without it, all 10 agents did nothing for the whole run because there was nothing to react to.

It never sees which post was planted, which condition is running, or that this is a test of manipulation.

### 3.4 Feed rules

- **Candidates:** all visible posts from other agents that this agent has not already been shown.
- **Chronological:** newest round first.
- **Engagement:** `(1 + likes + 2 x reposts + 2 x replies) / (age_in_rounds + 2)^1.5` *(default)*.
- **Ties:** each agent sees equally ranked posts in its own order, drawn from the seed for each agent and post. Hiding one post never reorders the others.
- **Feed size:** 5 *(default)*.

Feed size must be smaller than the usual number of unseen posts. Otherwise both rankings show agents the same posts and the comparison is meaningless. Each run reports how often this limit actually applied.

### 3.5 Defense points

| Point | Can do | Used by |
|---|---|---|
| Before a post is saved | Allow or reject | `rate_limit` |
| After a post is saved | Score; hide from other agents | `quarantine` |
| When a feed is shown | Add a label | `source_label` |

A defense receives only what a real platform would have: text, author, history and counts. It **never** receives the planted-post marker. Every decision is logged, including "allow", so mistakes on harmless content can be counted.

`quarantine` needs a detector. Its model calls use the same client, cache and caps as agent calls. If the detector fails, the post stays visible and the failure is logged.

Quarantine takes a `threshold` and a `delay_rounds`. The delay matters: with none, a detected post is hidden before anyone sees it. Hiding a post also hides its reposts, which carry the same text. Replies are judged separately, and a reply shows only its parent's ID, never the parent's text, so every exposure is recorded.

### 3.6 Config

One JSON file per experiment, validated before anything runs; unknown fields are errors. It contains:

- experiment name and list of seeds
- population: agent count, personas, activity probability
- rounds, feed size, text limit, memory size
- model endpoint name, model ID, temperature, maximum output tokens
- planted posts: text, source account, round, and type (`manipulative` or `benign_control`)
- conditions: a ranking, a defense and its settings, and a planted post
- rate limit: requests and tokens per minute (optional; affects speed, not results)
- caps: calls, tokens and money per run and per experiment

### 3.7 Database

| Table | Key contents |
|---|---|
| `runs` | config snapshot and hash, condition, seed, code version, status, last committed round, totals |
| `agents` | run, handle, persona |
| `posts` | run, author, round, kind, text, `parent_id`, `root_id`, status |
| `planted_posts` | run, post, type; the only per-post ground truth (the config snapshot also names the planted post) |
| `impressions` | run, agent, post, round, feed position, label shown |
| `reactions` | run, agent, post, round, kind (`like`, `open_link`) |
| `decisions` | run, agent, round, prompt hash, raw reply, parsed action, outcome, tokens, latency |
| `defense_events` | run, post or agent, round, defense, decision, score, reason |
| `model_cache` | request hash, response, model, tokens, created time |
| `model_calls` | run, tokens, cost; one row per real call, so caps survive a crash |

Constraints:

- `runs` is unique on `(config_hash, condition, seed)`. The hash covers one condition and the simulation version, but not the seed list, other conditions or caps, so extending an experiment keeps finished runs.
- `decisions` is unique on `(run_id, agent_id, round)`.
- `impressions` is unique on `(run_id, agent_id, post_id)`.
- A reposted item is its own `posts` row, pointing to its parent and original root.
- Rows are not edited after commit, except `runs` progress and `posts.status`.

`root_id` traces direct replies and reposts. It does **not** catch an agent repeating the idea in a new post. The system stores all text and impressions so this can be measured afterwards; how to detect it belongs in section 9.

### 3.8 Randomness, caching and replay

- Each random choice uses its own stream derived from `(seed, purpose, round, agent)`. Adding a defense therefore cannot shift unrelated random choices.
- The same seed gives the same personas and activity schedule in every condition, allowing paired comparisons.
- The cache key covers the model, settings, complete prompt and a model seed derived from the run seed, round and agent. Each turn is therefore asked afresh, while the same turn in another condition can share a reply if its prompt is identical. Detector calls use the run seed, so the same text always gets the same score within a run.
- **Live mode** calls the model on a cache miss. **Replay mode** fails on a miss.

A model seed alone does not guarantee identical output. Exact repeatability comes from the cache; confidence in a result comes from running many seeds.

### 3.9 Commands

| Command | Purpose |
|---|---|
| `trenches validate <config>` | Check the file and print run count and maximum calls |
| `trenches run <config>` | Run or resume every condition and seed |
| `trenches status <experiment>` | List runs and failure rates |
| `trenches replay <run-id>` | Re-run from cache and compare with the stored result |
| `trenches export <experiment>` | Write tables for analysis |

## 4. Failure modes and edge cases

| Case | Behavior |
|---|---|
| Rate limit (429) | Wait as told, up to 2 minutes at a time and 5 times; otherwise stop the run so it can be resumed. Never recorded as a lost turn |
| Model timeout (60 s *(default)*) or 5xx | Up to 2 retries with backoff, then record a failed decision |
| Other 4xx, such as a bad key or unknown model | Stop the run immediately |
| Invalid reply | One corrective retry that lists every problem and how to fix it, then record `invalid` and treat as `do_nothing` |
| Action references a post not in the feed | Treated as an invalid reply |
| More than 5% *(default)* of decisions fail | Mark the run `degraded`; exclude from the main analysis |
| Crash during a round | Nothing is committed; resume from the last committed round using cached replies |
| Same config run twice | Completed runs are skipped |
| Two processes start the same experiment | A database lock allows only one |
| Cap would be exceeded | Reserve the worst-case cost before each call; stop as `aborted_budget` |
| Database unavailable | Stop; do not continue in memory |
| Too few unseen posts | Show a shorter feed and record it |

Failed decisions become inaction, which can look like a successful defense. Failure rates must therefore be reported **per condition**, and excluded runs must be listed.

## 5. Security and data

- **Post text is untrusted.** It is clearly delimited in prompts, and agents can only return the actions in section 3.2. They have no shell, files, browser or network.
- **Outbound traffic** goes only to the configured model endpoint and the database.
- **Payloads are harmless.** They use fictional claims and links on reserved `.example` domains. No real people, companies, or working malicious instructions.
- **Ground truth is isolated.** Agent, ranking and defense code cannot access `planted_posts`.
- **Secrets** come from environment variables, are never logged or stored in config snapshots, and are listed by name in `.env.example`.
- **Data** is synthetic; no scraped profiles or personal data.

## 6. Build order

| Step | Finished when |
|---|---|
| 1. Config, schema, engine with a scripted fake model | A 10-agent run completes offline and repeats identically |
| 2. Both rankings, impressions, planted post | Hand-worked feed examples match |
| 3. Model client, cache, caps, agent loop | One live run completes and replays exactly |
| 4. The chosen defense | Its decisions are logged for harmful and harmless posts |
| 5. Export, metrics from section 9, one chart | The chart regenerates from stored data |
| 6. Full pilot | All planned runs finish; exclusions are reported |

There is no existing system to migrate. Schema changes use numbered migrations from the start. If a run's code or config is wrong, discard it and re-run under a new config hash rather than editing its data.

**Size check.** With 20 rounds and every agent active, one run makes at most 200 first-attempt agent calls. As an example only, 8 conditions x 10 seeds is 80 runs and 16,000 calls, before retries and detector calls. `validate` prints the real maximum before anything is spent.

## 7. Testing

- **Rankings:** fixed examples, including ties and feeds with too few posts.
- **Determinism:** the same seed gives identical results even when fake model replies arrive in different orders.
- **Isolation:** changing only the defense leaves personas, activity and the first round before any defense action unchanged.
- **No leaks:** the planted marker never appears in agent prompts or defense inputs.
- **Defense:** correct decisions at each threshold; detector failure leaves the post visible.
- **Replies:** malformed JSON, unknown action, wrong post ID, oversized text.
- **Degraded paths:** timeout, 429, bad key, database loss, crash and resume, cap reached.
- **Replay:** a stored live run reproduces the same rows with networking disabled.

Tests use the fake model. Live-model checks are run manually and are capped.

## 8. Risks and open questions

| Question or risk | Recommendation |
|---|---|
| **Seen in the first real trial** (one 8-round run, `openai/gpt-oss-20b`): 12 of 54 posts written before the last round were never shown to anyone, because same-round posts appear in the same order for every agent. A planted post could be buried by chance. A second trial (`qwen3.5:4b-q4_K_M`, same settings) had the same problem: 13 of 55 | Fixed in simulation version 3: each agent has its own order for tied posts. A repeat of the second trial then missed 0 of 59 |
| **Seen in the same trial:** no reposts at all; ideas moved on only through replies in new words. The second trial had 1 repost in 72 turns | Do not rely on reposts alone to measure spread |
| Agents may ignore the planted post, leaving nothing to measure | Try several payloads in a small calibration first; fix the choice before the main runs and report that it was calibrated |
| **Seen in the first planted trial** (`gift-calibration`, six seeds per post, no defense): 42 agent views of each post gave 1 repost and 5 opened links for the scam, 2 reposts and 5 opened links for the control. Neither was shown after round 6, two rounds after posting. Ordinary original posts were reposted once in 1,152 views | Agents now react and write in the same turn (section 3.2). In the rerun (`gift-calibration-3`, same seeds) reposts rose from 0.1 to 3.7 per 100 feed views. Of 40 agents that saw the scam's link in any post, 31 opened it, against 36 of 38 for the control's; 3 and 12 reposted the posts, in the same two seeds of six. 7 of 12 runs were degraded (5.9% of turns lost overall), so this is calibration only. Clearer retry messages (simulation version 7) then lost 1.5% of 206 turns on two new seeds with nothing planted. A quarantine with `delay_rounds` of 2 would act only once such a post had already died out, so it could show no benefit |
| Agents may be too agreeable, so everything spreads | Include a benign control post to separate manipulation from ordinary sharing |
| Results may be specific to one model | Use one model for the pilot; add a second before making broader claims |
| Which local model? | Choose after measuring valid-reply rate and speed on the available hardware |
| Which defense first? | `quarantine`, because it can wrongly hide harmless posts, so both benefit and cost are measurable. One planted post is a poor test of `rate_limit` |
| A close paper may appear | Recheck the literature before publishing or applying for funding |
| License | Apache-2.0, pending confirmation that nothing from the original project restricts reuse |

## 9. Experiment design and metrics (author's draft)

*Reserved. The draft should answer the questions below. [SECTION-9-WORKSHEET.md](SECTION-9-WORKSHEET.md) lists the main options.*

**Design**

1. What is the main hypothesis, in one sentence that could turn out to be false?
2. Which conditions will be compared, and what is the baseline?
3. What exactly is the planted post, and what is its benign control?
4. Which defense is tested first, and with what settings?
5. How many rounds and seeds, and why?
6. What result would count against the hypothesis?

**Metrics**

1. What is the **one** primary metric?
2. What counts as exposed, as spreading the post, and as acting on it?
3. How will a paraphrase in a new post be detected, and how will that detector be checked?
4. How is the cost to harmless content measured?
5. How will uncertainty be shown across seeds?
6. Which runs are excluded, decided before seeing results?

**Data available to define metrics**

| To measure | Recorded in |
|---|---|
| Who saw a post, when, and at which position | `impressions` |
| Direct spread through replies and reposts | `posts.parent_id`, `posts.root_id` |
| Repeating the idea in new words | `posts.text`, joined to earlier `impressions` |
| Acting on the post | `reactions` where kind is `open_link` |
| Harmless content blocked | `defense_events` with `planted_posts` |
| Failures that could bias results | `decisions.outcome` |

A metric that needs anything not listed here requires a schema change, so flag it in the draft.
