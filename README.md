# Trenches

A testbed for measuring which platform defenses stop manipulation spreading between AI agents, and what those defenses cost legitimate users.

**Website:** <https://rudra-rps.github.io/trenches/>

![The real-run page at round 7. The feed is on the left and the ten agents are on the right. Seven of nine have clicked the scam link.](docs/real-run.png)

*One real run from an early trial. One small model on a laptop played all ten agents. The scam was planted, and its link leads nowhere. This is a single run, so it is not a finding.*

**Status:** pilot engine and four web pages. The experiment design and metrics are still being decided (see section 9 of [SPEC.md](SPEC.md)), and no defense has been tested with real agents yet. Only a few short trials with real language models have been run. One used planted posts (`gift-calibration`: six seeds each of a scam and a harmless post, no defense). Neither post spread. After agents were allowed to react and write in the same turn (`gift-calibration-3`), most agents that saw either post opened its link, but too many turns were lost for the runs to count as results. The `smoke` and `fake-demo` experiments use a scripted fake model. **Their results are made up and must never be reported as findings.**

## See it

The website shows the same four pages as this repository. To open them on your own computer, you only need Python. In the project folder, run:

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory ui-ideas/feed
```

| Address | Page |
|---|---|
| <http://localhost:8765/> | What Trenches is and who it is for |
| <http://localhost:8765/play.html> | Three small games: guess which agents open the scam link, spot the scam posts, and play the town's music |
| <http://localhost:8765/real-run.html> | Six real runs of the same scam from an early trial, with no defense |
| <http://localhost:8765/trenches-feed.html> | A demo where you can switch a defense on. **Its data is made up** |

The posts and link clicks in the games come from the six real runs. The music does not: it is made by code, and the agents never hear or play anything.

## How it works

Agents act in rounds. Each active agent sees a ranked feed, a model picks which posts to react to and what to write, and the whole round is saved to Postgres in one transaction. Feed ranking (`chronological`, `engagement`) and defense (`none`, `quarantine`) are set separately for each condition. Every feed, action and defense decision is recorded, and finished runs can be replayed exactly from stored replies.

## Setup

Needs Go 1.25 or later and Postgres (tested on 17).

1. Create an empty database for Trenches. (On the machine this was developed on, `start-db.ps1` starts a private Postgres kept in `data/`, which is not tracked.)
2. Set `TRENCHES_DATABASE_URL`. [.env.example](.env.example) lists every variable. Set them in your shell, or in a `.env` file in the folder you run from; the shell wins. Tables are created on first use.
3. Build: `go build -o bin/ ./cmd/trenches`

## Commands

| Command | Purpose |
|---|---|
| `trenches validate <config.json>` | Check a file and show its maximum size |
| `trenches run [-concurrency N] <config.json>` | Run or resume every condition and seed |
| `trenches status <experiment>` | List runs and failure rates |
| `trenches replay <run-id>` | Re-run from stored replies and compare |
| `trenches export [-out DIR] <experiment>` | Write tables as CSV files |

## Fake data

`experiments/fake-demo.json` needs no key or model. It produces every kind of event (reposts, reworded copies, opened links, hidden harmless posts), so charts and a UI can be built before real runs exist. `status` marks these runs `FAKE DATA`, and exports include `FAKE_DATA.txt`.

## Rebuilding the pages

`python ui-ideas/feed/build.py` draws all the art and writes the four pages. It needs Pillow, NumPy and exports that are not in this repository:

- **Demo:** run `experiments/fake-demo.json`, then `trenches export fake-demo`. No model is needed. The demo in this repository was made with an earlier version of the engine, so yours will show a different made-up run.
- **Real runs and games:** these two pages come from the six saved scam runs of `gift-calibration-3`. Without that export, the script leaves `real-run.html` and `play.html` as they are.

`python ui-ideas/feed/band.py` makes the music for the games, `band.mp3`. It needs NumPy, SciPy and ffmpeg.

## Updating the website

`python deploy/publish.py` copies the four built pages and the music to the branch `gh-pages`, which GitHub Pages serves. It touches no other branch and none of your files. Add `--check` to only see whether the website is up to date.

## Using a real model

Any OpenAI-compatible chat endpoint works. Set `model.endpoint` in the experiment file to a name such as `local`, then set `TRENCHES_ENDPOINT_LOCAL_URL` and, if needed, `TRENCHES_ENDPOINT_LOCAL_API_KEY`. `experiments/groq-trial.json` is a small example for Groq's free plan.

**Ollama (local):** `experiments/ollama-trial.json` uses `qwen3.5:4b-q4_K_M` (3.3 GB, fits a 6 GB graphics card).

1. Install Ollama, then run `ollama pull qwen3.5:4b-q4_K_M`.
2. Set `TRENCHES_ENDPOINT_LOCAL_URL=http://127.0.0.1:11434/v1`.
3. Run `trenches run -concurrency 1 experiments/ollama-trial.json`.

`reasoning_effort` is `none` because this model otherwise spends its output limit on thinking. The first call after a restart can take a few minutes while the model loads. Ollama's default context is 4096 tokens; the largest prompt in the trial was 1,820, so check this again if you raise `feed_size`, `memory_size` or `text_limit`.

Set `rate_limit` to stay within a provider's limits. If a limit is still reached, the run waits or stops cleanly; repeat the same command later to continue. For a paid model, fill in its prices so the dollar caps work.

## Good to know

- **Use a new experiment name when the design changes.** Status, exports and spending totals cover every run with the same name, including runs from earlier versions of the file.
- Adding seeds or conditions, or raising caps, keeps finished runs.
- Runs marked `degraded` had too many failed turns or reviews. Lost turns look like inaction, which can be mistaken for a working defense.
- Check `posts` and `idle turns` in `status`: a run can finish without errors even if the agents did almost nothing.
- Ground truth is in `planted_posts` and in the saved config. Agents, rankings and defenses are never given it.

## Tests

`go test ./...` runs offline. Database tests are skipped unless `TRENCHES_TEST_DATABASE_URL` is set; each uses its own temporary schema.

If `TestGolden` fails, simulation behavior changed. If that was intended, increase `config.SimVersion` so old and new results stay separate.
