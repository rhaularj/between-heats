# Between Heats

A study agent for Chloe Nguyen, a nursing student and varsity swimmer. It turns her own course notes into 5-question study sets and sends them on Telegram during gaps in her calendar: team bus rides and the waits between races at meets. It never sends during practice, warm-ups, races, shifts, lectures or sleep.

She can also ask her notes a question (`/ask`) and get a short answer that comes only from her notes, with page numbers.

It costs $0. It uses NVIDIA's free model API (build.nvidia.com), a Telegram bot, Python and SQLite.

## How it works

```
notes.pdf -> ingest.py   -> pages table (one row per page)
          -> generate.py -> writer model drafts questions
                         -> check 1 (code): the quote must appear on the cited page
                         -> check 2 (checker model): the page must support the answer
                         -> question bank (only questions that pass both checks)
chloe.ics -> gaps.py     -> send times (bus rides + meet days, minus blocked events and sleep)
          -> bot.py / replay.py -> 5-question sets -> answers -> study.py (3-box repeats, weak spots)
pages     -> rag.py      -> ~90-word passages, embedded once (chunks table)
/ask      -> rag.py      -> embed the question, take the 3 closest passages
                         -> below the score threshold: "your notes don't cover that" (no model call)
                         -> answer model replies from those passages only, citing pages
                         -> checker model confirms every fact is in them, or she sees the passages instead
```

AI runs in `generate.py` (building the bank) and `rag.py` (`/ask`). A 10-page notes file takes about 10 requests to build the bank and one embedding call to index, and every reply is cached in `data/cache/`, so re-runs are free. Answering set questions makes no AI calls; each `/ask` makes one embedding call and two chat calls (about 7-10 s).

| Job | Model (NVIDIA free endpoint) | Backup | Why |
|---|---|---|---|
| Write questions | `nvidia/nemotron-3-ultra-550b-a55b` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Largest free reasoning model; the backup is fast and can also read images (for handwriting later) |
| Fact-check questions and `/ask` answers | `nvidia/nemotron-3.5-lightning-30b-a3b` | `nvidia/nemotron-3.5-super-vl-120b-a12b`, then `moonshotai/kimi-k3.1-pro` | A different, much smaller model than the writer. It answered in 2-7 s and judged true and false answers correctly in testing. |
| Answer `/ask` questions | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `nvidia/nemotron-3-ultra-550b-a55b` | Fast enough for a chat reply; Ultra is the backup |
| Find passages for `/ask` | `nvidia/nemotron-3.5-embed-1b` | none | Free embedding endpoint, about 0.5 s per call. `nvidia/nemotron-3.5-embed-8b` also works but wasn't needed for 10 pages. |

Choosing the checker: models from other companies would be more independent, but on NVIDIA's free tier `mistralai/mistral-large-4-1t-a52b`, `moonshotai/kimi-k3.1-pro`, `google/gemma-4-31b-it`, `z-ai/glm-5.3-flash` and `stepfun-ai/step-5-preview` timed out when several requests ran at once. The quote check (code, no model) is the part that doesn't depend on any model.

The 5 page groups run in parallel. With all models working, building the bank from 10 pages takes about 20 seconds when the writer's replies are cached, and about 2 minutes without the cache.

Models and all calendar rules are set in `config.toml`. To see every model your key can use: `curl -H "Authorization: Bearer $NVIDIA_API_KEY" https://integrate.api.nvidia.com/v1/models`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # macOS/Linux: .venv/bin/pip
cp .env.example .env                              # then fill in the keys below
```

- `NVIDIA_API_KEY`: sign in at https://build.nvidia.com, open any model and click "Get API Key" (free for prototyping)
- `TELEGRAM_BOT_TOKEN`: message @BotFather on Telegram, send `/newbot`
- `TELEGRAM_CHAT_ID`: start the bot, send `/start`, and copy the number it replies with

## Run it

```bash
python ingest.py data/notes.pdf     # store the notes, page by page, and index them for /ask
python generate.py                  # build and check the question bank (uses the NVIDIA API)
python gaps.py                      # print the send times found in data/chloe.ics
python replay.py                    # replay Oct 23-26 in the terminal (add --auto to simulate answers)
python ask.py "why does DKA cause deep breathing?"   # ask the notes (add --passages to see what was found)
python bot.py                       # Telegram bot; send /replay to play the weekend at your own pace
```

`python rag.py` rebuilds the `/ask` index on its own, for example after changing the embedding model or `chunk_words`.

Telegram commands: `/now` sends a set right away, `/weak` lists weak spots, `/replay` plays the weekend on a fake clock, and `/ask <question>` answers from the notes. After a wrong answer, an "Explain with my notes" button runs the same grounded answer for that question.

## Evaluation (definition of done)

| Check | How |
|---|---|
| 1. Sets land in gaps | `python replay.py --auto`, then `python eval.py sends` (separate audit of every send time) |
| 2. At least 95% of questions grounded | `python eval.py review`, mark each row y/n in `eval/out/review_sheet.csv`, then `python eval.py score` |
| 3. The repeat loop works | `python eval.py sends` (missed questions that came back later) |
| 4. $0 spent | all models are free build.nvidia.com endpoints; no payment method is attached to the key |
| 5. `/ask` finds the right page and refuses off-topic questions | `python eval.py retrieval` on 22 hand-labelled questions and 6 off-topic ones (target: the right page in the top 3 for at least 90%, and every off-topic question turned away) |

`/ask` retrieval result with `nemotron-3.5-embed-1b`: the right page first for 21 of 22 questions and in the top 3 for 22 of 22 (MRR 0.97), and 6 of 6 off-topic questions turned away. On-topic questions scored 0.27 or higher and off-topic ones 0.15 or lower, so `min_score = 0.20` sits between them.

Run the tests (no keys or network needed): `python -m pytest -q`

## Test data

- `data/notes.pdf`: 10 pages of original sample pathophysiology notes (Ch. 7 fluid and electrolytes, Ch. 8 acid-base), written for this project. Rebuild them with `python scripts/make_sample_notes.py`.
- `data/chloe.ics`: Chloe's Oct 23-26 calendar, rebuilt from her persona screenshots. The Friday and Monday events come from her calendar. The Saturday and Sunday warm-up and race times are assumed, because her calendar only shows the all-day meet.

## Known limits

- Typed PDFs only. Handwritten or scanned pages are skipped and listed when you run `ingest.py` (reading them with a vision model is a stretch goal).
- The calendar is a fixed `.ics` file, not a live sync with her phone.
- Gaps are bus rides and meet days only, not the time between classes.
- Telegram needs a connection. A set sent with no signal arrives when the phone reconnects.
- The bot keeps its set queue in memory, so restarting the bot drops any set that's in progress.
- `/ask` only knows what's in the notes. A question the notes answer only partly can get "your notes don't cover that". The score threshold was tuned on 10 pages; a much larger set of notes may need it re-tuned with `python eval.py retrieval`.
