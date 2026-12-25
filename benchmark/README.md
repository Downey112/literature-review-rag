# How good is the statement checker?

The app promises to show only what the papers say. Every statement the AI writes
is checked against the paper first. That check can go wrong in two ways: it can
let a false statement through, or throw a true one away. This folder measures
both.

## Results

Share of statements handled correctly on **30 papers that were never used to
build or tune the checker** (228 true and 73 false statements):

| | Old checker (rules only) | New checker, first run | New checker, now |
|---|---|---|---|
| **Matrix:** true statements kept | 77% | 90% | 90% |
| **Matrix:** false statements blocked | 71% | 89% | 99% |
| **Chat:** true statements kept | 72% | 93% | 90% |
| **Chat:** false statements blocked | 73% | 86% | 99% |

*First run* is the fair number: nobody had looked at these papers yet. It showed
that "can" sometimes turned into "did" and that swapped roles could slip
through. The last column is after fixing that, so by then the papers were no
longer unseen. Expect real use to land between the two columns.

### On full papers

Abstracts are tidy; PDFs are not. The live AI also read three complete papers
(two on machine learning, one on finance) and wrote 36 statements for their
matrices:

| | Old checker | New checker |
|---|---|---|
| Shown as the AI wrote it | 17 | 25 |
| Shown as the paper's own sentence, in quotation marks | - | 10 |
| Not shown | 19 | 1 |

Most of the 19 were true. They were lost because a quote said "It" where the
statement said "BERT", or began in the middle of a sentence. The new checker looks
at the whole sentence and the one before it, and falls back on the paper's own
words.

### Malay

The model learnt from English. On 20 Malay sentences (`malay.jsonl`) it let 6 of 20
false versions through, all of the "caused", "maybe" and "not" kind, so
`malay.py` adds the Malay words for these to the rules. Now all 20 are blocked. Of
the 20 true rewordings 11 are shown as written and 9 as the paper's own sentence;
none is lost. These sentences were written for this test, so it is a first check,
not a measurement.

On the 58 papers used for tuning, the checker keeps 94-97% of the true statements
and blocks all 92 + 61 false ones. It also blocks all 216 trick sentences in
`tricks.jsonl`, collected while improving the old rules.

## How the checker works

1. **A small language model decides** whether the statement follows from the
   sentence it is based on (`entail.py`). It runs inside the app and is not the AI
   that wrote the statement.
2. **Rules can still say no** (`grounding.py`): a number that isn't there, "may"
   that became "does", "associated with" that became "causes", "should improve"
   that became "improved".
3. **If the statement can't be confirmed but its quote is really in the PDF**, the
   app shows the paper's own sentence instead (`source_text.py`).
   It is always the whole sentence, so a "not" or a "remains untested" can't get
   lost.
4. If the model can't be loaded, nothing counts as confirmed: the app shows only
   the papers' own sentences, and says so.

## How the test statements were made

- **Source sentences** come from 88 open-access abstracts in 22 fields, among them
  education, nursing, tourism, machine learning, finance and agriculture.
- **True statements** are the sentence itself and two honest rewordings, written by
  an AI of the same family the app uses. Each was read, and doubtful ones dropped.
- **False statements** change one thing in the sentence: a number, a "not", the
  direction, two roles, the cause, the certainty, the scope, or a name or place.
  That is harder than most real mistakes, which change more than one word.

## Run it

```bash
python benchmark/run.py --set unseen --show   # list every mistake
python benchmark/run.py --rules               # the old rules, without the model
```

`test_benchmark.py` runs the same check on every change and fails if the checker
gets worse.

## Limits

- 301 statements give a rough picture, not a precise one: a few points up or down
  mean little.
- English abstracts only. Full papers have messier text.
- It says nothing about whether a paper itself is right.

## Credits

All abstracts are published under the Creative Commons Attribution licence (CC BY).
Title, authors, journal, year and DOI of each are in `papers.json`.
