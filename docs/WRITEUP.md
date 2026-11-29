# HDB rental Q&A: a cited RAG system, and how I measured it

**What it is.** A question-answering system for Singapore HDB rental rules. You ask "Can a PR rent out
their whole flat?" and get an answer with numbered citations to the official HDB, IRAS, CEA and gov.sg
pages, or a plain "the sources don't cover this".

**Why this problem.** The rules are scattered across several agencies, change over time, and
sometimes disagree (for example, two pages give different end dates for the same tenant cap). A
wrong answer costs a landlord money, so the system has to show its sources, prefer the official
one, and say when it doesn't know. That makes it a good test of RAG discipline, not just retrieval.

**Status.** Working end to end, with a demo page and a 46-question eval set. The rent-statistics
(SQL) route is designed but not built yet. Limits are listed at the end.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline: build the index"]
    S[seeds.yaml<br/>33 pages + 3 datasets] --> C[crawl.py / manual saves<br/>HDB blocks scripts]
    C --> M[corpus/*.md]
    M --> K[chunker.py<br/>by heading, stable ids]
    K --> E1[embed<br/>text-embedding-3-small<br/>via OpenRouter]
    E1 --> W[(Weaviate<br/>embedded)]
  end
  subgraph Online["Online: answer a question"]
    Q[Question] --> E2[embed]
    E2 --> H[Hybrid search<br/>keyword + vector, alpha 0.7<br/>audience filter]
    W --> H
    H --> P[Prompt: numbered sources<br/>+ rules]
    P --> L[Chat model<br/>via OpenRouter]
    L --> A[STATUS line + cited answer]
    A --> V[Code checks citations,<br/>builds Sources list]
  end
  subgraph Eval["Eval loop"]
    QS[questions.yaml<br/>46 questions] --> R[run_answers.py]
    R --> J[Checks + LLM judges<br/>different model family]
    J --> LS[LangSmith experiments]
  end
  V -.-> R
  Q -. planned .-> RT{Router}
  RT -. rent figures .-> SQL[(SQLite + text-to-SQL)]
```

The model is called at three points, all through one OpenRouter key: embedding (at index time and
for each question), answering, and judging in evals.

## Design decisions

| Decision | Why |
| --- | --- |
| **Chunk by heading, keep the heading path** | Rules sit under headings like "Rental period"; the path gives the retriever and the model context. Tiny sections are merged and long ones split. Chunk ids are a hash of the text, so unchanged chunks are never re-embedded. |
| **Hybrid search (keyword + vector), alpha 0.7** | Rules contain exact terms ("MOP", "4-room", dates) that keywords catch and paraphrases that vectors catch. On 42 scored questions, hybrid beat either extreme by 1 to 3 questions; hit@5 was 95% at alpha 0.5 and 0.7, and 0.7 was best at hit@3. |
| **Audience filter (owner / tenant / both)** | Owner and tenant pages answer different questions, and mixing them is a common source of wrong answers. |
| **A fixed trust order, written into the prompt** | When sources disagree, the official owner wins (HDB for flat rules, IRAS for tax), and the answer says the other source differs. It is deterministic and easy to test, not left to the model's judgement. |
| **A `STATUS:` line on every answer** | `answered`, `partial` or `not_covered` makes declining measurable, not just something a reader notices. |
| **Code builds the Sources list and checks citations** | The model only writes `[n]`. Code maps numbers to pages and flags any `[n]` that doesn't exist, so a citation can't be invented. |
| **One store file, one tracing file** | Weaviate code is all in `store.py` and LangSmith code in `tracing.py`, so either can be swapped without touching the rest. |
| **Judge from a different model family** | A model grading its own answers is lenient on its own style. |

## How I evaluated it

46 hand-written questions: 33 facts, 2 tables, 1 computation, 2 source conflicts, 2 multi-page
questions, 2 that should go to SQL, 3 that should be declined or hedged, and 1 known gap. Each answerable question
names the pages that contain the answer and a verbatim evidence quote, so the labels can be checked
against the corpus. Retrieval is scored by hit@k; answers by seven metrics: `status_ok`,
`citations_valid`, `cites_right_page`, `correct`, `grounded`, `conflict_handled` and a strict `pass`
(everything must be fully right). 44 questions run today, because the 2 SQL questions wait for the router.

| Run | Answer model | Judge | pass | correct | grounded |
| --- | --- | --- | --- | --- | --- |
| 1 | gpt-4o-mini | Claude Sonnet 5.5 | 0.48 | 0.71 | 0.87 |
| 2 | Claude Sonnet 5.5 | Claude Sonnet 5.5 (same model) | 0.82 | 0.94 | 0.94 |
| 3 | Claude Sonnet 5.5, after prompt fixes | Gemini 3.8 Flash | **0.86** | 0.91 | 1.00 |

**Read this table carefully.** The runs changed more than one thing at a time (model, prompt, judge),
so they are not a controlled comparison. Run 2's judge was the model being judged, which likely
flatters it. Run 3 is the one I trust most, because the judge belongs to neither answering model's
family. What the table does support: the stronger answering model matters most, and the main failure
of the cheaper model was *incomplete* answers (omitting an exception), not wrong ones.

**What the evals found and what I changed:**
- Answers repeated an internal prompt rule ("HDB is the official owner of this topic"), which the
  judge correctly flagged as unsupported. Fixed in the prompt.
- Answers omitted exceptions and conditions that were in the sources. Added a completeness rule.
- One answer drew a conclusion the sources never stated. Added a rule against unstated inferences.
- The first judge could not be trusted blindly: some of its low scores were fair, some were strict.
  I spot-checked verdicts in LangSmith before relying on the numbers.

## Where it still fails (run 3)

| Question | Cause |
| --- | --- |
| q30, applying to rent out a whole flat | Known gap: the HDB application page was saved with almost no text, so the system has only the eligibility steps. Needs the page re-saved. |
| q13, Airbnb | The corpus says short-term rental is not allowed in three places, yet the model replied "not covered". Retrieval is the suspect; I haven't confirmed it. |
| q02, q40, missing a detail | The answer is right but omits an exception or a limit that is in the corpus. Retrieval ranking or the prompt. |
| q12, PR tenants | The sources state the rule for non-Malaysian non-citizens without naming PRs. The model declined; arguably a fair refusal and a label I may relax. |

## Limits and what I'd do next

- **Small, self-written eval set.** 44 questions I labelled myself; one judge model. Scores are
  directional, not a benchmark. The conflict score (1.00) rests on only two questions.
- **Corpus is a snapshot.** Pages were fetched in November 2026; rules change. Each answer shows
  when its source was last checked. HDB blocks scripted access, so its pages are saved by hand with
  a small helper, which does not scale.
- **Three HDB pages are still title-only** and excluded from the index until re-saved.
- **Conflicts are only caught if both conflicting passages are retrieved**, and nothing flags them
  in a machine-readable way yet. Planned: a `CONFLICT:` field in the answer format and an eval
  check that it fires only on real conflicts.
- **Rent figures need SQL, not retrieval.** Next: a router that sends "median rent for a 4-room in
  Tampines" to text-to-SQL over the data.gov.sg rental records and everything else to RAG, with its
  own routing eval.
- **Embedded Weaviate is Linux/macOS only and experimental.** Fine for a single-user demo; a
  deployment would use Docker or Weaviate Cloud by changing `store.py`.
- Not legal advice. The answers only point to the official pages.

## Run it

See the README: `python index.py`, `python answer.py "..."`, `streamlit run app.py`,
`python evals/run_answers.py`.
