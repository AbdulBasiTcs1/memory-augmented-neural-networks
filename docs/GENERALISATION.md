# Generalising the Memory Network: Four Levels

Plain-language notes. Everything here was built beside the original
Lab 3 / Lab 4 code. Nothing original was changed: same model files,
same results, same tags (`v1.0-lab3`, `v2.0-lab4`, `v3.0-terminal`).

## The problem

The Lab 4 model scored 87.27% on its locked test set, but its whole
vocabulary was 40 words: 4 names (Mary, John, Daniel, Sandra),
6 places, 3 objects. Give it a new story like

> John went to the park. Awais is in the library. Awais has the
> book. Maaz is in university. Abbas has racket. Abbas is in LT-3.
> Where is the book?

and it fails twice over. Awais, Maaz and Abbas are unknown words, so
all three collapse into the same `<unk>` token and the model cannot
tell the friends apart. And its answer layer only has 6 possible
outputs, so it physically cannot say "library". Measured: the
original model answers "office" to that story.

## How we measure

Every level is tested the same way, on the same stories:

- **E0, original locked test** (3,000 stories): the Lab 4 test set.
  Generalisation must not destroy this.
- **E1, pool-swapped test** (3,000): the same test stories with
  names, places and objects replaced from a large training pool,
  plus natural sentence patterns ("is in", "has"). New combinations,
  words seen during training.
- **E2, held-out-entity test** (3,000): the same test stories with
  names, places and objects that **never appeared in any training
  data** (Sana, Waleed, mosque, stadium, telescope, ...). This is
  the honest generalisation measure.
- **The acceptance story** above. Correct answer: library.

Baseline (original Lab 4 model, measured): E0 87.27%, E1 8.93%,
E2 0.00%, acceptance story wrong ("office").

## Level 1: entity swapping (teach roles, not names)

During training, every person, place and object in a story is
consistently replaced with a name sampled from a large pool
(Pakistani and international names, everyday places including
library / university / park / lt1-lt5, everyday objects). Some
sentences are rewritten into natural patterns: "moved to" becomes
"is in", "picked up" becomes "has". The answer changes with the
swap, so the reasoning chain stays correct.

The model is then forced to learn roles: "whoever has the object,
answer where that person is", instead of "Mary means kitchen".

What it cannot fix: a word outside the pool is still `<unk>`, and a
place outside the pool is still not in the answer list. E2 proves
this: it stays at 0% by construction. That is what Level 2 is for.

Results (measured, `experiments/generalised/level1_results.json`):
E0 58.87%, E1 56.53%, E2 0.00%, acceptance story wrong
(predicts "university").

Read that honestly: entity swapping buys large robustness across
the training pool (E1: 8.93% -> 56.53%) but spreads fixed model
capacity over 53 places instead of 6, so the original test falls
from 87.27% to 58.87%. Level 1 alone is not enough.

## Level 2: subwords + copy mechanism (let it say new words)

Two changes:

1. **BPE subword tokenization.** Words are broken into frequent
   pieces learned from the training corpus: `library -> li + b +
   rary`, `awais -> a + wais`, `mosque -> mo + s + q + u + e`. No
   word is ever fully unknown, and different names get different
   encodings.
2. **Copy (pointer) output.** Instead of choosing from a fixed
   answer list, the model scores every word position in the story
   and points at one. The answer is copied from the facts, so a
   place never seen in training, like "stadium", becomes sayable
   the moment it appears in a story.

The reasoning core is unchanged: 3 memory hops, residual +
LayerNorm, positional encodings.

Results (measured, `experiments/generalised/level2_results.json`):
E0 87.07%, E1 76.50%, E2 16.40%, acceptance story CORRECT
(predicts "library").

This is the level where Abdul's story starts working. The copy
head also restores the original test (87.07% vs the original
87.27%): pointing at a word in the story is an easier job than
classifying into 53 places. E2 is now possible but weak (16.40%):
unseen entities decompose into pieces that were never trained in
entity roles, so matching them across sentences is still hard.

## Level 3: pretrained embeddings (borrow real-world word knowledge)

The subword embedding layer is initialised from GloVe vectors
(100-dimensional, trained on Wikipedia + Gigaword, ~6 billion
tokens). Each BPE piece starts as the average vector of real
English words containing that piece, so pieces of unseen words
arrive with meaning borrowed from words the model never trained on.
Everything else is identical to Level 2, so the comparison is
clean.

Results (measured, `experiments/generalised/level3_results.json`):
E0 87.17%, E1 77.23%, E2 11.77%, acceptance story CORRECT.

Honest read: pretrained embeddings help slightly where entities
were seen in training (E1: 76.50% -> 77.23%) but hurt on truly
unseen entities (E2: 16.40% -> 11.77%). One plausible reason:
GloVe gives unseen pieces real-world meanings that fight the
role-based reasoning the model learned, instead of letting pieces
act as neutral identity tags. This is a single training run per
level, so small differences also carry run-to-run variance. The
safe conclusion is narrow: at this scale, borrowed word meaning
is not the bottleneck. Borrowed reasoning (Level 4) is.

## Level 4: RAG (the modern route)

Stop training word knowledge from scratch. Store the facts,
retrieve the relevant ones (TF-IDF, multi-hop: retrieve by the
question, then retrieve again by the entities found), and let a
reasoner answer over the retrieved facts.

- With `GEMINI_API_KEY` set on the server (free tier, key from
  Google AI Studio, default model `gemini-2.5-flash`), the
  reasoner is Gemini. `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`
  also work. The key lives only in the server environment,
  never in frontend code or in this repo (see `.env.example`).
- The web app playground has a "Random story, Gemini" mode:
  any names and places are accepted, facts are retrieved, and
  the answer shown is strictly one word. The prompt demands one
  word and the server validates it: a multi-word reply, or a
  word absent from the retrieved facts, is retried once and
  then rejected in favour of the fallback, so the frontend can
  never show a sentence or a hallucinated place.
- With no key, or if the live API fails that contract, the
  reasoner is a clearly labelled rule-based extractive
  fallback: it parses generic patterns ("X is in the Y",
  "X has the Z") with open vocabulary and simulates the
  timeline. It is not an LLM and does not pretend to be one.
  Its numbers are reported as its numbers, and the result card
  states which source answered.

This is the same idea as the memory network, grown up: external
memory (the fact store), attention over it (retrieval), reasoning
on top (the LLM). It is also Abdul's speciality: RAG and agents.

Results (measured with the extractive fallback, no LLM key in
this VM, `experiments/generalised/level4_rag_results.json`):
E0 95.50%, E1 94.20%, E2 94.63%, acceptance story CORRECT.

The scores are almost identical across E0/E1/E2. That flatness is
the point: when language understanding is borrowed (rules here, an
LLM in production) instead of trained on 40 words, changing every
name, place and object costs almost nothing. Remaining errors are
mostly Task 3 retrieval misses on very long stories.

## Summary table (all measured, n=3,000 per test set)

| Model | E0 original | E1 pool-swapped | E2 held-out entities | Acceptance story |
|---|---|---|---|---|
| Original Lab 4 | 87.27% | 8.93% | 0.00% | wrong ("office") |
| Level 1 entity swapping | 58.87% | 56.53% | 0.00% | wrong ("university") |
| Level 2 BPE + copy | 87.07% | 76.50% | 16.40% | **library, correct** |
| Level 3 + GloVe init | 87.17% | 77.23% | 11.77% | **library, correct** |
| Level 4 RAG (fallback) | 95.50% | 94.20% | 94.63% | **library, correct** |

## Honest limitations

- All neural levels still live in the bAbI world of simple
  sentences. They generalise across names, places and objects,
  not to free-form English. Only Level 4 with a real LLM does that.
- Entity swapping teaches roles inside known sentence patterns.
  A genuinely new sentence structure can still break Levels 1-3.
- The extractive fallback in Level 4 only understands the sentence
  patterns it was written for. It is a stand-in that proves the
  pipeline, not a language understander.
- Numbers in this document come only from runs actually executed
  in this repository. Result files live in
  `experiments/generalised/`.
