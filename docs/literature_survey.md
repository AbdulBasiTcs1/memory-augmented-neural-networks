# Literature Survey, Lab 3 Task 1

Filled 2026-12-02 from the publisher and arXiv pages, not from summaries.
Every paper below was opened and its abstract and results checked. Do not
add a paper to this table without opening it first.

## Honest status against the rubric

The assignment asks for at least 4 peer reviewed journal papers from 2024
to 2026. What I could verify in that window is thinner than that:

- Paper 1 below IS a 2025 peer reviewed journal paper, on bAbI, and it is
  directly on this project.
- Papers 2 and 3 are peer reviewed conference papers from 2025 (ICML and
  ICLR). They are strong evidence, but they are not journal papers, so
  under a strict reading of the rubric they do not count toward the 4.
- Paper 4 is a 2023 peer reviewed conference paper. It is included as a
  foundation for the memory model design only, and it does not count
  toward the 2024 to 2026 window.
- The preprint in the "also read" note is not peer reviewed and does not
  count either.

That leaves 3 more 2024 to 2026 journal papers still to find before the
Lab 3 report is complete. Ask Maryam Bibi whether ICML and ICLR papers
count for her, or keep searching journal venues (IEEE, Elsevier, Springer,
ACM, Nature, Wiley, MDPI) for memory augmented QA. Do not pad the table
with a paper that has not been verified.

One paper was checked and deliberately excluded: Chen et al., "AISStream-MCP:
A Real-Time Memory-Augmented Question-Answering System for Maritime
Operations", J. Mar. Sci. Eng. 2025, 13(9), 1754 (MDPI). Its SJSU record
marks the paper as withdrawn, so it must not be cited.

## Literature table

| # | Paper (authors, title, venue, year) | Dataset used | Architecture | Metrics reported | What we take from it |
|---|---|---|---|---|---|
| 1 | Liang, Wang, Fang, Zhao and Zeng, "A brain-inspired memory transformation based differentiable neural computer for reasoning-based question answering", Frontiers in Artificial Intelligence, 2025, 8:1635932, doi:10.3389/frai.2025.1635932 | bAbI, all 20 tasks, joint training | MT-DNC: Differentiable Neural Computer with separate working memory and long-term memory, plus a memory transformation algorithm that moves repeatedly accessed knowledge from working to long-term memory | Mean word error rate 2.2% on the 20 bAbI tasks, against 3.2% for BrsDNC; only 1 failed task (over 5% error); 0% error on tasks 14, 15 and 18 | Direct proof that a two-tier external memory beats a single-memory DNC on bAbI, and the closest published design to our Lab 4 model. Supports splitting memory into a short working store and a retained store. |
| 2 | Das, Ko, Dai, Kollias, Chaudhury and Lozano, "Can Memory-Augmented Language Models Generalize on Reasoning-in-a-Haystack Tasks?", ICML 2025, arXiv:2503.07903 | bAbI (incl. BABILong with hard distractors) and Variable Tracking, 1-hop and 2-hop | MemReasoner: encoder, episodic memory module, decoder; memory learns the temporal order of facts and the decoder iteratively reads and updates the query over hops | On bAbI Task 1 with BABILong, 91.6% accuracy on shorter contexts and 89% on longer ones, while transformer baselines degrade sharply; strong generalisation with none to 1% supporting-fact supervision | The design pattern for our Lab 4 model: learn fact order in memory, then hop over it iteratively. Also the evidence that a plain Transformer baseline fails exactly where memory helps. |
| 3 | Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory", ICLR 2025, arXiv:2410.10813 | LongMemEval: 500 human curated questions across 5 abilities (information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention) | Benchmark, not a model: evaluates commercial memory assistants and long-context LLMs on scattered long-term memory | Roughly 30% accuracy drop for commercial assistants and long-context LLMs on information that must be remembered across sustained interactions | Sets the evaluation standard our project follows: multi-metric, multi-ability reporting, never accuracy alone, and it justifies reporting per-task accuracy and failure cases in our benchmark. |
| 4 | Araujo, Soto and Moens, "A Memory Model for Question Answering from Streaming Data Supported by Rehearsal and Anticipation of Coreference Information", Findings of ACL 2023, pp. 13124-13138, doi:10.18653/v1/2023.findings-acl.830 | bAbI (short sequences), NarrativeQA (long text), ActivityNet-QA (video) | RAM: memory module with self-attention and cross-attention fusion plus a gating forget mechanism; two self-supervised masked-modeling pretext tasks (rehearsal and anticipation of coreference tokens) | Substantial improvements over previous memory network approaches on all three datasets; ablation confirms both pretext tasks matter | Foundation for Lab 4: a gated memory that forgets, and self-supervised rehearsal as a way to keep the right facts. Included as a foundation, not as a 2024 to 2026 paper. |

## Foundations (do not count toward the 4)

- Graves, Wayne and Danihelka, "Neural Turing Machines", arXiv:1410.5401 (2014): controller plus external differentiable memory, copy, sort and associative recall. The origin of the external-memory idea.
- Sukhbaatar, Szlam, Weston and Fergus, "End-to-End Memory Networks", NeurIPS 2015: soft attention over memory sentences, multi-hop reading, trained by backpropagation with no supporting-fact labels. The direct ancestor of our Lab 4 architecture, including the 50-sentence memory window we use.
- Graves et al., "Hybrid computing using a neural network with dynamic external memory", Nature 2016: the Differentiable Neural Computer, read and write heads over an external memory matrix.

## Also read (preprint, not peer reviewed, does not count)

- Yan et al., "Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning", arXiv:2508.19828 (2025): a Memory Manager and an Answer Agent trained with reinforcement learning on 152 LoCoMo question-answer pairs, evaluated on LoCoMo, MSC and LongMemEval. Useful for the Week 3 discussion of learned memory management, but cite it as a preprint only.
