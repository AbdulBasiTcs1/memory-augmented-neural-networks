# Literature Survey, Lab 3 Task 1

Filled 2026-12-02 from the publisher and arXiv pages, not from summaries.
Every paper below was opened and its abstract and results checked. Do not
add a paper to this table without opening it first.

## Honest status against the rubric

The assignment asks for at least 4 peer reviewed journal papers from 2024
to 2026. Update 2026-12-02 evening: the gap is now CLOSED. Papers 1, 5, 6
and 7 below are all peer reviewed journal papers from 2025, each opened and
verified from the publisher page:

- Paper 1 (Liang et al., Frontiers in Artificial Intelligence, 2025): MT-DNC
  on bAbI, directly on this project.
- Paper 5 (Jia et al., Transactions on Machine Learning Research, 2025):
  survey of memory in LLMs and MLLMs, taxonomy of implicit, explicit and
  agentic memory.
- Paper 6 (Ferrand et al., PLoS ONE, 2025): a MANN-inspired network with
  local learning rules, tested on the bAbI 10k set.
- Paper 7 (Wang et al., Neurocomputing, 2025): recursive summarisation as
  long-term dialogue memory, tested on Multi-Session Chat.
- Papers 2 and 3 remain peer reviewed conference papers from 2025 (ICML and
  ICLR). They are strong evidence, kept in the table, but they are not
  needed to meet the 4 journal papers any more.
- Paper 4 is a 2023 peer reviewed conference paper. It is included as a
  foundation for the memory model design only, and it does not count
  toward the 2024 to 2026 window.
- The preprint in the "also read" note is not peer reviewed and does not
  count either.

No need to ask Maryam Bibi whether ICML and ICLR count: the 4 journal
papers stand on their own. Do not pad the table with a paper that has not
been verified.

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
| 5 | Jia, Li, Kang, Wang, Wu, Wang, Wang, Zhang, Shen, Li, Qi, Liang, He, Zheng and Zhu, "The AI Hippocampus: How Far are We From Human Memory?", Transactions on Machine Learning Research, November 2025, OpenReview forum Sk7pwmLuAY, arXiv:2601.09113 | Survey, no single dataset; covers memory benchmarks including long-conversation QA | Survey and taxonomy of memory in LLMs and MLLMs: implicit memory (in weights), explicit memory (retrievable stores, e.g. RAG as an "AI hippocampus"), agentic memory (memory that acts on itself) | No new experiments; synthesis finding: plain vector retrieval often beats architecturally ambitious memory systems on the most comprehensive long-conversation benchmark | The framing for our Lab 4 design: explicit external memory is the proven, simple route, so our multi-hop memory network should be judged against a plain retrieval baseline, not only against other memory models. |
| 6 | Ferrand, Baronig, Unger and Legenstein, "Non-synaptic plasticity enables memory-dependent local learning", PLoS ONE, 2025, 20(3): e0313331, doi:10.1371/journal.pone.0313331 | bAbI 10k, all 20 tasks, each trained separately and then jointly | MANN-inspired network: a memory layer of 200 pyramidal neurons storing key-value pairs as trunk strengths; fast non-synaptic trunk-strength plasticity for storage, local synaptic plasticity rules (e-prop) for learning, no backpropagation through time | With random sentence embeddings, local learning solved 13 of 20 bAbI tasks (error at most 5%); with a pre-trained embedding, 3 more tasks solved (16 of 20); every task solvable by BPTT was also learnable by the local rules; joint training improved most tasks | Proof that a key-value memory can be learned without backpropagation through time, and that the input embedding matters as much as the memory: our tokenizer and embedding choice deserve the same care as the memory architecture. |
| 7 | Wang, Ding, Cao, Tian, Wang, Tao and Guo, "Recursively Summarizing Enables Long-Term Dialogue Memory in Large Language Models", Neurocomputing, 2025, vol. 639, article 130193, doi:10.1016/j.neucom.2025.130193 | Multi-Session Chat (MSC) and Carecall, long multi-session dialogue | LLM-Rsum: the LLM recursively generates a new memory summary from the previous memory plus the new dialogue context, then answers from the latest memory; no extra training, no external store | ChatGPT with recursive summaries: BScore 86.89 and F1 20.48, against 85.40 and 18.94 with no memory; BLEU-1/2 21.83/12.59 against 21.10/12.17; consistent gains across ChatGPT, Llama2-7B and ChatGLM2-6B | A second, independent memory pattern for Lab 4: memory as a recursively updated summary rather than a stored sentence list. It supports our 50-sentence window choice as a compression decision, and suggests a summary-based memory as a future ablation. |

## Foundations (do not count toward the 4)

- Graves, Wayne and Danihelka, "Neural Turing Machines", arXiv:1410.5401 (2014): controller plus external differentiable memory, copy, sort and associative recall. The origin of the external-memory idea.
- Sukhbaatar, Szlam, Weston and Fergus, "End-to-End Memory Networks", NeurIPS 2015: soft attention over memory sentences, multi-hop reading, trained by backpropagation with no supporting-fact labels. The direct ancestor of our Lab 4 architecture, including the 50-sentence memory window we use.
- Graves et al., "Hybrid computing using a neural network with dynamic external memory", Nature 2016: the Differentiable Neural Computer, read and write heads over an external memory matrix.

## Also read (preprint, not peer reviewed, does not count)

- Yan et al., "Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning", arXiv:2508.19828 (2025): a Memory Manager and an Answer Agent trained with reinforcement learning on 152 LoCoMo question-answer pairs, evaluated on LoCoMo, MSC and LongMemEval. Useful for the Week 3 discussion of learned memory management, but cite it as a preprint only.
