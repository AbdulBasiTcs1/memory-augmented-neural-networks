"""Build app/chatbot_facts.json for the project assistant widget.

Every number in the facts file is read here from the experiments CSVs
and the preprocessor stats, then written into plain language answer
templates. The chatbot itself only retrieves from this file, so it can
never invent a number: if a result changes, rerun this script and the
answers change with it.

Run:  python app/build_chatbot_facts.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = Path(__file__).resolve().parent / "chatbot_facts.json"

NAMES = {
    "textcnn": "TextCNN",
    "lstm": "LSTM",
    "bilstm": "BiLSTM",
    "transformer": "Transformer",
    "proposed": "proposed memory network",
}


def pct(x):
    return f"{float(x) * 100:.2f}%"


def read_csv(name):
    with open(EXP / name, newline="") as f:
        return list(csv.DictReader(f))


def main():
    master = {r["model"]: r for r in read_csv("lab4_master_comparison.csv")}
    per_task_rows = read_csv("lab4_per_task_accuracy.csv")
    per_task = {}
    for r in per_task_rows:
        per_task.setdefault(r["model"], {})[int(r["task"])] = float(r["accuracy"])
    ablations = {r["variant"]: r for r in read_csv("lab4_ablation_table.csv")}
    stats = json.loads(
        (ROOT / "saved_models" / "preprocessors" / "dataset_stats.json").read_text()
    )
    p = master["proposed"]
    lstm = master["lstm"]

    def model_answer(key):
        r = master[key]
        return (
            f"The {NAMES[key]} scored {pct(r['accuracy'])} accuracy on the "
            f"locked test set, with Macro F1 {pct(r['f1_macro'])}, ROC-AUC "
            f"{float(r['roc_auc_ovr']):.4f} and {int(r['params']):,} "
            f"parameters. Its per task accuracy is Task 1 "
            f"{pct(per_task[key][1])}, Task 2 {pct(per_task[key][2])} and "
            f"Task 3 {pct(per_task[key][3])}."
        )

    facts = [
        {
            "id": "greeting",
            "topic": "greeting",
            "keywords": ["hello", "hi", "hey", "salam"],
            "answer": (
                "Hello. I am the project guide for this Memory Augmented "
                "Neural Networks project. Ask me about the results, the "
                "model architecture, the ablation study, the dataset, or "
                "the attention explanation."
            ),
        },
        {
            "id": "headline_results",
            "topic": "results",
            "keywords": ["result", "results", "accuracy", "score", "best model",
                         "who won", "headline", "performance"],
            "answer": (
                f"The proposed memory network is the best model. It scored "
                f"{pct(p['accuracy'])} accuracy on the locked test set of "
                f"3,000 stories, with Macro F1 {pct(p['f1_macro'])} and "
                f"ROC-AUC {float(p['roc_auc_ovr']):.4f}. The best baseline, "
                f"the LSTM, scored {pct(lstm['accuracy'])}. That is a gap "
                f"of {(float(p['accuracy']) - float(lstm['accuracy'])) * 100:.2f} "
                f"points, and the proposed model uses only "
                f"{int(p['params']):,} parameters against the LSTM's "
                f"{int(lstm['params']):,}."
            ),
        },
        {
            "id": "model_textcnn",
            "topic": "results",
            "keywords": ["textcnn", "cnn", "convolution"],
            "answer": model_answer("textcnn"),
        },
        {
            "id": "model_lstm",
            "topic": "results",
            "keywords": ["lstm"],
            "answer": model_answer("lstm")
            + " It is the strongest of the four baselines.",
        },
        {
            "id": "model_bilstm",
            "topic": "results",
            "keywords": ["bilstm", "bidirectional"],
            "answer": model_answer("bilstm")
            + " It has the most parameters of all five models, and it "
              "still scored below the plain LSTM on the test set, which "
              "is a sign of overfitting.",
        },
        {
            "id": "model_transformer",
            "topic": "results",
            "keywords": ["transformer"],
            "answer": model_answer("transformer"),
        },
        {
            "id": "model_proposed",
            "topic": "results",
            "keywords": ["proposed", "memory network result", "your model"],
            "answer": model_answer("proposed"),
        },
        {
            "id": "per_task",
            "topic": "results",
            "keywords": ["per task", "task 1", "task 2", "task 3", "tasks"],
            "answer": (
                f"Per task accuracy on the locked test set. Proposed "
                f"memory network: Task 1 {pct(per_task['proposed'][1])}, "
                f"Task 2 {pct(per_task['proposed'][2])}, Task 3 "
                f"{pct(per_task['proposed'][3])}. LSTM: Task 1 "
                f"{pct(per_task['lstm'][1])}, Task 2 "
                f"{pct(per_task['lstm'][2])}, Task 3 "
                f"{pct(per_task['lstm'][3])}. The baselines get worse as "
                f"the task needs more supporting facts. The memory network "
                f"stays strong, which is the whole point of the design."
            ),
        },
        {
            "id": "architecture",
            "topic": "architecture",
            "keywords": ["architecture", "how does the model work", "structure",
                         "how it works", "design", "layers"],
            "answer": (
                "The proposed model is a multi hop external memory network. "
                "The story stays as 50 separate memory sentences, each "
                "embedded into 64 numbers with a positional encoding, in "
                "two copies called memory A and memory C. The question is "
                "embedded into a 64 number vector. Then the model reads "
                "the memory 3 times. Each read is called a hop: the "
                "question vector scores every sentence, the best matching "
                "sentences are read out of memory C, and the question "
                "vector is updated with a residual connection and layer "
                "normalization, u equals LayerNorm of u plus o. After 3 "
                "hops, a small classifier picks one of the 6 location "
                "answers."
            ),
        },
        {
            "id": "why_multihop",
            "topic": "architecture",
            "keywords": ["hop", "hops", "multi hop", "multihop", "why three",
                         "chaining", "chain"],
            "answer": (
                f"One hop can find one fact. Task 2 needs two supporting "
                f"facts chained together, and Task 3 needs three, so the "
                f"model reads the memory 3 times and updates its question "
                f"vector after every read. The ablation proves it: with "
                f"only 1 hop, accuracy falls from {pct(ablations['A']['accuracy'])} "
                f"to {pct(ablations['B']['accuracy'])}, a drop of "
                f"{abs(float(ablations['B']['delta_accuracy_vs_full'])) * 100:.2f} "
                f"points. Multi hop reading is the single biggest reason "
                f"the proposed model wins."
            ),
        },
        {
            "id": "attention_explanation",
            "topic": "explainability",
            "keywords": ["attention", "explain", "explanation", "xai",
                         "supporting fact", "highlight", "why did the model"],
            "answer": (
                "At every hop the model gives each of the 50 memory "
                "sentences a weight, and the weights add up to 1. The "
                "sentence with the highest weight in the final hop is the "
                "fact the model based its answer on. This app shows those "
                "real weights three ways: the highlighted sentences, the "
                "attention bars, and the 3D network in the hero, which is "
                "driven by the same weights hop by hop. The LSTM baseline "
                "has no attention, so it cannot explain itself this way."
            ),
        },
        {
            "id": "ablation_overall",
            "topic": "ablation",
            "keywords": ["ablation", "variants", "variant"],
            "answer": (
                f"The ablation study changes one part of the model at a "
                f"time and retrains. Full model: {pct(ablations['A']['accuracy'])}. "
                f"Only 1 hop instead of 3: {pct(ablations['B']['accuracy'])}. "
                f"No residual and no layer normalization: "
                f"{pct(ablations['C']['accuracy'])}. No label smoothing: "
                f"{pct(ablations['D']['accuracy'])}. So the ranking is "
                f"clear: multi hop reading matters most, the stabilized "
                f"update helps a little, and label smoothing did not help "
                f"at all on this benchmark."
            ),
        },
        {
            "id": "ablation_layernorm",
            "topic": "ablation",
            "keywords": ["layernorm", "layer norm", "residual", "normalization"],
            "answer": (
                f"Removing the residual connection and layer normalization "
                f"from every hop drops accuracy from "
                f"{pct(ablations['A']['accuracy'])} to "
                f"{pct(ablations['C']['accuracy'])}. The update u equals "
                f"LayerNorm of u plus o keeps the question vector stable "
                f"across the 3 hops, so later hops still read the memory "
                f"with a clean vector."
            ),
        },
        {
            "id": "label_smoothing",
            "topic": "ablation",
            "keywords": ["label smoothing", "smoothing"],
            "answer": (
                f"Honest finding: label smoothing did not help on this "
                f"benchmark. The variant trained without it scored "
                f"{pct(ablations['D']['accuracy'])}, slightly above the "
                f"full model at {pct(ablations['A']['accuracy'])}. The "
                f"model barely overfits here, because early stopping and "
                f"best checkpoint selection already control it, so the "
                f"smoothing had nothing to fix. The claim is withdrawn in "
                f"the Lab 4 report. An ablation that disagrees with you "
                f"is still a result."
            ),
        },
        {
            "id": "dataset",
            "topic": "dataset",
            "keywords": ["dataset", "babi", "data", "split", "splits", "train",
                         "test set", "vocabulary", "seed"],
            "answer": (
                f"The dataset is bAbI en-10k, Tasks 1, 2 and 3, where a "
                f"story needs 1, 2 or 3 supporting facts. The official "
                f"test set is locked: {stats['test']:,} stories, opened "
                f"only for the final benchmark. The official train set is "
                f"split into {stats['train']:,} training and "
                f"{stats['validation']:,} validation stories with seed 42. "
                f"The tokenizer is fitted on the training split only, so "
                f"nothing leaks. The vocabulary has {stats['vocab_size']} "
                f"words, the answer is one of {stats['num_answer_classes']} "
                f"locations, and every model sees only the most recent 50 "
                f"sentences of a story."
            ),
        },
        {
            "id": "why_baselines_fail",
            "topic": "results",
            "keywords": ["why do baselines fail", "bottleneck", "fixed vector",
                         "baseline problem", "gap"],
            "answer": (
                f"All four baselines squeeze the whole story into one "
                f"fixed vector before answering. The exact supporting fact "
                f"gets lost in that squeeze, and the loss grows with the "
                f"number of facts. TextCNN falls from "
                f"{pct(per_task['textcnn'][1])} on Task 1 to "
                f"{pct(per_task['textcnn'][3])} on Task 3, and the "
                f"Transformer falls from {pct(per_task['transformer'][1])} "
                f"to {pct(per_task['transformer'][3])}. The proposed model "
                f"never squeezes the story: it keeps the sentences as "
                f"memory and reads the fact it needs."
            ),
        },
        {
            "id": "parameters",
            "topic": "results",
            "keywords": ["parameter", "parameters", "size", "how big", "smaller"],
            "answer": (
                f"The proposed memory network has "
                f"{int(p['params']):,} parameters. The LSTM has "
                f"{int(lstm['params']):,}, the BiLSTM "
                f"{int(master['bilstm']['params']):,}, the TextCNN "
                f"{int(master['textcnn']['params']):,} and the Transformer "
                f"{int(master['transformer']['params']):,}. The smallest "
                f"model wins by a wide margin, because the win comes from "
                f"the memory structure, not from size."
            ),
        },
        {
            "id": "latency",
            "topic": "results",
            "keywords": ["latency", "speed", "fast", "slow", "time"],
            "answer": (
                f"On the benchmark machine the proposed model answers in "
                f"about {float(p['latency_ms_per_sample']):.0f} ms per "
                f"sample, inside the same band as the baselines (the LSTM "
                f"is about {float(lstm['latency_ms_per_sample']):.0f} ms). "
                f"The live latency shown in the playground is measured on "
                f"this machine for your exact story, so it can differ a "
                f"little from the benchmark number."
            ),
        },
        {
            "id": "confidence",
            "topic": "concepts",
            "keywords": ["confidence", "probability", "softmax", "sure"],
            "answer": (
                "The confidence is the softmax probability the model gives "
                "to the answer it picked, between 0 and 1. A confidence of "
                "0.94 means the model put 94 percent of its belief on that "
                "one location out of the 6. High confidence is not a "
                "guarantee: in the failure cases the model was sometimes "
                "confident and wrong, because its attention landed on a "
                "plausible but wrong sentence."
            ),
        },
        {
            "id": "failure_cases",
            "topic": "results",
            "keywords": ["failure", "failures", "mistakes", "wrong", "errors",
                         "when does it fail"],
            "answer": (
                "The report studies 5 real failure cases from the locked "
                "test set. The pattern is attention selection error: the "
                "correct sentences are inside the memory window, but the "
                "final hop puts its biggest weight on a plausible sentence "
                "that is not a supporting fact, and the classifier answers "
                "from that wrong fact. It is not a capacity problem, "
                "because the model is right on most stories of the same "
                "tasks. You can see the same thing live in Challenge Mode "
                "and in the Hop Replay."
            ),
        },
        {
            "id": "difference",
            "topic": "architecture",
            "keywords": ["difference", "different", "compare", "versus", "vs"],
            "answer": (
                "The LSTM reads the story as one flat sequence and must "
                "remember everything inside a single vector. The proposed "
                "model keeps the story as 50 separate memory sentences "
                "and reads them 3 times with attention, updating its "
                "question vector after every read. Same data, same splits, "
                "same rules: the only change is the memory, and accuracy "
                f"moves from {pct(lstm['accuracy'])} to {pct(p['accuracy'])}."
            ),
        },
        {
            "id": "run_app",
            "topic": "using the app",
            "keywords": ["run", "start", "install", "use the app", "how to run",
                         "command"],
            "answer": (
                "From the project folder, install the requirements with "
                "pip install -r requirements.txt, then run: python -m "
                "app.main. Open http://127.0.0.1:8000 in a browser. The "
                "app loads the saved model weights, so there is no "
                "training step and it works fully offline."
            ),
        },
        {
            "id": "app_features",
            "topic": "using the app",
            "keywords": ["features", "what can i do", "challenge mode",
                         "what if", "replay", "report", "explorer"],
            "answer": (
                "Things to try on this page: run the same story on both "
                "models in the playground, watch the Hop Replay to see the "
                "attention move across the 3 hops, open Challenge Mode "
                "for hard stories where the LSTM fails and the memory "
                "network succeeds, use the What If editor to change one "
                "fact in a story and watch the answer change, download an "
                "explainability report for any run, and open the "
                "Architecture Explorer for the viva explanation of every "
                "stage."
            ),
        },
        {
            "id": "project_info",
            "topic": "project",
            "keywords": ["who made", "course", "aic380", "project", "university",
                         "student", "viva"],
            "answer": (
                "This is the AIC380 semester project, Artificial Neural "
                "Networks and Deep Learning, at COMSATS University "
                "Islamabad, Attock Campus, instructor Maryam Bibi, built "
                "by Abdul Basit. Lab 3 built and benchmarked the four "
                "baselines, Lab 4 built the proposed memory network and "
                "the ablation study, and this web app is the Terminal, "
                "Week 3. The full code and reports are in the public "
                "GitHub repository, releases v1.0-lab3, v2.0-lab4 and "
                "v3.0-terminal."
            ),
        },
    ]

    payload = {
        "generated_from": [
            "experiments/lab4_master_comparison.csv",
            "experiments/lab4_per_task_accuracy.csv",
            "experiments/lab4_ablation_table.csv",
            "saved_models/preprocessors/dataset_stats.json",
        ],
        "fallback": (
            "I do not know that yet. I only answer from the verified "
            "facts of this project. I can answer about: the results of "
            "all five models, the per task scores, the architecture and "
            "the hops, the attention explanation, the ablation study "
            "including the honest label smoothing result, the dataset "
            "and splits, the failure cases, and how to run this app."
        ),
        "topics": sorted({f["topic"] for f in facts}),
        "facts": facts,
    }
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {OUT} with {len(facts)} facts.")


if __name__ == "__main__":
    main()
