import csv
from collections import Counter, defaultdict
from heapq import nlargest
from pathlib import Path
from statistics import mean

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent
SIZE = 80


def chunks(words, overlap):
    for start in range(0, len(words), SIZE - overlap):
        ids, tokens = zip(*words[start:start + SIZE])
        yield Counter(ids), " ".join(tokens)
        if start + SIZE >= len(words):
            break


def rank(similarity, owners, children):
    scores = {}
    for i in (-similarity).argsort(kind="stable"):
        for sid, _ in owners[i].most_common():
            scores.setdefault(sid, float(similarity[i]))

    for sid in reversed(children):
        best = nlargest(2, (scores[c] for c in children[sid]))
        scores[sid] = max(scores[sid], 0.99 * mean(best))
    return nlargest(10, scores, key=scores.get)


def evaluate(name, rankings, questions):
    print(f"\n{name}\n №  gold      top-10")
    groups = defaultdict(list)
    for i, (result, q) in enumerate(zip(rankings, questions), 1):
        gold = q["gold"]
        rr = 1 / (result.index(gold) + 1) if gold in result else 0
        groups[q["type"]].append(rr)
        groups["all"].append(rr)
        print(f"{i:2}  {gold:8}", *result)
    print("Тип               Hit@5  MRR@10")
    for group, rr in groups.items():
        print(f"{group:16}  {mean(r >= 1/5 for r in rr):.3f}  {mean(rr):.3f}")


def indices(overlap):
    book = (ROOT / "progit.txt").read_text().strip()
    children = defaultdict(list)
    words = []
    structured = []
    for block in book.split("\n\n"):
        sid, text = block.split(" ", 1)
        parent = sid.rpartition(".")[0]
        if parent:
            children[parent].append(sid)
        section = [(sid, word) for word in text.split()]
        words.extend(section)
        structured.extend(chunks(section, overlap))

    yield "Baseline", chunks(words, overlap), {}
    yield "Structure-aware", structured, children


def main():
    with (ROOT / "questions.tsv").open() as f:
        questions = list(csv.DictReader(f, delimiter="\t"))
    model = SentenceTransformer(
        "intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3"
    )
    queries = model.encode(["query: " + q["question"] for q in questions], normalize_embeddings=True)
    for overlap in (0, 20):
        for name, index, tree in indices(overlap):
            owners, texts = zip(*index)
            vectors = model.encode(["passage: " + t for t in texts], normalize_embeddings=True)
            results = [rank(row, owners, tree) for row in queries @ vectors.T]
            evaluate(f"{name}, overlap={overlap}, chunks={len(texts)}", results, questions)


if __name__ == "__main__":
    main()
