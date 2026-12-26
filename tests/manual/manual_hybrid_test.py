from rag.retrieval import Retriever

def show(title, results):
    print(f"\n=== {title} ===")
    if not results:
        print("No results found.")
        return
    for i, x in enumerate(results, 1):
        c = x["chunk"]
        text = c.get("text", "")[:120].replace("\n", " ")
        print(f"#{i} | score={x['score']:.4f} | id={c.get('chunk_id')} | src={c.get('source')}")
        print(f"   {text}...")

if __name__ == "__main__":
    r = Retriever()
    r.load_index("vector_data_eval")
    q = "Which decision tree algorithms are mentioned?"

    show("SEMANTIC", r.search(q, 5))
    show("KEYWORD", r.search_keyword(q, 5))
    show("HYBRID (RRF)", r.search_hybrid(q, 5))