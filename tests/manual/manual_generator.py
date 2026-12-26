from rag.generator import AnswerGenerator

generator = AnswerGenerator()

query = "What is Machine Learning?"

retrieved_chunks = [
    {
        "chunk": {
            "text": "Machine Learning is a branch of Artificial Intelligence. It enables computers to learn patterns from data and make predictions without being explicitly programmed."
        },
        "score": 0.85
    },
    {
        "chunk": {
            "text": "Machine Learning algorithms improve their performance by identifying patterns in training data."
        },
        "score": 0.78
    }
]

answer = generator.generate_answer(query, retrieved_chunks)

print("\nGENERATED ANSWER")
print(answer)