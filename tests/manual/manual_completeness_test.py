
from rag.generator import AnswerGenerator

generator = AnswerGenerator()

# Unanswerable Answer
question = "What is the exact accuracy of the Random Forest model?"

expected_answer = "The exact accuracy is not provided in the study material."

generated_answer = "The Random Forest model achieved 95% accuracy."

result = generator.evaluate_answer_completeness(
    question=question,
    expected_answer=expected_answer,
    generated_answer=generated_answer
)

print("\nUNANSWERABLE TEST")
print("Score:", result["completeness_score"])
print("Required:", result["required_points"])
print("Covered:", result["covered_points"])
print("Missing:", result["missing_points"])
print("Reason:", result["reason"])
