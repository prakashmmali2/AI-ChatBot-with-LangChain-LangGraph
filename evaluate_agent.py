"""
Evaluation script for the RAG Agent with BLEU, ROUGE-L, and BERTScore metrics.
"""

from rag_agent import evaluate_agent
import json

def main():
    # Test questions
    questions = [
        "What are the benefits of renewable energy?",
        "How does sustainable transportation work?",
        "What is climate policy?",
        "What are the impacts of renewable energy on the environment?",
        "How can we reduce carbon emissions?"
    ]
    
    # Reference answers for evaluation
    reference_answers = [
        "Renewable energy sources reduce dependence on fossil fuels, lower greenhouse gas emissions, and contribute to energy security. They create local jobs and drive innovation in energy storage technologies.",
        "Sustainable transportation includes public transit expansion, electric vehicles, active mobility options like cycling, and efficient logistics. Integrating renewable-powered charging infrastructure helps decrease emissions.",
        "Effective climate policy combines carbon pricing, renewable energy targets, and energy efficiency standards. International cooperation and technology transfer are crucial for scaling climate solutions.",
        "Renewable energy reduces greenhouse gas emissions, decreases air pollution, and helps mitigate climate change impacts. It also diversifies energy supply and reduces vulnerability to price spikes.",
        "We can reduce carbon emissions by transitioning to renewable energy sources, improving energy efficiency, expanding public transportation, and implementing carbon pricing policies."
    ]
    
    print("=" * 80)
    print("RAG Agent Evaluation with BLEU, ROUGE-L, and BERTScore Metrics")
    print("=" * 80)
    print(f"\nEvaluating {len(questions)} questions...\n")
    
    # Run evaluation
    results = evaluate_agent(questions, reference_answers)
    
    # Calculate average metrics
    avg_bleu = sum(r.get("bleu_score", 0) for r in results) / len(results)
    avg_rouge = sum(r.get("rouge_l_score", 0) for r in results) / len(results)
    avg_bert = sum(r.get("bert_score", 0) for r in results) / len(results)
    
    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"\nAverage BLEU Score: {avg_bleu:.3f}")
    print(f"Average ROUGE-L Score: {avg_rouge:.3f}")
    print(f"Average BERTScore: {avg_bert:.3f}")
    
    # Print detailed results
    print("\n" + "=" * 80)
    print("DETAILED RESULTS")
    print("=" * 80)
    
    for i, result in enumerate(results, 1):
        print(f"\n--- Question {i} ---")
        print(f"Q: {result['question']}")
        print(f"A: {result['answer']}")
        if 'bleu_score' in result:
            print(f"BLEU: {result['bleu_score']:.3f} | ROUGE-L: {result['rouge_l_score']:.3f} | BERTScore: {result['bert_score']:.3f}")
        print(f"Reflection: {result['reflection']}")
    
    # Save results to JSON
    output_file = "evaluation_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "avg_bleu": avg_bleu,
                "avg_rouge_l": avg_rouge,
                "avg_bert_score": avg_bert
            },
            "results": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()

