"""
Test script for the RAG Agent to verify all components work correctly.
"""

import sys
from pathlib import Path
from rag_agent import run_agent, evaluate_agent, setup_resources, build_agent

def test_basic_question():
    """Test a basic question to verify the agent works."""
    print("=" * 60)
    print("TEST 1: Basic Question Test")
    print("=" * 60)
    
    question = "What are the benefits of renewable energy?"
    print(f"\nQuestion: {question}\n")
    
    try:
        result = run_agent(question)
        print("\nResults:")
        print(f"Plan: {result['plan']}")
        print(f"Answer: {result['answer']}")
        print(f"Reflection: {result['reflection']}")
        print("\n✓ Test 1 passed!")
        return True
    except Exception as e:
        print(f"\n✗ Test 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_evaluation():
    """Test evaluation with reference answers."""
    print("\n" + "=" * 60)
    print("TEST 2: Evaluation Metrics Test")
    print("=" * 60)
    
    questions = [
        "What are the benefits of renewable energy?",
        "How does sustainable transportation work?",
        "What is climate policy?"
    ]
    
    reference_answers = [
        "Renewable energy sources reduce dependence on fossil fuels, lower greenhouse gas emissions, and contribute to energy security.",
        "Sustainable transportation includes public transit, electric vehicles, and active mobility options that reduce emissions.",
        "Climate policy combines carbon pricing, renewable energy targets, and international cooperation to address climate change."
    ]
    
    try:
        results = evaluate_agent(questions, reference_answers)
        
        print("\nEvaluation Results:")
        for i, result in enumerate(results, 1):
            print(f"\nQuestion {i}: {result['question']}")
            print(f"Answer: {result['answer'][:100]}...")
            if 'bleu_score' in result:
                print(f"BLEU: {result['bleu_score']:.3f}")
                print(f"ROUGE-L: {result['rouge_l_score']:.3f}")
                print(f"BERTScore: {result['bert_score']:.3f}")
        
        print("\n✓ Test 2 passed!")
        return True
    except Exception as e:
        print(f"\n✗ Test 2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_workflow_nodes():
    """Test that all workflow nodes execute correctly."""
    print("\n" + "=" * 60)
    print("TEST 3: Workflow Nodes Test")
    print("=" * 60)
    
    try:
        resources = setup_resources()
        agent = build_agent(resources)
        
        question = "What are renewable energy benefits?"
        print(f"\nQuestion: {question}\n")
        
        state = agent.invoke({"question": question})
        
        # Verify all nodes executed
        assert "plan" in state or state.get("plan"), "Plan node did not execute"
        assert "answer" in state or state.get("answer"), "Answer node did not execute"
        assert "reflection" in state or state.get("reflection"), "Reflection node did not execute"
        
        print("Plan:", state.get("plan"))
        print("Answer:", state.get("answer")[:100] + "..." if len(state.get("answer", "")) > 100 else state.get("answer"))
        print("Reflection:", state.get("reflection"))
        
        print("\n✓ Test 3 passed! All nodes executed successfully.")
        return True
    except Exception as e:
        print(f"\n✗ Test 3 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\nStarting RAG Agent Tests...\n")
    
    tests = [
        test_basic_question,
        test_evaluation,
        test_workflow_nodes,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"\n✗ Test {test.__name__} crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Summary: {passed} passed, {failed} failed")
    print("=" * 60)
    
    sys.exit(0 if failed == 0 else 1)

