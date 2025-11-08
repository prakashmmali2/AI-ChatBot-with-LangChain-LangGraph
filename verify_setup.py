"""
Quick verification script to check if all dependencies are installed correctly.
"""

import sys

def check_imports():
    """Check if all required packages can be imported."""
    print("Checking imports...")
    
    imports = [
        ("langchain", "LangChain"),
        ("langchain_community", "LangChain Community"),
        ("langgraph", "LangGraph"),
        ("chromadb", "ChromaDB"),
        ("sentence_transformers", "Sentence Transformers"),
        ("transformers", "Transformers"),
        ("nltk", "NLTK"),
        ("numpy", "NumPy"),
    ]
    
    failed = []
    for module, name in imports:
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name}: {e}")
            failed.append(name)
    
    if failed:
        print(f"\n✗ Failed to import: {', '.join(failed)}")
        print("Please install missing packages: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All imports successful!")
        return True


def check_data_files():
    """Check if data directory and files exist."""
    print("\nChecking data files...")
    from pathlib import Path
    
    data_dir = Path(__file__).parent / "data"
    if not data_dir.exists():
        print(f"✗ Data directory not found: {data_dir}")
        return False
    
    txt_files = list(data_dir.glob("*.txt"))
    if not txt_files:
        print(f"✗ No .txt files found in {data_dir}")
        return False
    
    print(f"✓ Found {len(txt_files)} data file(s):")
    for f in txt_files:
        print(f"  - {f.name}")
    
    return True


def check_rag_agent():
    """Check if rag_agent module can be imported."""
    print("\nChecking rag_agent module...")
    try:
        import rag_agent
        print("✓ rag_agent module imported successfully")
        
        # Check if key functions exist
        functions = [
            "setup_resources",
            "build_agent",
            "run_agent",
            "evaluate_agent",
            "interactive_loop",
        ]
        
        for func in functions:
            if hasattr(rag_agent, func):
                print(f"  ✓ {func}")
            else:
                print(f"  ✗ {func} not found")
                return False
        
        return True
    except Exception as e:
        print(f"✗ Error importing rag_agent: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("RAG Agent Setup Verification")
    print("=" * 60)
    
    checks = [
        ("Imports", check_imports),
        ("Data Files", check_data_files),
        ("RAG Agent Module", check_rag_agent),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} check failed: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n✓ All checks passed! You're ready to run the agent.")
        print("\nNext steps:")
        print("  1. Run interactive agent: python rag_agent.py")
        print("  2. Run evaluation: python evaluate_agent.py")
        print("  3. Run tests: python test_agent.py")
        print("  4. Run Streamlit UI: streamlit run app.py")
    else:
        print("\n✗ Some checks failed. Please fix the issues above.")
        sys.exit(1)


if __name__ == "__main__":
    main()

