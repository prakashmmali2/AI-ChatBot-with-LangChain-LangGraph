RAG Agent for Sustainability Questions
=====================================

Overview
--------
This is a Retrieval-Augmented Generation (RAG) powered LangGraph agent designed to answer questions related to sustainability, renewable energy, climate policy, and environmental topics. The agent uses local resources (text documents) to provide informed, context-aware responses. It leverages HuggingFace models for embeddings and text generation, with Chroma as the vector database for document retrieval.

Key Features
------------
- Intelligent question routing: Determines if retrieval is needed based on question complexity and keywords.
- Document retrieval: Fetches relevant context from a local knowledge base.
- Answer generation: Uses a fine-tuned language model (FLAN-T5) to generate concise, factual answers.
- Self-reflection: Evaluates answer relevance and completeness using embedding similarity.
- Interactive mode: Command-line interface for real-time questioning.
- Evaluation metrics: Supports BLEU, ROUGE-L, and BERTScore calculations for performance assessment.
- Modular design: Built with LangGraph for easy extension and customization.

Installation
------------
1. Ensure Python 3.8+ is installed on your system.

2. Install required dependencies:
   pip install langchain langchain-community langchain-huggingface transformers langgraph nltk numpy

3. Download NLTK data (if not already present):
   python -c "import nltk; nltk.download('punkt')"

4. Place your sustainability-related text documents (.txt files) in the 'data/' directory relative to the script location.

Usage
-----
1. Prepare your data:
   - Create a 'data/' directory in the same folder as rag_agent.py.
   - Add .txt files containing sustainability information (e.g., articles, reports, policies).

2. Run the interactive agent:
   python rag_agent.py

3. In the interactive prompt:
   - Type your sustainability-related question.
   - The agent will process it and provide an answer with plan, context, and reflection.
   - Type 'exit' or 'quit' to end the session.

4. For programmatic use:
   from rag_agent import run_agent, setup_resources

   resources = setup_resources()
   result = run_agent("What are the benefits of renewable energy?", resources)
   print(result['answer'])

Evaluation
----------
To evaluate the agent's performance on a set of questions:

from rag_agent import evaluate_agent, setup_resources

questions = ["What is climate change?", "How does solar energy work?"]
reference_answers = ["Climate change is...", "Solar energy converts..."]  # Optional

resources = setup_resources()
results = evaluate_agent(questions, reference_answers, resources)

for result in results:
    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer']}")
    if 'bleu_score' in result:
        print(f"BLEU: {result['bleu_score']:.3f}, ROUGE-L: {result['rouge_l_score']:.3f}, BERTScore: {result['bert_score']:.3f}")

Configuration
-------------
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (customizable in setup_resources())
- Text generation model: google/flan-t5-small (customizable in setup_resources())
- Vector store: Chroma with persistence to 'chroma_db/' directory
- Retrieval: Top-4 similar chunks per query
- Chunk size: 600 characters with 80-character overlap

Dependencies
------------
- langchain
- langchain-community
- langchain-huggingface
- transformers
- langgraph
- nltk
- numpy
- torch (automatically installed with transformers)

Troubleshooting
---------------
- If you encounter import errors, ensure all dependencies are installed.
- For CUDA-related issues, the models will fall back to CPU if GPU is unavailable.
- If the data directory is missing, the script will raise a FileNotFoundError.
- Clear the 'chroma_db/' directory if you want to rebuild the vector store with new data.

License
-------
This project is provided as-is for educational and research purposes. Please check individual library licenses for commercial use.

Contact
-------
For questions or contributions, please refer to the code comments or modify as needed.
