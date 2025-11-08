# LangGraph RAG Agent

This project implements a complete RAG (Retrieval-Augmented Generation) agent using LangGraph that answers questions from a knowledge base about sustainability topics. The agent follows a structured 4-node workflow with evaluation metrics.

## 🚀 Quick Start

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # macOS/Linux
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the interactive agent:**
   ```bash
   python rag_agent.py
   ```

4. **Ask a question:**
   Enter a prompt such as `What are the benefits of renewable energy?` and review the plan, answer, and reflection steps.

## 📋 Features

### Core Functionality
- ✅ **4-Node LangGraph Workflow**: plan → retrieve → answer → reflect
- ✅ **RAG Pipeline**: Retrieves relevant context from knowledge base
- ✅ **Local Execution**: No API keys or external services required
- ✅ **Error Handling**: Robust error handling throughout the pipeline
- ✅ **Logging**: Detailed logging at each step

### Evaluation Metrics
- ✅ **BLEU Score**: Measures n-gram overlap between reference and generated answers
- ✅ **ROUGE-L Score**: Calculates longest common subsequence F1 score
- ✅ **BERTScore**: Uses embedding similarity for semantic evaluation
- ✅ **Reflection**: Cosine similarity between question and answer embeddings

### Bonus Features
- ✅ **Streamlit UI**: Interactive web interface (run `streamlit run app.py`)
- ✅ **Evaluation Script**: Comprehensive evaluation with metrics (`python evaluate_agent.py`)
- ✅ **Test Suite**: Automated tests (`python test_agent.py`)

## 🏗️ Implementation Details

### Architecture

**LangGraph Workflow:**
1. **Plan Node**: Analyzes the question and determines if retrieval is needed
2. **Retrieve Node**: Fetches relevant documents from the vector database
3. **Answer Node**: Generates answer using LLM with retrieved context
4. **Reflect Node**: Evaluates answer relevance using cosine similarity

**Technologies:**
- **LangGraph**: Workflow orchestration and state management
- **LangChain**: Document loading, text splitting, and LLM integration
- **ChromaDB**: Vector database for storing embeddings
- **Hugging Face**: 
  - `sentence-transformers/all-MiniLM-L6-v2` for embeddings
  - `google/flan-t5-small` for text generation
- **NLTK**: For BLEU and ROUGE-L calculations

### Knowledge Base
Three curated text files in `data/`:
- `renewable_energy.txt` - Benefits and impacts of renewable energy
- `climate_policy.txt` - Climate policy strategies
- `sustainable_transport.txt` - Sustainable transportation methods

### Vector Store
- Uses ChromaDB with persistent storage in `chroma_db/`
- Sentence embeddings with 600-character chunks (80-char overlap)
- Retrieves top 4 most relevant chunks per question

## 📁 Project Structure

```
.
├── rag_agent.py           # Main agent implementation
├── test_agent.py          # Test suite
├── evaluate_agent.py      # Evaluation script with metrics
├── app.py                 # Streamlit UI (bonus)
├── requirements.txt       # Dependencies
├── README.md             # This file
├── data/                 # Knowledge base documents
│   ├── renewable_energy.txt
│   ├── climate_policy.txt
│   └── sustainable_transport.txt
└── chroma_db/            # Vector database (created at runtime)
```

## 🔧 Usage Examples

### Interactive Mode
```bash
python rag_agent.py
```

### Programmatic Usage
```python
from rag_agent import run_agent

result = run_agent("What are the benefits of renewable energy?")
print(result["answer"])
```

### Evaluation
```bash
python evaluate_agent.py
```

### Streamlit UI
```bash
streamlit run app.py
```

### Testing
```bash
python test_agent.py
```

## 📊 Evaluation Metrics

The agent includes three evaluation metrics:

1. **BLEU Score**: Measures precision of n-gram matches
2. **ROUGE-L**: Measures recall of longest common subsequence
3. **BERTScore**: Semantic similarity using embeddings

Run `python evaluate_agent.py` to see metrics on test questions.

## 🐛 Troubleshooting

**Issue: Import errors**
- Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue: NLTK data missing**
- The code automatically downloads required NLTK data on first run

**Issue: Slow first run**
- First run downloads models (~500MB). Subsequent runs are faster.

**Issue: ChromaDB errors**
- Delete `chroma_db/` directory and rerun to rebuild the vector store

## 📝 Notes

- The first run may take 2-5 minutes to download models
- All models and embeddings run locally - no internet required after first run
- Edit files in `data/` to customize the knowledge base
- The agent automatically rebuilds the vector store on each run

## 🎯 Assignment Requirements Checklist

- ✅ LangGraph workflow with 4 nodes (plan, retrieve, answer, reflect)
- ✅ RAG pipeline with ChromaDB vector store
- ✅ Hugging Face embeddings and LLM (no API keys)
- ✅ Logging at each step
- ✅ Error handling
- ✅ Evaluation metrics (BLEU, ROUGE-L, BERTScore)
- ✅ Requirements.txt
- ✅ README with setup instructions
- ✅ Bonus: Streamlit UI
- ✅ Bonus: Evaluation script

