"""
RAG-powered LangGraph agent that answers sustainability questions using local resources.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, TypedDict

import numpy as np
from langchain.prompts import PromptTemplate
from langchain.schema import BaseRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFacePipeline
from langgraph.graph import END, StateGraph
from transformers import pipeline
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk


LOGGER = logging.getLogger("rag_agent")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"


class AgentState(TypedDict, total=False):
    question: str
    need_retrieval: bool
    retrieved_docs: List[str]
    context: str
    plan: str
    answer: str
    reflection: str


@dataclass
class RAGResources:
    embeddings: HuggingFaceEmbeddings
    vector_store: Chroma
    retriever: BaseRetriever
    llm: HuggingFacePipeline


def load_documents(data_path: Path) -> List:
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found at {data_path}")

    loader = DirectoryLoader(
        str(data_path),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    LOGGER.info("Loaded %d source documents", len(documents))
    return documents


def build_vector_store(documents, embeddings: HuggingFaceEmbeddings) -> Chroma:
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    splits = splitter.split_documents(documents)
    LOGGER.info("Created %d document chunks", len(splits))

    # Clear existing Chroma directory if it exists
    if CHROMA_DIR.exists():
        LOGGER.info("Clearing existing Chroma directory at %s", CHROMA_DIR)
        try:
            shutil.rmtree(CHROMA_DIR)
        except Exception as e:
            LOGGER.warning("Error clearing Chroma directory: %s", e)
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    else:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    LOGGER.info("Vector store persisted to %s", CHROMA_DIR)
    return vector_store


def setup_resources() -> RAGResources:
    LOGGER.info("Initializing Hugging Face embeddings (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    documents = load_documents(DATA_DIR)
    vector_store = build_vector_store(documents, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    LOGGER.info("Loading text generation model (flan-t5-small)...")
    text_pipeline = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_new_tokens=256,
        repetition_penalty=1.05,
    )
    llm = HuggingFacePipeline(pipeline=text_pipeline)

    return RAGResources(
        embeddings=embeddings,
        vector_store=vector_store,
        retriever=retriever,
        llm=llm,
    )


def should_retrieve(question: str) -> bool:
    keywords = {"define", "what", "how", "why", "benefit", "impact", "policy", "energy"}
    tokens = set(question.lower().split())
    return bool(tokens & keywords) or len(question.split()) >= 4


def plan_node(state: AgentState) -> AgentState:
    question = state["question"]
    need_retrieval = should_retrieve(question)
    plan_message = (
        "Identify intent, then fetch background knowledge." if need_retrieval else "Question is simple; answer directly."
    )
    LOGGER.info("[plan] decision=retrieve=%s", need_retrieval)
    return {"need_retrieval": need_retrieval, "plan": plan_message}


def retrieve_node(state: AgentState, resources: RAGResources) -> AgentState:
    question = state.get("question", "")
    if not question:
        LOGGER.warning("[retrieve] No question found in state")
        return {"retrieved_docs": [], "context": "No question provided."}

    try:
        docs = resources.retriever.get_relevant_documents(question)
        snippets = [doc.page_content for doc in docs] if docs else []
        LOGGER.info("[retrieve] Retrieved %d candidate chunks", len(snippets))
        context = "\n".join(snippets) if snippets else "No relevant documents found."
        return {"retrieved_docs": snippets, "context": context}
    except Exception as e:
        LOGGER.error("[retrieve] Error during retrieval: %s", e)
        return {"retrieved_docs": [], "context": f"Retrieval error: {str(e)}"}


ANSWER_TEMPLATE = PromptTemplate.from_template(
    """
You are a helpful sustainability analyst. Use the provided context to answer the question.

Context:
{context}

Question: {question}

Craft a concise answer (2-4 sentences) that directly addresses the question. Cite facts from the context when possible.
"""
)


def answer_node(state: AgentState, resources: RAGResources) -> AgentState:
    context = state.get("context", "")
    question = state.get("question", "")
    
    # If no context was retrieved (skipped retrieval), use a fallback
    if not context or context.strip() == "":
        context = "No specific context available. Answer based on general knowledge about sustainability, renewable energy, climate policy, and environmental topics."
    
    try:
        prompt = ANSWER_TEMPLATE.format(context=context, question=question)
        LOGGER.info("[answer] Generating response with retrieved context length=%d", len(context))
        response = resources.llm.invoke(prompt)
        
        # Handle different response formats
        if isinstance(response, str):
            answer = response.strip()
        elif isinstance(response, dict):
            answer = response.get("generated_text", str(response)).strip()
        elif isinstance(response, list) and len(response) > 0:
            if isinstance(response[0], dict):
                answer = response[0].get("generated_text", str(response[0])).strip()
            else:
                answer = str(response[0]).strip()
        else:
            answer = str(response).strip()
        
        if not answer:
            answer = "I apologize, but I could not generate a proper answer. Please try rephrasing your question."
            
        return {"answer": answer}
    except Exception as e:
        LOGGER.error("[answer] Error generating answer: %s", e)
        return {"answer": f"Error generating answer: {str(e)}"}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def reflect_node(state: AgentState, resources: RAGResources) -> AgentState:
    answer = state.get("answer", "")
    question = state.get("question", "")
    
    if not answer:
        reflection = "No answer generated to evaluate."
        LOGGER.info("[reflect] %s", reflection)
        return {"reflection": reflection}
    
    if not question:
        reflection = "No question found for evaluation."
        LOGGER.info("[reflect] %s", reflection)
        return {"reflection": reflection}
    
    try:
        question_vec = np.array(resources.embeddings.embed_query(question))
        answer_vec = np.array(resources.embeddings.embed_query(answer))
        score = cosine_similarity(question_vec, answer_vec)
        verdict = "relevant" if score >= 0.6 else "possibly off-topic"
        completeness = "complete" if len(answer.split()) >= 10 else "brief"
        reflection = f"Relevance score={score:.2f}. The answer appears {verdict} and {completeness}."
        LOGGER.info("[reflect] %s", reflection)
        return {"reflection": reflection}
    except Exception as e:
        LOGGER.error("[reflect] Error during reflection: %s", e)
        return {"reflection": f"Reflection evaluation failed: {str(e)}"}


def build_agent(resources: RAGResources):
    graph = StateGraph(AgentState)

    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", lambda state: retrieve_node(state, resources))
    graph.add_node("answer", lambda state: answer_node(state, resources))
    graph.add_node("reflect", lambda state: reflect_node(state, resources))

    graph.set_entry_point("plan")

    def route_from_plan(state: AgentState) -> str:
        need_retrieval = state.get("need_retrieval", True)
        LOGGER.info("[router] Routing to 'retrieve'=%s", need_retrieval)
        return "retrieve" if need_retrieval else "answer"

    graph.add_conditional_edges(
        "plan", 
        route_from_plan, 
        {
            "retrieve": "retrieve",
            "answer": "answer"
        }
    )
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "reflect")
    graph.add_edge("reflect", END)

    return graph.compile()


def run_agent(question: str, resources: Optional[RAGResources] = None) -> Dict[str, str]:
    if resources is None:
        resources = setup_resources()

    agent = build_agent(resources)
    final_state = agent.invoke({"question": question})
    return {
        "plan": final_state.get("plan", ""),
        "context": final_state.get("context", ""),
        "answer": final_state.get("answer", ""),
        "reflection": final_state.get("reflection", ""),
    }


def calculate_bleu_score(reference: str, candidate: str) -> float:
    """Calculate BLEU score between reference and candidate text."""
    try:
        # Download required NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        ref_tokens = word_tokenize(reference.lower())
        cand_tokens = word_tokenize(candidate.lower())
        
        if len(ref_tokens) == 0 or len(cand_tokens) == 0:
            return 0.0
        
        # Use smoothing function to handle cases where n-grams don't match
        smoothing = SmoothingFunction().method1
        score = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothing)
        return float(score)
    except Exception as e:
        LOGGER.warning("Error calculating BLEU score: %s", e)
        return 0.0


def calculate_rouge_l_score(reference: str, candidate: str) -> float:
    """Calculate ROUGE-L (Longest Common Subsequence) F1 score."""
    try:
        ref_words = reference.lower().split()
        cand_words = candidate.lower().split()
        
        if len(ref_words) == 0 or len(cand_words) == 0:
            return 0.0
        
        # Find longest common subsequence
        def lcs_length(x, y):
            m, n = len(x), len(y)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if x[i-1] == y[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            return dp[m][n]
        
        lcs = lcs_length(ref_words, cand_words)
        
        if lcs == 0:
            return 0.0
        
        precision = lcs / len(cand_words) if len(cand_words) > 0 else 0.0
        recall = lcs / len(ref_words) if len(ref_words) > 0 else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return float(f1)
    except Exception as e:
        LOGGER.warning("Error calculating ROUGE-L score: %s", e)
        return 0.0


def calculate_bert_score(reference: str, candidate: str, embeddings_model) -> float:
    """Calculate BERTScore using cosine similarity of embeddings."""
    try:
        ref_emb = np.array(embeddings_model.embed_query(reference))
        cand_emb = np.array(embeddings_model.embed_query(candidate))
        score = cosine_similarity(ref_emb, cand_emb)
        return float(score)
    except Exception as e:
        LOGGER.warning("Error calculating BERTScore: %s", e)
        return 0.0


def evaluate_agent(
    questions: List[str], 
    reference_answers: Optional[List[str]] = None,
    resources: Optional[RAGResources] = None
) -> List[Dict[str, str]]:
    """
    Evaluate agent on a list of questions with optional reference answers.
    Returns metrics including BLEU, ROUGE-L, and BERTScore if references provided.
    """
    LOGGER.info("Running evaluation on %d questions", len(questions))
    
    if resources is None:
        resources = setup_resources()
    agent = build_agent(resources)
    
    results = []
    for idx, question in enumerate(questions):
        LOGGER.info("Evaluating question %d/%d: %s", idx + 1, len(questions), question[:50])
        state = agent.invoke({"question": question})
        
        answer = state.get("answer", "")
        reflection = state.get("reflection", "")
        
        result = {
            "question": question,
            "answer": answer,
            "reflection": reflection,
        }
        
        # Calculate metrics if reference answers provided
        if reference_answers and idx < len(reference_answers):
            reference = reference_answers[idx]
            result["reference_answer"] = reference
            result["bleu_score"] = calculate_bleu_score(reference, answer)
            result["rouge_l_score"] = calculate_rouge_l_score(reference, answer)
            result["bert_score"] = calculate_bert_score(reference, answer, resources.embeddings)
            
            LOGGER.info(
                "Question %d metrics - BLEU: %.3f, ROUGE-L: %.3f, BERTScore: %.3f",
                idx + 1, result["bleu_score"], result["rouge_l_score"], result["bert_score"]
            )
        
        results.append(result)
        LOGGER.info("Evaluation reflection: %s", reflection)
    
    return results


def interactive_loop():
    try:
        resources = setup_resources()
        agent = build_agent(resources)
        print("=" * 60)
        print("RAG Agent ready. Ask a question (type 'exit' to quit).")
        print("=" * 60 + "\n")
        while True:
            try:
                question = input("Question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not question or question.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            try:
                state = agent.invoke({"question": question})
                print("\n" + "=" * 60)
                print("--- Plan ---")
                print(state.get("plan", "N/A"))
                print("\n--- Answer ---")
                print(state.get("answer", "No answer generated."))
                print("\n--- Reflection ---")
                print(state.get("reflection", "No reflection available."))
                print("=" * 60 + "\n")
            except Exception as e:
                LOGGER.error("Error processing question: %s", e)
                print(f"\nError: {str(e)}\n")
    except Exception as e:
        LOGGER.error("Error initializing agent: %s", e)
        print(f"Failed to initialize agent: {str(e)}")
        print("Please check that all dependencies are installed and data directory exists.")


if __name__ == "__main__":
    interactive_loop()

