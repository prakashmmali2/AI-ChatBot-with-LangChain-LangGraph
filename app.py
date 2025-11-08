"""
Streamlit UI for the RAG Agent (Bonus Feature)
Run with: streamlit run app.py
"""

import streamlit as st
from rag_agent import setup_resources, build_agent
import time

# Page config
st.set_page_config(
    page_title="RAG Agent - Sustainability Q&A",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Agent - Sustainability Q&A")
st.markdown("Ask questions about renewable energy, climate policy, and sustainable transportation!")

# Initialize session state
if "resources" not in st.session_state:
    with st.spinner("Initializing agent (this may take a minute on first run)..."):
        try:
            st.session_state.resources = setup_resources()
            st.session_state.agent = build_agent(st.session_state.resources)
            st.session_state.initialized = True
        except Exception as e:
            st.error(f"Error initializing agent: {str(e)}")
            st.session_state.initialized = False
            st.stop()

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This RAG Agent uses:
    - **LangGraph** for workflow orchestration
    - **ChromaDB** for vector storage
    - **Hugging Face** embeddings and models
    - **RAG pipeline** for question answering
    
    The agent follows a 4-node workflow:
    1. **Plan** - Analyzes the question
    2. **Retrieve** - Finds relevant context
    3. **Answer** - Generates response
    4. **Reflect** - Validates the answer
    """)
    
    st.header("Example Questions")
    example_questions = [
        "What are the benefits of renewable energy?",
        "How does sustainable transportation work?",
        "What is climate policy?",
        "What are the impacts of renewable energy?",
    ]
    
    for eq in example_questions:
        if st.button(f"📌 {eq}", key=f"example_{eq}", use_container_width=True):
            st.session_state.question = eq

# Main area
question = st.text_input(
    "Ask a question:",
    value=st.session_state.get("question", ""),
    placeholder="e.g., What are the benefits of renewable energy?",
    key="question_input"
)

if st.button("Ask Question", type="primary", use_container_width=True) or question:
    if not question:
        st.warning("Please enter a question.")
        st.stop()
    
    # Process question
    with st.spinner("Processing your question..."):
        try:
            start_time = time.time()
            state = st.session_state.agent.invoke({"question": question})
            elapsed_time = time.time() - start_time
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Plan")
                st.info(state.get("plan", "N/A"))
                
                st.subheader("🔍 Retrieved Context")
                context = state.get("context", "")
                if context:
                    st.text_area("", context, height=150, disabled=True, label_visibility="collapsed")
                else:
                    st.info("No context retrieved.")
            
            with col2:
                st.subheader("💬 Answer")
                answer = state.get("answer", "No answer generated.")
                st.success(answer)
                
                st.subheader("🤔 Reflection")
                reflection = state.get("reflection", "N/A")
                st.warning(reflection)
            
            # Metrics
            st.markdown("---")
            st.metric("Processing Time", f"{elapsed_time:.2f} seconds")
            
        except Exception as e:
            st.error(f"Error processing question: {str(e)}")
            st.exception(e)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>Built with LangGraph, LangChain, ChromaDB, and Hugging Face</div>",
    unsafe_allow_html=True
)

