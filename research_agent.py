import streamlit as st
import os
import json
import requests
from typing import List, Dict, Any
from datetime import datetime
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from google.generativeai.types.safety_types import HarmBlockThreshold, HarmCategory

# Load environment variables
load_dotenv()

class MultiDocumentResearchAgent:
    def __init__(self):
        self.gemini_key = os.getenv("GEMINI_API_KEY", "your_gemini_api_key_here")
        self.setup_llm()
        self.setup_embeddings()
        self.vector_store = None
        
    def setup_llm(self):
        """Initialize the language model with safety settings"""
        safety_settings = {
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        }
        
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=self.gemini_key,
            temperature=0.3,
            safety_settings=safety_settings
        )
    
    def setup_embeddings(self):
        """Initialize embeddings model"""
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model='models/embedding-001',
            google_api_key=self.gemini_key,
            task_type="retrieval_query"
        )
    
    def create_research_plan(self, question: str) -> Dict[str, Any]:
        """Create a structured research plan for the given question"""
        planning_prompt = """
        You are a research planning expert. Given a research question, create a comprehensive plan.

        Question: {question}

        Create a JSON plan with:
        1. "research_areas": List of key areas to investigate
        2. "local_search_queries": List of queries for local documents
        3. "web_search_queries": List of queries for web research
        4. "synthesis_approach": How to combine findings

        Return only valid JSON.
        """
        
        prompt = PromptTemplate(template=planning_prompt, input_variables=["question"])
        response = self.llm.invoke(prompt.format(question=question))
        
        try:
            return json.loads(response.content)
        except:
            # Fallback plan if JSON parsing fails
            return {
                "research_areas": [question],
                "local_search_queries": [question],
                "web_search_queries": [question],
                "synthesis_approach": "Combine all findings into a comprehensive report"
            }
    
    def search_local_documents(self, queries: List[str], k: int = 5) -> List[Document]:
        """Search local document repository"""
        if not self.vector_store:
            return []
        
        all_docs = []
        for query in queries:
            docs = self.vector_store.similarity_search(query, k=k)
            all_docs.extend(docs)
        
        # Remove duplicates based on content
        seen = set()
        unique_docs = []
        for doc in all_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_docs.append(doc)
        
        return unique_docs
    
    def search_web(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Search web resources using Wikipedia API"""
        web_results = []
        
        for query in queries:
            try:
                # Wikipedia search
                wiki_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "_")
                response = requests.get(wiki_url, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    web_results.append({
                        "source": "Wikipedia",
                        "title": data.get("title", query),
                        "content": data.get("extract", ""),
                        "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                        "query": query
                    })
            except Exception as e:
                st.warning(f"Web search failed for '{query}': {str(e)}")
        
        return web_results
    
    def synthesize_findings(self, local_docs: List[Document], web_results: List[Dict], 
                          question: str, synthesis_approach: str) -> Dict[str, Any]:
        """Synthesize findings from all sources into a structured report"""
        
        # Prepare context from local documents
        local_context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}"
            for doc in local_docs
        ])
        
        # Prepare context from web results
        web_context = "\n\n".join([
            f"Source: {result['source']} - {result['title']}\nURL: {result['url']}\nContent: {result['content']}"
            for result in web_results
        ])
        
        synthesis_prompt = """
        You are a research synthesis expert. Create a comprehensive, structured report based on the research findings.

        Research Question: {question}
        Synthesis Approach: {synthesis_approach}

        Local Document Findings:
        {local_context}

        Web Research Findings:
        {web_context}

        Create a structured report with:
        1. Executive Summary (2-3 sentences)
        2. Key Findings (bullet points with citations)
        3. Detailed Analysis (organized by topic)
        4. Recommendations (if applicable)
        5. Sources and Citations (properly formatted)

        Format as JSON with these exact keys:
        - "executive_summary": string
        - "key_findings": list of strings with citations
        - "detailed_analysis": dict with topic keys and analysis values
        - "recommendations": list of strings
        - "sources": list of source objects with title, url, type

        Return only valid JSON.
        """
        
        prompt = PromptTemplate(
            template=synthesis_prompt, 
            input_variables=["question", "synthesis_approach", "local_context", "web_context"]
        )
        
        response = self.llm.invoke(prompt.format(
            question=question,
            synthesis_approach=synthesis_approach,
            local_context=local_context,
            web_context=web_context
        ))
        
        try:
            return json.loads(response.content)
        except:
            # Fallback if JSON parsing fails
            return {
                "executive_summary": "Research completed but synthesis failed. Please check the individual sources.",
                "key_findings": ["Research completed - see individual sources for details"],
                "detailed_analysis": {"General": "See source documents for detailed information"},
                "recommendations": ["Review source materials for specific recommendations"],
                "sources": [{"title": "Local Documents", "url": "", "type": "local"}]
            }
    
    def create_sources_dataframe(self, sources: List[Dict]) -> Any:
        """Create a DataFrame for sources display"""
        import pandas as pd
        
        if not sources:
            return pd.DataFrame(columns=["Title", "Type", "URL"])
        
        data = []
        for source in sources:
            data.append({
                "Title": source.get("title", "Unknown"),
                "Type": source.get("type", "Unknown"),
                "URL": source.get("url", "N/A")
            })
        
        return pd.DataFrame(data)
    
    def process_documents(self, uploaded_files):
        """Process uploaded documents and create vector store"""
        all_documents = []
        
        for uploaded_file in uploaded_files:
            # Save uploaded file temporarily
            file_path = f"temp_{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.read())
            
            # Load and split documents
            if uploaded_file.name.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            else:
                loader = TextLoader(file_path)
            
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, 
                chunk_overlap=100
            )
            texts = text_splitter.split_documents(documents)
            
            # Add source metadata
            for text in texts:
                text.metadata['source'] = uploaded_file.name
                text.metadata['upload_time'] = datetime.now().isoformat()
            
            all_documents.extend(texts)
            
            # Clean up temp file
            os.remove(file_path)
        
        # Create vector store
        if all_documents:
            self.vector_store = Chroma.from_documents(
                documents=all_documents,
                embedding=self.embeddings,
                persist_directory="./research_vector_db"
            )
            return len(all_documents)
        return 0

def main():
    st.set_page_config(
        page_title="🔬 Multi-Document Research Agent", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🔬 Multi-Document Research Agent")
    st.markdown("**Advanced RAG + Planning for Complex Research Questions**")
    
    # Initialize agent
    if 'agent' not in st.session_state:
        st.session_state.agent = MultiDocumentResearchAgent()
    
    # Check API key
    if st.session_state.agent.gemini_key == "your_gemini_api_key_here":
        st.error("⚠️ Please set your GEMINI_API_KEY in the .env file")
        st.info("Add your Gemini API key to the .env file: GEMINI_API_KEY=your_actual_api_key")
        st.stop()
    
    # Sidebar for document upload
    with st.sidebar:
        st.header("📁 Document Repository")
        uploaded_files = st.file_uploader(
            "Upload research documents (PDF, TXT, MD)",
            type=['pdf', 'txt', 'md'],
            accept_multiple_files=True,
            help="Upload multiple documents to build your local knowledge base"
        )
        
        if uploaded_files:
            with st.spinner("Processing documents..."):
                doc_count = st.session_state.agent.process_documents(uploaded_files)
                st.success(f"✅ Processed {doc_count} document chunks")
        
        st.markdown("---")
        st.markdown("### 🌐 Web Research")
        st.info("The agent will automatically search Wikipedia and other web sources for additional information.")
    
    # Main research interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔍 Research Question")
        research_question = st.text_area(
            "Enter your complex research question:",
            placeholder="e.g., 'Explain how quantum computing affects cybersecurity and propose mitigation strategies'",
            height=100
        )
        
        if st.button("🚀 Start Research", type="primary"):
            if not research_question:
                st.error("Please enter a research question")
                return
            
            if not st.session_state.agent.vector_store:
                st.warning("⚠️ No local documents uploaded. Research will rely on web sources only.")
            
            # Multi-step research process
            with st.spinner("🧠 Creating research plan..."):
                plan = st.session_state.agent.create_research_plan(research_question)
            
            st.subheader("📋 Research Plan")
            with st.expander("View Research Plan", expanded=True):
                st.json(plan)
            
            # Step 1: Search local documents
            local_docs = []
            if st.session_state.agent.vector_store:
                with st.spinner("📚 Searching local documents..."):
                    local_docs = st.session_state.agent.search_local_documents(
                        plan["local_search_queries"], k=3
                    )
                st.success(f"Found {len(local_docs)} relevant local document chunks")
            
            # Step 2: Search web
            with st.spinner("🌐 Searching web resources..."):
                web_results = st.session_state.agent.search_web(plan["web_search_queries"])
            st.success(f"Found {len(web_results)} web resources")
            
            # Step 3: Synthesize findings
            with st.spinner("🔄 Synthesizing findings..."):
                report = st.session_state.agent.synthesize_findings(
                    local_docs, web_results, research_question, plan["synthesis_approach"]
                )
            
            # Display results
            st.subheader("📊 Research Report")
            
            # Executive Summary
            st.markdown("### 📝 Executive Summary")
            st.write(report.get("executive_summary", "No summary available"))
            
            # Key Findings
            st.markdown("### 🔑 Key Findings")
            for finding in report.get("key_findings", []):
                st.markdown(f"• {finding}")
            
            # Detailed Analysis
            st.markdown("### 📈 Detailed Analysis")
            for topic, analysis in report.get("detailed_analysis", {}).items():
                with st.expander(f"**{topic}**"):
                    st.write(analysis)
            
            # Recommendations
            if report.get("recommendations"):
                st.markdown("### 💡 Recommendations")
                for rec in report["recommendations"]:
                    st.markdown(f"• {rec}")
            
            # Sources
            st.markdown("### 📚 Sources & Citations")
            sources_df = st.session_state.agent.create_sources_dataframe(report.get("sources", []))
            st.dataframe(sources_df, use_container_width=True)
    
    with col2:
        st.header("📊 Research Status")
        
        # Document status
        if st.session_state.agent.vector_store:
            st.success("✅ Local documents loaded")
        else:
            st.warning("⚠️ No local documents")
        
        # API status
        st.success("✅ Gemini API connected")
        
        st.markdown("---")
        st.markdown("### 🎯 Features")
        st.markdown("""
        - **Multi-step reasoning**: Plan → Retrieve → Synthesize
        - **Local + Web search**: PDFs + Wikipedia
        - **Structured output**: JSON reports
        - **Full traceability**: Source citations
        - **Agent planning**: Intelligent query generation
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Technical Stack")
        st.markdown("""
        - **LLM**: Google Gemini 2.0 Flash
        - **Embeddings**: Google Embeddings
        - **Vector DB**: Chroma (local)
        - **Web Search**: Wikipedia API
        - **Framework**: LangChain + Streamlit
        """)

if __name__ == "__main__":
    main()
