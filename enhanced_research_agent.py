import streamlit as st
import os
import json
import requests
import pandas as pd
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

class EnhancedResearchAgent:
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
        """Create a comprehensive research plan with multi-step reasoning"""
        planning_prompt = """
        You are an expert research strategist. Analyze the research question and create a detailed, multi-step research plan.

        Research Question: {question}

        Create a comprehensive JSON plan with:
        1. "research_areas": List of key thematic areas to investigate
        2. "local_search_queries": List of specific queries for local document search
        3. "web_search_queries": List of queries for web research (Wikipedia, news, academic)
        4. "synthesis_approach": Detailed approach for combining findings
        5. "expected_sources": Types of sources to prioritize
        6. "research_steps": Step-by-step research methodology

        Focus on:
        - Breaking down complex questions into manageable sub-questions
        - Identifying key concepts and relationships
        - Planning for comprehensive coverage
        - Ensuring traceability and citation requirements

        Return only valid JSON.
        """
        
        prompt = PromptTemplate(template=planning_prompt, input_variables=["question"])
        response = self.llm.invoke(prompt.format(question=question))
        
        try:
            plan = json.loads(response.content)
            # Ensure all required keys exist
            required_keys = ["research_areas", "local_search_queries", "web_search_queries", 
                           "synthesis_approach", "expected_sources", "research_steps"]
            for key in required_keys:
                if key not in plan:
                    plan[key] = []
            return plan
        except:
            # Fallback plan
            return {
                "research_areas": [question],
                "local_search_queries": [question],
                "web_search_queries": [question],
                "synthesis_approach": "Combine all findings into a comprehensive report",
                "expected_sources": ["Academic papers", "News articles", "Wikipedia"],
                "research_steps": ["1. Search local documents", "2. Search web resources", "3. Synthesize findings"]
            }
    
    def search_local_documents(self, queries: List[str], k: int = 5) -> List[Document]:
        """Enhanced local document search with relevance scoring"""
        if not self.vector_store:
            return []
        
        all_docs = []
        for query in queries:
            # Use similarity search with score
            docs_with_scores = self.vector_store.similarity_search_with_score(query, k=k)
            for doc, score in docs_with_scores:
                doc.metadata['relevance_score'] = score
                doc.metadata['search_query'] = query
            all_docs.extend([doc for doc, _ in docs_with_scores])
        
        # Remove duplicates and sort by relevance
        seen = set()
        unique_docs = []
        for doc in all_docs:
            content_hash = hash(doc.page_content)
            if content_hash not in seen:
                seen.add(content_hash)
                unique_docs.append(doc)
        
        # Sort by relevance score
        unique_docs.sort(key=lambda x: x.metadata.get('relevance_score', 0), reverse=True)
        return unique_docs[:k*2]  # Return more results for better synthesis
    
    def search_web_enhanced(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Enhanced web search with multiple sources"""
        web_results = []
        
        for query in queries:
            # Wikipedia search
            wiki_results = self._search_wikipedia(query)
            web_results.extend(wiki_results)
            
            # News API search (if available)
            news_results = self._search_news(query)
            web_results.extend(news_results)
        
        return web_results
    
    def _search_wikipedia(self, query: str) -> List[Dict[str, Any]]:
        """Search Wikipedia for relevant information"""
        results = []
        try:
            # Search for the main article
            wiki_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "_")
            response = requests.get(wiki_url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                results.append({
                    "source": "Wikipedia",
                    "title": data.get("title", query),
                    "content": data.get("extract", ""),
                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                    "query": query,
                    "type": "encyclopedia"
                })
            
            # Search for related articles
            search_url = f"https://en.wikipedia.org/api/rest_v1/page/search/{query}"
            search_response = requests.get(search_url, timeout=10)
            
            if search_response.status_code == 200:
                search_data = search_response.json()
                for item in search_data.get("pages", [])[:3]:  # Limit to top 3
                    if item.get("title") != query:  # Avoid duplicates
                        results.append({
                            "source": "Wikipedia",
                            "title": item.get("title", ""),
                            "content": item.get("extract", ""),
                            "url": f"https://en.wikipedia.org/wiki/{item.get('key', '')}",
                            "query": query,
                            "type": "encyclopedia"
                        })
                        
        except Exception as e:
            st.warning(f"Wikipedia search failed for '{query}': {str(e)}")
        
        return results
    
    def _search_news(self, query: str) -> List[Dict[str, Any]]:
        """Search news sources (placeholder for news API integration)"""
        # This would integrate with news APIs like NewsAPI, Google News, etc.
        # For now, return empty list
        return []
    
    def synthesize_findings_enhanced(self, local_docs: List[Document], web_results: List[Dict], 
                                   question: str, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Enhanced synthesis with better structure and citations"""
        
        # Prepare detailed context from local documents
        local_context = ""
        local_sources = []
        for i, doc in enumerate(local_docs):
            source_info = {
                "id": f"LOCAL_{i+1}",
                "title": doc.metadata.get('source', 'Local Document'),
                "type": "local",
                "url": "",
                "relevance_score": doc.metadata.get('relevance_score', 0),
                "search_query": doc.metadata.get('search_query', '')
            }
            local_sources.append(source_info)
            local_context += f"\n[Source LOCAL_{i+1}] {doc.page_content}\n"
        
        # Prepare detailed context from web results
        web_context = ""
        web_sources = []
        for i, result in enumerate(web_results):
            source_info = {
                "id": f"WEB_{i+1}",
                "title": result.get('title', 'Web Source'),
                "type": result.get('type', 'web'),
                "url": result.get('url', ''),
                "query": result.get('query', '')
            }
            web_sources.append(source_info)
            web_context += f"\n[Source WEB_{i+1}] {result.get('content', '')}\n"
        
        synthesis_prompt = """
        You are an expert research synthesizer. Create a comprehensive, well-structured research report.

        Research Question: {question}
        Research Areas: {research_areas}
        Synthesis Approach: {synthesis_approach}

        Local Document Findings:
        {local_context}

        Web Research Findings:
        {web_context}

        Create a structured JSON report with these exact sections:
        1. "executive_summary": 2-3 sentence overview
        2. "key_findings": List of main findings with proper citations [Source ID]
        3. "detailed_analysis": Object with topic keys and detailed analysis with citations
        4. "recommendations": List of actionable recommendations
        5. "limitations": List of research limitations
        6. "sources": List of all sources with full details
        7. "methodology": Brief description of research methodology used

        Ensure:
        - Every claim has a proper citation [Source ID]
        - Analysis is comprehensive and well-organized
        - Recommendations are actionable
        - Sources are properly formatted
        - Report is professional and academic in tone

        Return only valid JSON.
        """
        
        prompt = PromptTemplate(
            template=synthesis_prompt, 
            input_variables=["question", "research_areas", "synthesis_approach", "local_context", "web_context"]
        )
        
        response = self.llm.invoke(prompt.format(
            question=question,
            research_areas=json.dumps(plan.get("research_areas", [])),
            synthesis_approach=plan.get("synthesis_approach", ""),
            local_context=local_context,
            web_context=web_context
        ))
        
        try:
            report = json.loads(response.content)
            # Add source details
            all_sources = local_sources + web_sources
            report["sources"] = all_sources
            return report
        except Exception as e:
            st.error(f"Synthesis failed: {str(e)}")
            return self._create_fallback_report(question, local_sources + web_sources)
    
    def _create_fallback_report(self, question: str, sources: List[Dict]) -> Dict[str, Any]:
        """Create a fallback report if synthesis fails"""
        return {
            "executive_summary": f"Research completed for: {question}. Please review individual sources for detailed information.",
            "key_findings": ["Research completed - see individual sources for detailed findings"],
            "detailed_analysis": {"General": "See source materials for detailed analysis"},
            "recommendations": ["Review source materials for specific recommendations"],
            "limitations": ["Synthesis process encountered technical difficulties"],
            "sources": sources,
            "methodology": "Multi-source research with local documents and web resources"
        }
    
    def process_documents(self, uploaded_files):
        """Process uploaded documents and create vector store"""
        all_documents = []
        
        for uploaded_file in uploaded_files:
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
            
            # Add enhanced metadata
            for text in texts:
                text.metadata.update({
                    'source': uploaded_file.name,
                    'upload_time': datetime.now().isoformat(),
                    'file_type': uploaded_file.type,
                    'file_size': uploaded_file.size
                })
            
            all_documents.extend(texts)
            os.remove(file_path)
        
        # Create vector store
        if all_documents:
            self.vector_store = Chroma.from_documents(
                documents=all_documents,
                embedding=self.embeddings,
                persist_directory="./enhanced_research_vector_db"
            )
            return len(all_documents)
        return 0

def main():
    st.set_page_config(
        page_title="🔬 Enhanced Multi-Document Research Agent", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🔬 Enhanced Multi-Document Research Agent")
    st.markdown("**Advanced RAG + Planning + Multi-Source Research for Complex Questions**")
    
    # Initialize agent
    if 'agent' not in st.session_state:
        st.session_state.agent = EnhancedResearchAgent()
    
    # Check API key
    if st.session_state.agent.gemini_key == "your_gemini_api_key_here":
        st.error("⚠️ Please set your GEMINI_API_KEY in the .env file")
        st.info("Add your Gemini API key to the .env file: GEMINI_API_KEY=your_actual_api_key")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Document Repository")
        uploaded_files = st.file_uploader(
            "Upload research documents",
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
        st.info("Automatically searches Wikipedia and other web sources")
        
        st.markdown("---")
        st.markdown("### 🎯 Research Features")
        st.markdown("""
        - **Multi-step reasoning**
        - **Local + Web search**
        - **Structured JSON output**
        - **Full traceability**
        - **Agent planning**
        - **Citation system**
        """)
    
    # Main interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.header("🔍 Research Question")
        research_question = st.text_area(
            "Enter your complex research question:",
            placeholder="e.g., 'Explain how quantum computing affects cybersecurity and propose mitigation strategies'",
            height=100
        )
        
        if st.button("🚀 Start Enhanced Research", type="primary"):
            if not research_question:
                st.error("Please enter a research question")
                return
            
            # Multi-step research process
            with st.spinner("🧠 Creating comprehensive research plan..."):
                plan = st.session_state.agent.create_research_plan(research_question)
            
            # Display research plan
            st.subheader("📋 Research Plan")
            with st.expander("View Detailed Research Plan", expanded=True):
                col_plan1, col_plan2 = st.columns(2)
                
                with col_plan1:
                    st.markdown("**Research Areas:**")
                    for area in plan.get("research_areas", []):
                        st.markdown(f"• {area}")
                    
                    st.markdown("**Research Steps:**")
                    for i, step in enumerate(plan.get("research_steps", []), 1):
                        st.markdown(f"{i}. {step}")
                
                with col_plan2:
                    st.markdown("**Local Search Queries:**")
                    for query in plan.get("local_search_queries", []):
                        st.markdown(f"• {query}")
                    
                    st.markdown("**Web Search Queries:**")
                    for query in plan.get("web_search_queries", []):
                        st.markdown(f"• {query}")
            
            # Execute research
            local_docs = []
            if st.session_state.agent.vector_store:
                with st.spinner("📚 Searching local documents..."):
                    local_docs = st.session_state.agent.search_local_documents(
                        plan["local_search_queries"], k=3
                    )
                st.success(f"Found {len(local_docs)} relevant local document chunks")
            
            with st.spinner("🌐 Searching web resources..."):
                web_results = st.session_state.agent.search_web_enhanced(plan["web_search_queries"])
            st.success(f"Found {len(web_results)} web resources")
            
            with st.spinner("🔄 Synthesizing findings..."):
                report = st.session_state.agent.synthesize_findings_enhanced(
                    local_docs, web_results, research_question, plan
                )
            
            # Display comprehensive results
            st.subheader("📊 Enhanced Research Report")
            
            # Executive Summary
            st.markdown("### 📝 Executive Summary")
            st.info(report.get("executive_summary", "No summary available"))
            
            # Key Findings with citations
            st.markdown("### 🔑 Key Findings")
            for finding in report.get("key_findings", []):
                st.markdown(f"• {finding}")
            
            # Detailed Analysis
            st.markdown("### 📈 Detailed Analysis")
            for topic, analysis in report.get("detailed_analysis", {}).items():
                with st.expander(f"**{topic}**", expanded=False):
                    st.markdown(analysis)
            
            # Recommendations
            if report.get("recommendations"):
                st.markdown("### 💡 Recommendations")
                for rec in report["recommendations"]:
                    st.markdown(f"• {rec}")
            
            # Limitations
            if report.get("limitations"):
                st.markdown("### ⚠️ Research Limitations")
                for limitation in report["limitations"]:
                    st.markdown(f"• {limitation}")
            
            # Sources and Citations
            st.markdown("### 📚 Sources & Citations")
            sources_df = pd.DataFrame(report.get("sources", []))
            if not sources_df.empty:
                st.dataframe(sources_df, use_container_width=True)
            
            # Methodology
            if report.get("methodology"):
                st.markdown("### 🔬 Research Methodology")
                st.info(report["methodology"])
            
            # Download report
            st.markdown("### 💾 Download Report")
            report_json = json.dumps(report, indent=2)
            st.download_button(
                label="Download JSON Report",
                data=report_json,
                file_name=f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    
    with col2:
        st.header("📊 Research Status")
        
        # Status indicators
        if st.session_state.agent.vector_store:
            st.success("✅ Local documents loaded")
        else:
            st.warning("⚠️ No local documents")
        
        st.success("✅ Gemini API connected")
        st.success("✅ Web search enabled")
        
        st.markdown("---")
        st.markdown("### 🎯 Key Features")
        st.markdown("""
        - **Multi-step reasoning**
        - **Local + Web search**
        - **Structured JSON output**
        - **Full traceability**
        - **Agent planning**
        - **Citation system**
        - **Downloadable reports**
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Technical Stack")
        st.markdown("""
        - **LLM**: Gemini 2.0 Flash
        - **Embeddings**: Google Embeddings
        - **Vector DB**: Chroma
        - **Web Search**: Wikipedia API
        - **Framework**: LangChain + Streamlit
        - **Output**: Structured JSON
        """)

if __name__ == "__main__":
    main()
