import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up Streamlit page
st.set_page_config(page_title="🔬 Research Agent Demo", layout="centered")
st.title("🔬 Multi-Document Research Agent - Demo")
st.markdown("**Advanced RAG + Planning + Multi-Source Research**")

# Check if API key is set
gemini_key = os.getenv('GEMINI_API_KEY', 'your_gemini_api_key_here')

if gemini_key == 'your_gemini_api_key_here':
    st.error('⚠️ Please set your GEMINI_API_KEY in the .env file to use this application.')
    st.info('Add your Gemini API key to the .env file: GEMINI_API_KEY=your_actual_api_key')
    
    st.markdown('### How to get Gemini API Key:')
    st.markdown('1. Visit [Google AI Studio](https://aistudio.google.com/)')
    st.markdown('2. Sign in with your Google account')
    st.markdown('3. Create a new API key')
    st.markdown('4. Copy the key and add it to your .env file')
    
    st.markdown('### 🎯 Key Features:')
    st.markdown('''
    - **Multi-step reasoning**: Plan → Retrieve → Synthesize
    - **Local + Web search**: PDFs + Wikipedia + News
    - **Structured output**: JSON reports with citations
    - **Full traceability**: Source of each claim
    - **Agent planning**: Intelligent query generation
    - **Downloadable reports**: Export research results
    ''')
    
    st.markdown('### 🔧 Technical Stack:')
    st.markdown('''
    - **LLM**: Google Gemini 2.0 Flash
    - **Embeddings**: Google Embeddings
    - **Vector DB**: Chroma (local)
    - **Web Search**: Wikipedia API
    - **Framework**: LangChain + Streamlit
    - **Output**: Structured JSON reports
    ''')
    
    st.markdown('### 📋 Requirements Met:')
    st.markdown('''
    ✅ **Vectorization & embeddings** - Google Embeddings + Chroma
    ✅ **RAG** - Retrieval-Augmented Generation with local docs
    ✅ **Agent planning** - Multi-step reasoning with tool-calling
    ✅ **Prompt engineering** - Advanced prompts for synthesis & citation
    ✅ **Output formatting** - Structured JSON with bullet points
    ✅ **Multi-document support** - PDF, TXT, MD files
    ✅ **Web integration** - Wikipedia and news APIs
    ✅ **Citation system** - Full traceability of sources
    ''')
    
    st.success('Once you add the API key, the full research agent will be available!')
    
    st.markdown('### 🚀 To Run the Full System:')
    st.code('''
    # Install dependencies
    pip install -r requirements_enhanced.txt
    
    # Run the enhanced research agent
    python -m streamlit run enhanced_research_agent.py
    ''')
    
else:
    st.success('✅ API key is configured! The full research agent is ready.')
    st.info('Run: python -m streamlit run enhanced_research_agent.py')
    
    st.markdown('### 🎯 Example Research Questions:')
    st.markdown('''
    - "Explain how quantum computing affects cybersecurity and propose mitigation strategies"
    - "Analyze the impact of AI on healthcare and identify key challenges"
    - "Compare renewable energy technologies and their economic viability"
    - "Investigate the causes of climate change and potential solutions"
    ''')
    
    st.markdown('### 📊 Research Process:')
    st.markdown('''
    1. **Planning**: AI creates a comprehensive research plan
    2. **Local Search**: Searches uploaded documents (PDFs, etc.)
    3. **Web Search**: Searches Wikipedia and news sources
    4. **Synthesis**: Combines findings into structured report
    5. **Output**: Generates JSON report with citations
    ''')
