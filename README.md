#  DocChat AI — RAG Document Chatbot

An AI-powered chatbot that lets you upload PDFs and ask questions about them using Retrieval-Augmented Generation (RAG).

---

##  Features
-  Upload any PDF or TXT file
-  Ask questions about your documents
-  AI finds the most relevant parts and answers accurately
-  Shows which page/source the answer came from
-  Powered by Groq AI (LLaMA 3.3) + LangChain + ChromaDB

---

##  Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Streamlit | Web UI |
| LangChain | RAG pipeline |
| ChromaDB | Vector database |
| Groq AI | LLM (LLaMA 3.3) |
| Sentence Transformers | Document embeddings |

---

##  How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/abhijithmvijayan2307-hub/rag-doc-chat.git
cd rag-doc-chat
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up your API key
Create a `.env` file in the project folder:
GROQ_API_KEY=your_groq_api_key_here
Get your free API key at  https://console.groq.com

### 4. Run the app
```bash
streamlit run app.py
```

### 5. Open in browser
http://localhost:8501

---

##  Example Use Cases
- Chat with your resume → get cover letters, job fit analysis
- Upload study notes → ask exam questions
- Upload a contract → ask what it says in simple terms
- Upload a research paper → get a summary

---

##  Project Structure
rag-doc-chat/
├── app.py              # Streamlit web UI
├── ingest.py           # PDF loading and vector indexing
├── chat.py             # Terminal chat interface
├── main.py             # Entry point
├── requirements.txt    # Dependencies
└── .env.example        # API key template

---

##  Built by
**Abhijith M Vijayan**  
BSc Statistics | AI 
🔗 [GitHub](https://github.com/abhijithmvijayan2307-hub)
