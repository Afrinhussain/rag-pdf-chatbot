# 📄 Chat with your PDF (RAG Chatbot)

![App screenshot](screenshot.png)

A Retrieval-Augmented Generation (RAG) app that answers questions about your
own PDF files and shows the source pages it used.

## Features
- Upload one or more PDFs
- Semantic search using embeddings
- Choose between Chroma and FAISS vector databases
- Answers only from the document (says "I don't know" if the answer is missing)
- Chat memory for follow-up questions
- Source pages shown with every answer

## Tech Stack
- Python and Streamlit (UI)
- LangChain (document loading, chunking, retrieval)
- HuggingFace embeddings (all-MiniLM-L6-v2)
- Chroma and FAISS (vector databases)
- Google Gemini API (LLM)

## How it works
1. The PDF is split into small chunks
2. Each chunk is converted into an embedding and stored in a vector database
3. Your question is embedded and the most similar chunks are retrieved
4. The chunks and your question are sent to Gemini, which writes the answer

## Run locally
```bash
git clone https://github.com/Afrinhussain/rag-pdf-chatbot.git
cd rag-pdf-chatbot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder:
```
GOOGLE_API_KEY=your_key_here
```

Start the app:
```bash
streamlit run app.py
```

## Author
Afrin Hussain