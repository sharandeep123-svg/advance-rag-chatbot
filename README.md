\# Advanced Intent-Based RAG Chatbot



\## 1. Project Overview



This project implements an Advanced Retrieval-Augmented Generation (RAG) chatbot using LangChain, LangGraph, HuggingFace embeddings, FAISS and Groq LLM.



The chatbot retrieves relevant information from manufacturing knowledge documents and generates answers based on the retrieved context.



\## 2. Document Ingestion and Chunking



I implemented the document ingestion pipeline using LangChain's PyPDFLoader.



The FactoryPulse Manufacturing Knowledge Guide was loaded and processed using RecursiveCharacterTextSplitter.



\*\*Actual ingestion configuration:\*\*



\- PDF pages loaded: 7

\- Chunk size: 500

\- Chunk overlap: 100

\- Total chunks created: 45

\- Total chunks stored: 45

\- Embedding model: sentence-transformers/all-MiniLM-L6-v2

\- Vector database: FAISS



The ingestion process completed successfully, and the generated vector database was saved locally.



\## 3. Retrieval and Answer Generation



The chatbot uses FAISS similarity search to retrieve relevant document chunks.



The retrieved context is passed to the Groq LLM to generate answers.



The system also includes intent classification to identify document-related, history-related and general questions.



\## 4. Technologies Used



\- Python

\- LangChain

\- LangGraph

\- HuggingFace Embeddings

\- FAISS

\- Groq LLM

\- Streamlit



\## 5. Evaluation



The chatbot is being evaluated using 10 manufacturing-related questions. Actual answers, retrieved chunks, pass/fail results and failure reasons are recorded in the evaluation results.



\## 6. Individual Contribution



I implemented the PDF ingestion pipeline, configured document chunking, integrated HuggingFace embeddings and FAISS, and worked on the retrieval and answer-generation workflow. I also developed the chatbot interface and tested manufacturing-related questions to examine retrieval quality and answer accuracy.

