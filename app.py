import os
import uuid
import sqlite3
from flask import Flask, render_template, request, jsonify

# LangChain Imports
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

app = Flask(__name__)

# --- CONFIGURATION ---
LLM_MODEL = "gemma3:270m"
EMBEDDING_MODEL = "embeddinggemma"
VECTOR_DIR = "vector_store"
TEMP_DIR = "temp_uploads"

os.makedirs(VECTOR_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Initialize Database
def init_db():
    """Initialize the SQLite database with required tables."""
    conn = sqlite3.connect('study_assistant.db')
    c = conn.cursor()
    
    # Create sessions table
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            filename TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create chat_history table
    c.execute('''
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )
    ''')
    
    conn.commit()
    conn.close()

init_db()

# Initialize LangChain Models
# num_ctx sets context window; think=False disables thinking mode for Ollama models that support it
try:
    print("[DEBUG] Initializing Ollama embeddings...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url="http://localhost:11434")
    print("[DEBUG] ✓ Embeddings initialized")
except Exception as e:
    print(f"[ERROR] Failed to initialize embeddings: {e}")
    embeddings = None

try:
    print("[DEBUG] Initializing Ollama LLM...")
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.7,
        base_url="http://localhost:11434",
        # Disable thinking/reasoning mode (supported by Qwen3 and similar models)
        num_predict=2048
    )
    print("[DEBUG] ✓ LLM initialized")
except Exception as e:
    print(f"[ERROR] Failed to initialize LLM: {e}")
    llm = Nones

# --- HELPER FUNCTIONS ---
def get_db_connection():
    conn = sqlite3.connect('study_assistant.db')
    conn.row_factory = sqlite3.Row
    return conn


# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/sessions', methods=['GET'])
def get_sessions():
    """Returns all sessions ordered by most recent."""
    conn = get_db_connection()
    sessions = conn.execute(
        'SELECT id, name, filename, created_at FROM sessions ORDER BY created_at DESC'
    ).fetchall()
    conn.close()
    return jsonify([dict(s) for s in sessions])


@app.route('/sessions', methods=['POST'])
def create_session():
    """Creates a blank named session (without PDF). User-initiated."""
    data = request.json or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({"error": "Session name is required"}), 400

    session_id = str(uuid.uuid4())
    conn = get_db_connection()
    conn.execute(
        'INSERT INTO sessions (id, name, filename) VALUES (?, ?, ?)',
        (session_id, name, None)
    )
    conn.commit()
    conn.close()
    return jsonify({"session_id": session_id, "name": name}), 201


@app.route('/sessions/<session_id>', methods=['DELETE'])
def delete_session(session_id):
    """Deletes a session and its chat history."""
    conn = get_db_connection()
    conn.execute('DELETE FROM chat_history WHERE session_id = ?', (session_id,))
    conn.execute('DELETE FROM sessions WHERE id = ?', (session_id,))
    conn.commit()
    conn.close()

    # Also remove vector store if present
    index_path = os.path.join(VECTOR_DIR, session_id)
    if os.path.exists(index_path):
        import shutil
        shutil.rmtree(index_path)

    return jsonify({"message": "Session deleted"}), 200


@app.route('/sessions/<session_id>/history', methods=['GET'])
def get_history(session_id):
    """Returns full chat history for a session."""
    conn = get_db_connection()
    history = conn.execute(
        'SELECT role, content, timestamp FROM chat_history WHERE session_id = ? ORDER BY timestamp ASC',
        (session_id,)
    ).fetchall()
    conn.close()
    return jsonify([dict(h) for h in history])


@app.route('/upload', methods=['POST'])
def upload_pdf():
    """Handles PDF upload. Can attach to existing session or create new one."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    # Optional: attach to an existing session
    existing_session_id = request.form.get('session_id', '').strip()

    if file and file.filename.endswith('.pdf'):
        session_id = existing_session_id if existing_session_id else str(uuid.uuid4())
        temp_filepath = os.path.join(TEMP_DIR, f"{session_id}_{file.filename}")
        file.save(temp_filepath)

        try:
            # Load and split document
            loader = PyMuPDFLoader(temp_filepath)
            docs = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            splits = text_splitter.split_documents(docs)

            # Create FAISS index
            vectorstore = FAISS.from_documents(splits, embeddings)
            index_path = os.path.join(VECTOR_DIR, session_id)
            vectorstore.save_local(index_path)

            conn = get_db_connection()
            if existing_session_id:
                # Update existing session with the PDF filename
                conn.execute(
                    'UPDATE sessions SET filename = ? WHERE id = ?',
                    (file.filename, session_id)
                )
            else:
                # Create a new session named after the PDF
                pdf_name = os.path.splitext(file.filename)[0]
                conn.execute(
                    'INSERT INTO sessions (id, name, filename) VALUES (?, ?, ?)',
                    (session_id, pdf_name, file.filename)
                )
            conn.commit()
            conn.close()

            return jsonify({
                "message": "PDF processed successfully.",
                "session_id": session_id,
                "filename": file.filename
            }), 200

        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            if os.path.exists(temp_filepath):
                os.remove(temp_filepath)

    return jsonify({"error": "Invalid file type. Must be PDF."}), 400


@app.route('/chat', methods=['POST'])
def chat():
    """Handles Q&A using LangChain RAG with memory."""
    print("[DEBUG] /chat endpoint called")
    data = request.json
    session_id = data.get('session_id')
    user_message = data.get('message')

    if not session_id or not user_message:
        return jsonify({"error": "Session ID and message are required"}), 400

    if not embeddings or not llm:
        return jsonify({"error": "Ollama models not initialized. Check server logs."}), 500

    # Load FAISS index
    print(f"[DEBUG] Loading FAISS index for session: {session_id}")
    index_path = os.path.join(VECTOR_DIR, session_id)
    if not os.path.exists(index_path):
        return jsonify({"error": "No PDF has been uploaded to this session yet. Please upload a PDF first."}), 404

    try:
        print("[DEBUG] Loading vectorstore...")
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        print("[DEBUG] ✓ Vectorstore loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load vectorstore: {e}")
        return jsonify({"error": f"Failed to load vectorstore: {str(e)}"}), 500

    # Retrieve Chat History from SQLite
    print("[DEBUG] Loading chat history...")
    conn = get_db_connection()
    db_history = conn.execute(
        'SELECT role, content FROM chat_history WHERE session_id = ? ORDER BY timestamp ASC',
        (session_id,)
    ).fetchall()

    chat_history = []
    for msg in db_history:
        if msg['role'] == 'user':
            chat_history.append(HumanMessage(content=msg['content']))
        else:
            chat_history.append(AIMessage(content=msg['content']))

    print(f"[DEBUG] Loaded {len(chat_history)} historical messages")

    # Format retrieved documents
    def format_docs(docs):
        formatted = "\n\n".join(doc.page_content for doc in docs)
        print(f"[DEBUG] Formatted {len(docs)} documents into context ({len(formatted)} chars)")
        return formatted

    try:
        # Step 1: Retrieve relevant documents
        print("[DEBUG] Retrieving documents...")
        retrieved_docs = retriever.invoke(user_message)
        print(f"[DEBUG] ✓ Retrieved {len(retrieved_docs)} documents")
        
        # Step 2: Format context
        context = format_docs(retrieved_docs)
        
        # Step 3: Build prompt
        print("[DEBUG] Building prompt...")
        system_prompt = (
            "You are a helpful Personalized Study Assistant. Answer the user's question based strictly on the provided context below. "
            "Format your answer entirely in Markdown. Use headers, bullet points, and code blocks where appropriate. "
            "If the answer is not in the context, politely say you don't know.\n\n"
            "Context:\n{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        # Format the prompt with context
        prompt_value = prompt.format_prompt(
            context=context,
            chat_history=chat_history,
            input=user_message
        )
        print("[DEBUG] ✓ Prompt formatted")
        
        # Step 4: Stream from LLM
        print("[DEBUG] Streaming from LLM (this may take a moment)...")
        assistant_reply = ""
        chunk_count = 0
        
        # Use stream() instead of invoke() for non-blocking streaming
        for chunk in llm.stream(prompt_value.to_messages()):
            if hasattr(chunk, 'content'):
                text = chunk.content
            else:
                text = str(chunk)
            assistant_reply += text
            chunk_count += 1
            if chunk_count % 10 == 0:
                print(f"[DEBUG] Streaming... ({len(assistant_reply)} chars so far)")
        
        print(f"[DEBUG] ✓ Streaming complete! Got {len(assistant_reply)} chars in {chunk_count} chunks")
            
    except Exception as e:
        print(f"[ERROR] Chat processing failed: {e}")
        import traceback
        traceback.print_exc()
        conn.close()
        return jsonify({"error": f"Processing error: {str(e)}"}), 500

    # Save to Database
    print("[DEBUG] Saving messages to database...")
    conn.execute(
        'INSERT INTO chat_history (session_id, role, content) VALUES (?, ?, ?)',
        (session_id, 'user', user_message)
    )
    conn.execute(
        'INSERT INTO chat_history (session_id, role, content) VALUES (?, ?, ?)',
        (session_id, 'assistant', str(assistant_reply))
    )
    conn.commit()
    conn.close()
    print("[DEBUG] ✓ Messages saved")

    return jsonify({"reply": str(assistant_reply)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)