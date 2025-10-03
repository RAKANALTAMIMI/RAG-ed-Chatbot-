# Memory Chatbot

Chatbot powered by Gradio, Sentence Transformers, and FAISS for memory retrieval. The bot uses semantic search to recall relevant past interactions and responds using a local LLM server.

## Features

- **Semantic search:** Retrieves relevant facts from previous chats using sentence embeddings.
- **Local LLM integration:** Calls a local language model server for responses.
- **Gradio UI:** Simple chat interface for easy interaction.
- **Session-based memory:** The chatbot's memory is stored in RAM and will be lost every time you restart or reopen the application.

## Setup

1. **Clone the repository**

   ```
   git clone https://github.com/RAKANALTAMIMI/RAG-ed-Chatbot-
   cd <project-folder>
   ```

2. **Install dependencies**

   ```
   pip install -r requirements.txt
   ```

3. **Start your local LLM server**

   Ensure you have a compatible LLM server running at `http://localhost:1234/v1/completions`.
   Fill the required info about the LLM you choose in `app/llm.py`.

4. **Run the chatbot**

   ```
   python app/main.py
   ```

## Usage

- Open the Gradio interface in your browser.
- Chat with the bot. It will recall relevant information from previous messages and respond concisely.
- **Note:** All memory is session-based and will be forgotten every time you restart or reopen the app.

## File Structure

```
app/
│
├── main.py                    # Application entry
├── gradio_ui.py               # Gradio interface setup and chat logic
├── memory_management.py       # Memory storage, retrieval, and embedding logic
├── llm.py                     # Local LLM server communication
requirements.txt               # Python dependencies
README.md                      # Project documentation
```

## Notes

- Memory is stored in-memory (RAM) and resets when the app restarts.
- The bot does not persist any data between sessions.

## License

MIT License
