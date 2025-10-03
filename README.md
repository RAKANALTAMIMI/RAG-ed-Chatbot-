# Memory Chatbot

A concise chatbot powered by Gradio, Sentence Transformers, and FAISS for long-term memory retrieval. The bot uses semantic search to recall relevant past interactions and responds using a local LLM server.

## Features

- **Hybrid memory:** Combines short-term conversation history with FAISS-powered long-term memory.
- **Semantic search:** Retrieves relevant facts from previous chats using sentence embeddings.
- **Local LLM integration:** Calls a local language model server for responses.
- **Gradio UI:** Simple chat interface for easy interaction.

## Setup

1. **Clone the repository**

   ```
   git clone <your-repo-url>
   cd <project-folder>
   ```

2. **Install dependencies**

   ```
   pip install -r requirements.txt
   ```

   Example `requirements.txt`:
   ```
   gradio
   sentence-transformers
   faiss-cpu
   numpy
   requests
   ```

3. **Start your local LLM server**

   Ensure you have a compatible LLM server running at `http://localhost:1234/v1/completions`.

   Fill your Local LLM info in the LLM.py Request Call

4. **Run the chatbot**

   ```
   python gardio\ main.py
   ```

## Usage

- Open the Gradio interface in your browser.
- Chat with the bot. It will recall relevant information from previous messages and respond concisely.

## File Structure

- `gardio app.py` — Main application file.
- `requirements.txt` — Python dependencies.
- `README.md` — Project documentation.

## Notes

- The bot is designed to respond in plain English, without code, tables, or markdown formatting.
- Long-term memory is stored in-memory and resets when the app restarts.

## License

MIT License (add your license details here)