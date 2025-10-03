import gradio as gr
import memory_management


demo = gr.ChatInterface(
    fn=memory_management.chat_with_hybrid_memory,
    type="messages",
    title="Memory Chatbot",
    description="Chatbot with FAISS-powered long-term memory and conversation history"
)