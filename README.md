# ai_engineering

Hands-on experiments in AI engineering with Python: building with LLMs, from chatbots and context management to RAG, transformers, embeddings and agents. Each topic lives in its own numbered folder and shares one environment.

## Topics

| # | Topic | Status | What it covers |
|---|-------|--------|----------------|
| 01 | [Chatbot](01_chatbot/) | Done | LLM chatbot on the Groq API using the OpenAI SDK: streaming responses, token counting and limits, conversation history, and context window management with running summarization |
| 02 | RAG | Planned | Retrieval-augmented generation: chunking, embeddings, vector search and grounded answers |
| 03 | Transformers | Planned | Tokenizers, attention and working with Hugging Face models |
| 04 | Embeddings & vector databases | Planned | Semantic search and similarity with vector stores |
| 05 | Agents & tool use | Planned | Function calling, tool use and multi-step agents |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_API_BASE_URL=https://api.groq.com/openai/v1
```

## Running a topic

```bash
python 01_chatbot/chat_bot.py
```
