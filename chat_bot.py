from dotenv import load_dotenv

# os is used for accessing loaded environment variables
import os
from openai import OpenAI

from transformers import AutoTokenizer
import time


load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
groq_api_base = os.getenv("GROQ_API_BASE_URL")

if groq_api_key is None:
    raise ValueError(
        "GROQ_API_KEY not found in environment variables. Please set it in the .env file.")

if groq_api_base is None:
    raise ValueError(
        "GROQ_API_BASE not found in environment variables. Please set it in the .env file.")

class ChatBot:
    def __init__(self):
        self.system_message = {"role": "system", "content": "You are a helpful assistant. You are helping the user named Shamnad"}
        self.prompts = [self.system_message]
        self.total_tokens = 0
        self.client = OpenAI(api_key=groq_api_key, base_url=groq_api_base)
        self.iteration = 0
        self.summarization_limit = 5  # Number of messages to summarize
        self.context_limit = 15

    def bot(self):
        # response = self.client.chat.completions.create(model="openai/gpt-oss-20b", messages= self.prompts)
        # content = response.choices[0].message.content
        streamedResponse = self.client.chat.completions.create(model="openai/gpt-oss-20b", 
        messages= self.prompts, stream=True)

        content = ""
        for chunk in streamedResponse:
            if chunk.choices:
                if chunk.choices[0].delta:
                    if chunk.choices[0].delta.content:
                        # print(chunk.choices[0].delta.content, end='', flush=True)
                        # time.sleep(0.05) 
                        content += chunk.choices[0].delta.content
        print()  # Print a newline after the response is complete
        if chunk.usage:
            self.total_tokens += chunk.usage.total_tokens
        self.prompts.append({"role": "assistant", "content": content})
        return content

    def summarize_conversation(self):
        if self.iteration % self.context_limit != 0:
            return
        if self.iteration % self.context_limit == 0:

            system_messages = [msg for msg in self.prompts if msg["role"] == "system"]
            normal_messages = [msg for msg in self.prompts if msg["role"] != "system"]
            
            early_messages, last_messages = normal_messages[0:self.summarization_limit], normal_messages[-self.summarization_limit:]

            print("Summarizing the conversation to maintain context and reduce token usage...")

            print("Early Messages:", early_messages)


            print()

            summarized_response = self.client.chat.completions.create(model="openai/gpt-oss-20b", 
                messages= [{
            "role": "system",
            "content": """
            You are a conversation summarization assistant.

            Summarize the conversation while preserving:
            - Important user requirements
            - Preferences
            - Decisions and conclusions
            - Important facts
            - Unresolved questions

            Remove repetitive and irrelevant information.
            Do not invent information.
            Make the summary concise, short and clear, focusing only on the key points of the conversation.
            """
        }, *early_messages],)

            print()

            print("Summarized Response:", summarized_response.choices[0].message.content)

            summary_content = {"role": "system", "content": f'''This is a summary of the early {self.summarization_limit} messages: {summarized_response.choices[0].message.content}'''}
            trimmed_messages = [summary_content, *last_messages]
            
            self.prompts = [*system_messages, *trimmed_messages]  # Combine system messages with trimmed normal messages

            print("Conversation summarized to maintain context and reduce token usage.")

            print(self.prompts)

    def ask(self, prompt):
        self.prompts.append({"role": "user", "content": prompt})
        response = self.bot()
        return response

    def reset(self):
        self.prompts.clear()
        self.prompts.append(self.system_message)
        print("Chat history cleared. You can start a new conversation.")

    def chat(self):
        while True:
            self.iteration += 1
            self.summarize_conversation()
            prompt = input('Ask something: ')
            encoding = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
            prompt_token_count = len(encoding.encode(prompt))
            print(f'Prompt Token count: {prompt_token_count}')

            prompt_limit = 100

            if self.total_tokens > 40000:
                print(f"Your prompt exceeds the maximum token limit of today. Please shorten your input.")
                break

            if prompt_token_count > prompt_limit:
                print(f"Your prompt exceeds the maximum token limit of {prompt_limit}. Please shorten your input.")
                continue

            if prompt.lower() == 'exit':
                self.prompts.clear()
                print("Exiting the chat. Goodbye!")
                break

            elif prompt.lower() == 'reset':
                self.reset()
                continue

            response = self.ask(prompt)

            print(f'Bot: {response}')
            print(f'Total Tokens Used: {self.total_tokens}')

if __name__ == "__main__":
    chat_bot = ChatBot()
    chat_bot.chat()
