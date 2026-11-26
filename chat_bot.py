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

    def trim_messages(self, max_limit = 4):

        if len(self.prompts) <= max_limit:
            return  # No trimming needed if the number of messages is within the limit

        print("Trimming chat history to the last 4 messages to stay within token limits.")

        system_messages = [msg for msg in self.prompts if msg["role"] == "system"]
        normal_messages = [msg for msg in self.prompts if msg["role"] != "system"]

        trimmed_messages = normal_messages[-max_limit:]  # Keep only the last 4 normal messages

        self.prompts = [*system_messages, *trimmed_messages]  # Combine system messages with trimmed normal messages

    def ask(self, prompt):
        self.prompts.append({"role": "user", "content": prompt})
        response = self.bot()
        self.trim_messages()
        return response

    def reset(self):
        self.prompts.clear()
        print("Chat history cleared. You can start a new conversation.")

    def chat(self):
        while True:
            prompt = input('Ask something: ')
            encoding = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
            token_count = len(encoding.encode(prompt))
            print(f'Prompt Token count: {token_count}')

            limit = 10

            if self.total_tokens > 40000:
                print(f"Your prompt exceeds the maximum token limit of today. Please shorten your input.")
                break

            if token_count > limit:
                print(f"Your prompt exceeds the maximum token limit of {limit}. Please shorten your input.")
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
