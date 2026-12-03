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
        self.summary = None  # Running summary of older messages
        self.context_limit = 15  # Summarize when there are more than this many user/assistant messages
        self.keep_recent = 4  # Number of most recent messages kept as they are (keep it even)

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
        normal_messages = [msg for msg in self.prompts if msg["role"] != "system"]
        if len(normal_messages) <= self.context_limit:
            return

        early_messages = normal_messages[:-self.keep_recent] # Take all messages except the last 4 messages
        last_messages = normal_messages[-self.keep_recent:] # Take the last 4 messages

        # Turn the messages into plain text so the model summarizes them instead of replying to the last question
        transcript = "\n".join(f"{msg['role'].capitalize()}: {msg['content']}" for msg in early_messages)

        print()

        print(f"Transcript of the conversation to be summarized: {transcript}")

        print()

        # Put the previous summary in the same message so old and new parts merge into one summary
        request = ""
        if self.summary:
            request += f"Summary of the conversation before this transcript:\n{self.summary}\n\n"
        request += f"Conversation transcript:\n{transcript}\n\nWrite one updated summary of the whole conversation."

        print("Summarizing the conversation to maintain context and reduce token usage...")

        print("Early Messages:", early_messages)

        print()

        summarized_response = self.client.chat.completions.create(model="openai/gpt-oss-20b",
            messages= [{
            "role": "system",
            "content": """
            You are a conversation summarization assistant. You will be given a transcript of a
            conversation between a user and an assistant, and possibly a summary of what came before it.
            Do not answer or continue the conversation. Only write a summary of it.

            The summary will replace the conversation as the assistant's memory, so keep:
            - Facts about the user (name, location, background, plans)
            - The user's preferences and instructions to the assistant (for example, how to reply)
            - Questions the user asked and the key answers given
            - Decisions, conclusions and unresolved questions

            Reduce long assistant answers to one line about what was covered.
            Merge the previous summary, if given, with the new transcript into one summary.
            Do not invent information. Write in the third person, as short bullet points.
            """
        }, {"role": "user", "content": request}],)

        print()

        self.summary = summarized_response.choices[0].message.content

        print("Summarized Response:", self.summary)

        summary_content = {"role": "system", "content": f"This is a summary of the earlier conversation: {self.summary}"}

        # Only one summary is ever kept: the original system message, the latest summary, then the recent messages
        self.prompts = [self.system_message, summary_content, *last_messages]

        print("Conversation summarized to maintain context and reduce token usage.")

    def ask(self, prompt):
        self.prompts.append({"role": "user", "content": prompt})
        response = self.bot()
        return response

    def reset(self):
        self.prompts.clear()
        self.prompts.append(self.system_message)
        self.summary = None
        print("Chat history cleared. You can start a new conversation.")

    def chat(self):
        while True:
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
            print()

if __name__ == "__main__":
    chat_bot = ChatBot()
    chat_bot.chat()
