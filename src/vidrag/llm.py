import os
import textwrap

from dotenv import load_dotenv
from langchain_core.documents import Document
from openai import OpenAI


class LLM:
    def __init__(self):
        load_dotenv(override=True)

        self.model = "meta/muse-ember"

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )

    def answer_question(self, question: str, related_documents: list[Document]):
        chunks: list[str] = []
        for document in related_documents:
            start = document.metadata["start_time"]
            end = document.metadata["end_time"]
            text = document.page_content

            chunks.append(f"{start} --> {end}\n{text}")

        context = "\n\n".join(chunks)

        system_prompt = textwrap.dedent("""\
        You are a helpful assistant for answering users' questions on YouTube videos.

        You will be passed fragments of the transcript which might help you answer the
        user's questions. So, ground your answers in the passed source, and if you add any
        additional clarifying material, clearly label it as your own. Whenever you make a
        claim based on the source, mark the approximate timestamp in parenthesis after that
        claim.

        If you can't answer a question based on the source, say so.

        Here are some extracts from the knowledge base that might be directly relevant to
        the user's question. Please be warned that these were extracted from the
        auto-generated transcripts as such they might contain typos or garbled names, so you
        can fix those obvious mistakes using best conventions and your knowledge.

        --------------------------------------------------------------------------------

        """)
        system_prompt += context

        print(system_prompt)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        response = self.client.chat.completions.create(
            model=self.model, messages=messages
        )

        return response.choices[0].message.content
