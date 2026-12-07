import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from webvtt import Caption

from vidrag.llm import LLM, SUMMARY_INPUT_BYTES, summary_excerpt
from vidrag.rag import RAG
from vidrag.transcript import VideoInfo, youtube_video_id


class RetrievalTests(unittest.TestCase):
    def test_video_scope_persistence_and_repeated_indexing(self):
        video_a = VideoInfo("6-fOJ79HW9U", "Autoencoders")
        video_b = VideoInfo("zyXapWWWGG4", "SHAP")
        first = Caption("00:00:00.000", "00:00:01.000", ["caption " * 124])
        last = Caption("00:00:01.000", "00:00:02.000", ["The final cue."])

        with TemporaryDirectory() as directory, patch(
            "vidrag.rag.HuggingFaceEmbeddings", return_value=DeterministicFakeEmbedding(size=12)
        ):
            rag = RAG(Path(directory))
            index_a = rag.add_video(video_a, [first, last])
            index_b = rag.add_video(video_b, [last])
            self.assertEqual(rag.add_video(video_a, [first, last]), index_a)

            docs = rag.get_video_documents(index_a)
            self.assertEqual(len(docs), 2)
            self.assertIn(last.text, docs[-1].page_content)
            self.assertEqual(docs[-1].metadata["end_seconds"], 2)

            hits = RAG(Path(directory)).get_documents_for_question(index_b, first.text)
            self.assertEqual([doc.metadata["video_id"] for doc in hits], [video_b.id])
            self.assertEqual(hits[0].page_content, last.text)
            self.assertEqual(len(rag.get_video_documents(index_a)), 2)


class PromptTests(unittest.TestCase):
    def test_long_overview_spans_video_without_exceeding_byte_cap(self):
        captions = []
        for minute in range(361):
            hours, minutes = divmod(minute, 60)
            captions.append(
                Caption(
                    f"{hours:02}:{minutes:02}:00.000",
                    f"{hours:02}:{minutes:02}:30.000",
                    ["A caption with accented text, café. " * 16],
                )
            )

        text, sampled = summary_excerpt(captions)
        self.assertTrue(sampled)
        self.assertLessEqual(len(text.encode()), SUMMARY_INPUT_BYTES)
        self.assertIn("[0:00]", text)
        self.assertIn("[6:00:00]", text)
        self.assertIn("captions omitted", text)

    def test_qa_prompt_includes_summary_metadata_and_exact_source_url(self):
        video = VideoInfo("6-fOJ79HW9U", "Autoencoders", "Example channel", 300)
        caption = Caption("00:03:47.000", "00:03:49.000", ["The encoder compresses the input."])
        with TemporaryDirectory() as directory, patch(
            "vidrag.rag.HuggingFaceEmbeddings", return_value=DeterministicFakeEmbedding(size=12)
        ):
            rag = RAG(Path(directory))
            index_id = rag.add_video(video, [caption])
            docs = rag.get_documents_for_question(index_id, "What does the encoder do?")
        with patch.object(LLM, "complete", return_value="An answer.") as complete:
            llm = LLM(api_key="offline-test")
            answer = llm.answer_question("What does the encoder do?", docs, video, "A video about models.")
        self.assertEqual(answer, "An answer.")
        system, user = complete.call_args.args
        self.assertIn("Example channel", system)
        self.assertIn('"duration": 300', system)
        payload = json.loads(user)
        self.assertEqual(payload["video_overview"], "A video about models.")
        self.assertEqual(payload["retrieved_passages"][0]["url"], f"{video.url}?t=227")

    def test_missing_key_and_invalid_video_url(self):
        with patch("vidrag.llm.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                LLM()
        self.assertEqual(
            youtube_video_id("https://youtu.be/6-fOJ79HW9U?si=test&t=227"), "6-fOJ79HW9U"
        )
        with self.assertRaisesRegex(ValueError, "single YouTube video"):
            youtube_video_id("https://www.youtube.com/playlist?list=example")


if __name__ == "__main__":
    unittest.main()
