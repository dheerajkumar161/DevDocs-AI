"""Offline fakes: tests never download models or call Ollama."""

import json
import zlib

import httpx
import pytest
from fastapi.testclient import TestClient

from devdocs.api import create_app
from devdocs.chat import ChatService
from devdocs.config import Settings
from devdocs.history import History
from devdocs.index import DocumentIndex, tokenize
from devdocs.llm import OllamaClient


class FakeEmbedder:
    """Hashed bag of words: texts sharing words are close."""

    def query(self, text):
        vector = [0.01] * 256
        for token in tokenize(text):
            vector[zlib.crc32(token.encode()) % 256] += 1
        return vector

    def documents(self, texts):
        return [self.query(t) for t in texts]


class FakeReranker:
    """Scores 5 per shared word, or -10 when nothing overlaps."""

    def scores(self, query, texts):
        words = set(tokenize(query))
        return [5.0 * len(words & set(tokenize(t))) or -10.0 for t in texts]


class FakeOcr:
    """Returns the same text for every image."""

    def __init__(self):
        self.text = "def gradient(x):\nreturn 2 * x"
        self.calls = 0

    def read(self, image):
        self.calls += 1
        assert image.size[0] > 0
        return self.text

    def read_many(self, images):
        return (self.read(open_image()) for open_image in images)

    def stop(self):
        pass


class FakeOllama:
    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[str] = []
        self.models = ["test-model"]
        self.online = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.online:
            raise httpx.ConnectError("offline", request=request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0) if self.replies else "Use the flag [1]."
        lines = [json.dumps({"message": {"content": w + " "}}) for w in reply.split()]
        return httpx.Response(200, text="\n".join(lines))


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "data", docs_dir=tmp_path / "docs")


@pytest.fixture
def ocr():
    return FakeOcr()


@pytest.fixture
def index(settings, ocr):
    return DocumentIndex(settings, FakeEmbedder(), FakeReranker(), ocr)


@pytest.fixture
def ollama():
    return FakeOllama()


@pytest.fixture
def client(settings, index, ollama):
    llm = OllamaClient(settings, transport=httpx.MockTransport(ollama))
    history = History(settings.data_dir / "history.sqlite3")
    service = ChatService(settings, index, llm, history)
    with TestClient(create_app(settings, service)) as test_client:
        yield test_client
