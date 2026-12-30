import json

import pytest


def upload(client, name="guide.md", text="# Retries\nSet the retry timeout with --timeout"):
    return client.post("/api/documents", files={"file": (name, text.encode())})


def ask(client, question, conversation_id=None):
    body = {"question": question, "conversation_id": conversation_id}
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200
    return [json.loads(x[6:]) for x in response.text.split("\n\n") if x]


def test_chat_streams_sources_then_tokens_then_done(client, ollama):
    upload(client)
    events = ask(client, "retry timeout?")
    assert [events[0]["type"], events[1]["type"], events[-1]["type"]] == [
        "sources", "token", "done",
    ]
    assert events[0]["sources"][0]["heading"] == "Retries"
    prompt = ollama.requests[0]["messages"][1]["content"]
    assert "[1] (guide.md, section 'Retries')" in prompt


def test_irrelevant_question_is_refused_without_calling_the_llm(client, ollama):
    upload(client)
    events = ask(client, "capital of France")
    assert events[-1]["answered"] is False
    assert events[0]["sources"] == []
    assert ollama.requests == []


def test_irrelevant_chunks_are_left_out_of_the_prompt(client, ollama):
    upload(client)
    upload(client, "other.md", "Database migrations")
    events = ask(client, "retry timeout?")
    assert [s["source"] for s in events[0]["sources"]] == ["guide.md"]
    assert "migrations" not in ollama.requests[0]["messages"][1]["content"]


def test_follow_up_is_rewritten_using_history(client, ollama):
    upload(client)
    first = ask(client, "retry timeout?")[-1]
    ollama.replies = ["How to change the retry timeout?", "Pass it [1]."]
    events = ask(client, "how do I change it?", first["conversation_id"])
    assert events[0]["search_query"] == "How to change the retry timeout?"
    assert events[-1]["conversation_id"] == first["conversation_id"]
    turns = client.get(f"/api/conversations/{first['conversation_id']}").json()
    assert [t["question"] for t in turns] == ["retry timeout?", "how do I change it?"]


def test_llm_outage_is_reported(client, ollama):
    upload(client)
    ollama.online = False
    assert "ollama serve" in ask(client, "retry timeout?")[-1]["message"]
    assert client.get("/query/", params={"question": "retry timeout?"}).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_v1_query_endpoint_keeps_its_fields(client):
    upload(client)
    body = client.get("/query/", params={"question": "retry timeout?"}).json()
    expected = {"response", "question", "sources_used", "query_time_seconds", "note"}
    assert expected <= body.keys()
    assert body["sources_used"] == 1


def test_document_lifecycle(client):
    assert upload(client).json() == {"name": "guide.md", "status": "added"}
    assert upload(client).json()["status"] == "unchanged"
    assert [d["name"] for d in client.get("/api/documents").json()] == ["guide.md"]
    assert client.delete("/api/documents/guide.md").status_code == 204
    assert client.delete("/api/documents/guide.md").status_code == 404


@pytest.mark.parametrize(
    ("name", "text", "status"),
    [("x.exe", "hi", 415), ("x.md", "  ", 422), ("x.pdf", "not a pdf", 422)],
)
def test_bad_uploads(client, name, text, status):
    assert upload(client, name, text).status_code == status


def test_upload_limits_and_path_stripping(client, settings):
    assert upload(client, "../../evil.md").json()["name"] == "evil.md"
    settings.max_upload_mb = 0
    assert upload(client).status_code == 413


def test_read_only_mode(client, settings):
    settings.read_only = True
    assert upload(client).status_code == 403
    assert client.delete("/api/documents/x").status_code == 403


def test_feedback_and_stats(client):
    upload(client)
    done = ask(client, "retry timeout?")[-1]
    ask(client, "capital of France")
    url = f"/api/turns/{done['turn_id']}/feedback"
    assert client.post(url, json={"value": 1}).status_code == 204
    assert client.post(url, json={"value": 7}).status_code == 422
    stats = client.get("/api/stats").json()
    assert (stats["questions"], stats["answered"], stats["helpful"]) == (2, 1, 1)


def test_delete_conversation(client):
    upload(client)
    id_ = ask(client, "retry timeout?")[-1]["conversation_id"]
    assert client.delete(f"/api/conversations/{id_}").status_code == 204
    assert client.get(f"/api/conversations/{id_}").status_code == 404
    assert client.get("/api/stats").json()["questions"] == 0
