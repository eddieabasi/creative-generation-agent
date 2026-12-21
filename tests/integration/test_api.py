def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["gemini"] == "mock-gemini"
    assert payload["embeddings"] == "local-hash"
    assert payload["brand_documents"] >= 8
    assert payload["prompt_layer"] == "dspy"


def test_generate_endpoint(client, brief, expected_shape):
    response = client.post("/generate", json=brief)
    assert response.status_code == 200
    payload = response.json()
    for key in expected_shape["generate_response_keys"]:
        assert key in payload
    assert payload["variants"]
    creative = payload["variants"][0]["creative"]
    for key in expected_shape["creative_keys"]:
        assert creative[key]
    score = payload["variants"][0]["score"]
    for key in expected_shape["score_keys"]:
        assert key in score


def test_generate_rejects_invalid_brief(client):
    response = client.post("/generate", json={"brand_id": "x"})
    assert response.status_code == 422


def test_optimize_and_iterate_endpoints(client, optimize_payload):
    optimize = client.post("/optimize", json=optimize_payload)
    iterate = client.post("/iterate", json=optimize_payload)
    assert optimize.status_code == 200
    assert iterate.status_code == 200
    assert optimize.json()["refined"]["headline"]
    assert iterate.json()["refined"]["image_prompt"]
