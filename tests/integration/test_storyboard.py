"""Storyboard: generate creatives from a sample brief and evaluate structure."""


def test_storyboard_generate_then_optimize(client, brief, optimize_payload, expected_shape):
    generated = client.post("/generate", json=brief)
    assert generated.status_code == 200
    payload = generated.json()

    assert payload["brand_id"] == "northstar-outdoor"
    assert len(payload["variants"]) == brief["variant_count"]
    assert payload["recommended_variant_id"]
    assert payload["explanation"]
    assert payload["context_used"]
    retrieved_ids = {chunk["doc_id"] for chunk in payload["context_used"]}
    assert any(doc_id.startswith("ns-") for doc_id in retrieved_ids)

    ranks = [item["rank"] for item in payload["variants"]]
    assert ranks == list(range(1, len(ranks) + 1))

    for item in payload["variants"]:
        creative = item["creative"]
        for key in expected_shape["creative_keys"]:
            assert isinstance(creative[key], str) and creative[key].strip()
        assert len(creative["headline"]) <= brief["performance_constraints"]["max_headline_chars"]
        assert len(creative["body"]) <= brief["performance_constraints"]["max_body_chars"]
        assert item["score"]["overall"] >= 0
        blob = f"{creative['headline']} {creative['body']}".lower()
        for claim in brief["performance_constraints"]["forbidden_claims"]:
            assert claim.lower() not in blob

    winner = payload["variants"][0]["creative"]
    optimize_payload = {
        **optimize_payload,
        "creative": {
            "headline": winner["headline"],
            "body": winner["body"],
            "cta": winner["cta"],
            "image_prompt": winner["image_prompt"],
        },
        "feedback": "Keep the traction proof and make the call to action more specific.",
    }
    optimized = client.post("/optimize", json=optimize_payload)
    assert optimized.status_code == 200
    refined = optimized.json()["refined"]
    for key in expected_shape["creative_keys"]:
        assert refined[key]
    assert optimized.json()["changes"]
    assert optimized.json()["score"]["overall"] >= 0
