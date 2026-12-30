"""Tests for content preprocessing, similarity, and topic/suitability analysis."""

from __future__ import annotations

from campaign_auditor.content_analysis import (
    TextEmbedder,
    analyze_topics_and_suitability,
    compute_batch_campaign_similarity,
    compute_campaign_similarity,
    preprocess_caption,
)
from campaign_auditor.data import generate_synthetic_dataset, get_sample_campaigns


def test_preprocessing_strips_urls_and_extracts_hashtags() -> None:
    prep = preprocess_caption("Check out https://example.com @brand #Fitness #Nutrition!")
    assert "fitness" in prep.hashtags
    assert "nutrition" in prep.hashtags
    assert "https" not in prep.cleaned
    assert "fitness" in prep.tokens


def test_relevant_vs_irrelevant_campaign_content() -> None:
    df = generate_synthetic_dataset()
    protein_campaign = get_sample_campaigns()[0]
    brief_text = f"{protein_campaign['product']} {protein_campaign['brief']}"

    fitness_posts = df[df["creator_id"] == "creator_fitness_steady"][["post_id", "caption"]].to_dict(
        orient="records"
    )
    gaming_posts = df[df["creator_id"] == "creator_gaming_mismatch"][["post_id", "caption"]].to_dict(
        orient="records"
    )

    sim_fit = compute_campaign_similarity(brief_text, fitness_posts)
    sim_game = compute_campaign_similarity(brief_text, gaming_posts)

    assert sim_fit.similarity_score > sim_game.similarity_score
    assert sim_fit.relevance in ("high", "moderate")
    assert sim_game.relevance == "low"


def test_missing_campaign_requirements_and_ambiguous_content() -> None:
    ambiguous_posts = [
        {"post_id": "a1", "caption": "Good vibes only today!"},
        {"post_id": "a2", "caption": "Monday mood and coffee."},
    ]
    sim_res = compute_campaign_similarity("Plant-based protein recovery drink", ambiguous_posts)
    topic_res = analyze_topics_and_suitability(
        captions=[p["caption"] for p in ambiguous_posts],
        required_topics=[],
        brief_text="Plant-based protein recovery drink",
        brand_safety_notes=None,
    )
    assert sim_res.relevance == "low"
    assert any("required_topics" in lim for lim in topic_res.limitations)
    assert any("brand safety" in lim.lower() for lim in topic_res.limitations)


def test_topic_matching_avoids_substring_false_positives() -> None:
    captions = [
        "Morning cardio session and daily strength training",
        "Crunchy granola bowl and ergonomic desk setup tour",
    ]
    res = analyze_topics_and_suitability(
        captions=captions,
        required_topics=["car", "ai", "run", "desk setup"],
        brand_safety_notes="Standard disclosure",
    )
    assert "car" in res.missing_topics
    assert "ai" in res.missing_topics
    assert "run" in res.missing_topics
    assert "desk setup" in res.matched_topics


def test_batch_similarity_uses_shared_representation_across_creators() -> None:
    df = generate_synthetic_dataset()
    protein_campaign = get_sample_campaigns()[0]
    brief_text = f"{protein_campaign['product']} {protein_campaign['brief']}"

    creators_posts = {
        cid: group[["post_id", "caption"]].to_dict(orient="records")
        for cid, group in df.groupby("creator_id")
        if cid in ("creator_fitness_steady", "creator_tech_viral", "creator_gaming_mismatch")
    }

    batch_res = compute_batch_campaign_similarity(brief_text, creators_posts)
    assert set(batch_res.keys()) == {
        "creator_fitness_steady",
        "creator_tech_viral",
        "creator_gaming_mismatch",
    }

    models = {r.embedding_model for r in batch_res.values()}
    assert len(models) == 1  # All creators scored in the exact same fitted representation.

    fit_score = batch_res["creator_fitness_steady"].similarity_score
    tech_score = batch_res["creator_tech_viral"].similarity_score
    game_score = batch_res["creator_gaming_mismatch"].similarity_score

    assert fit_score > tech_score > game_score
    assert batch_res["creator_gaming_mismatch"].relevance == "low"

    # Verify fitted TextEmbedder.transform is deterministic and invariant across separate calls.
    embedder = TextEmbedder(prefer_sentence_transformers=False).fit(
        [brief_text, "fitness protein workout", "gaming esports mouse"]
    )
    v1 = embedder.transform(["fitness protein workout"]).vectors
    v2 = embedder.transform(["fitness protein workout", "unrelated extra caption"]).vectors[0:1]
    assert abs(float((v1 * v2).sum()) - 1.0) < 1e-6
