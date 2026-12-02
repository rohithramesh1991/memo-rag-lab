from memo_rag_lab.config import REPO_ROOT, load_config, load_pricing


def test_config_loads_and_paths_resolve():
    cfg = load_config()
    assert cfg.paths.resolve("raw_pdfs") == REPO_ROOT / "data" / "raw_pdfs"
    assert cfg.gpu.vram_cap_gb < 14


def test_every_route_model_has_a_price():
    cfg, pricing = load_config(), load_pricing()
    for name, route in cfg.llm.routes.items():
        assert route.model in pricing.anthropic, f"route {name} uses unpriced model {route.model}"


def test_rag_answer_and_executive_final_match():
    cfg = load_config()
    rag, final, closed = (
        cfg.route("rag_answer"),
        cfg.route("executive_final"),
        cfg.route("closed_book"),
    )
    assert (rag.model, rag.effort) == (final.model, final.effort) == (closed.model, closed.effort)


def test_fallback_only_on_models_that_support_it():
    cfg = load_config()
    assert cfg.models.bulk not in cfg.llm.server_side_fallback.models  # Haiku 5.5 has none
    assert cfg.models.reasoning in cfg.llm.server_side_fallback.models
