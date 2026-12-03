from memo_rag_lab.memo.probe_eval import figure_recall, figures, summarise, token_f1


def test_figures_ignore_years_and_normalise():
    assert figures("Revenue was $4,812 million in 2025, up 12.0% and 75.50%") == {
        "4812", "12", "75.5"}  # fmt: skip


def test_figure_recall_and_f1():
    gold = "NVIDIA's warranty liability was $2,807 million, up from $1,290 million."
    assert figure_recall("It was $2,807 million.", gold) == 0.5
    assert figure_recall("No figures here.", "No figures in gold either.") is None
    assert token_f1(gold, gold) == 1.0
    assert token_f1("completely unrelated words", gold) == 0.0


def test_summarise():
    s = summarise(["$2,807 million", "Santa Clara"], ["$2,807 million", "Santa Clara, California"])
    assert s["n"] == 2 and s["n_with_figures"] == 1
    assert s["figure_recall"] == 1.0 and s["all_figures_correct"] == 1.0
    assert "unstated_figure_recall" not in s


def test_figures_stated_in_question_are_excluded():
    q = "Which NVIDIA segment had operating income of $130,141 million?"
    gold = "Compute & Networking: $130,141 million, up 47%."
    assert figure_recall("Compute & Networking, $130,141 million", gold, q) == 0.0
    assert figure_recall("Compute & Networking, $130,141 million", gold) == 0.5
    assert figure_recall("x", "$130,141 million", q) is None
    s = summarise(["$130,141 million, up 47%"], [gold], [q])
    assert s["n_with_unstated_figures"] == 1 and s["unstated_figure_recall"] == 1.0
