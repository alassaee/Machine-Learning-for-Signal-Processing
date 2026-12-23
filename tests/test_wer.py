from cosynth.eval.wer import edit_distance, normalize_words, word_error_rate


def test_normalize_words_ignores_case_and_punctuation():
    assert normalize_words("Hey, can you HEAR me? The truck’s here!") == [
        "hey",
        "can",
        "you",
        "hear",
        "me",
        "the",
        "truck's",
        "here",
    ]


def test_edit_distance_counts_substitutions_insertions_deletions():
    assert edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert edit_distance(["a", "b", "c"], ["a", "c"]) == 1
    assert edit_distance(["a"], ["a", "b", "c"]) == 2


def test_word_error_rate_over_several_sentences():
    references = ["the rain is loud", "go now"]
    hypotheses = ["The rain is loud.", "go"]
    assert word_error_rate(references, hypotheses) == 1 / 6
