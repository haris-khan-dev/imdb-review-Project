def test_imports():
    try:
        import pandas
        import nltk.corpus
        import nltk.tokenize
        import spacy
    except ImportError as e:
        assert False, f"Import failed: {e}"

    assert True, "All imports are successful."