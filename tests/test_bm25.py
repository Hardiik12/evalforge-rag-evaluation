from app.retrieval.bm25 import BM25PlusRetriever, BM25Retriever, tokenize


def test_bm25_tokenize():
    tokens = tokenize("Annual leave policy: 18 days!")
    assert tokens == ["annual", "leave", "policy", "18", "days"]


def test_bm25_single_chunk_corpus():
    text = "Employees receive 18 days of annual leave per calendar year."
    chunks = [{"id": "c1", "document_id": "d1", "text": text}]
    retriever = BM25PlusRetriever(chunks)

    # Matching query
    results = retriever.search("How many annual leave days do employees receive?", top_k=5)
    assert len(results) == 1
    assert results[0]["id"] == "c1"
    assert results[0]["score"] > 0.0

    # Non-matching query
    results_nomatch = retriever.search("Quantum astrophysics space telescope", top_k=5)
    assert len(results_nomatch) == 0


def test_bm25_one_document_corpus():
    # Verify backward compatible BM25Retriever alias works as expected on 1-doc corpus
    text = (
        "Remote Work Policy: Employees may work remotely up to two days per week "
        "with manager approval."
    )
    chunks = [{"id": "c-remote", "document_id": "d-remote", "text": text}]
    retriever = BM25Retriever(chunks)

    res = retriever.search("remote work policy", top_k=1)
    assert len(res) == 1
    assert res[0]["id"] == "c-remote"
    assert res[0]["score"] > 0.0


def test_bm25_small_corpus():
    chunks = [
        {
            "id": "c1",
            "document_id": "d1",
            "text": "Annual leave policy: 18 days granted per calendar year.",
        },
        {
            "id": "c2",
            "document_id": "d1",
            "text": "Sick leave policy: 10 days of paid sick leave per year.",
        },
        {
            "id": "c3",
            "document_id": "d2",
            "text": "Travel reimbursement guidelines and per diem allowances.",
        },
        {
            "id": "c4",
            "document_id": "d3",
            "text": "Engineering on-call rotation schedules and compensation.",
        },
    ]
    retriever = BM25PlusRetriever(chunks)

    # Search for annual leave
    res = retriever.search("annual leave", top_k=2)
    assert len(res) >= 1
    assert res[0]["id"] == "c1"

    # Search for sick leave
    res_sick = retriever.search("paid sick leave", top_k=2)
    assert len(res_sick) >= 1
    assert res_sick[0]["id"] == "c2"


def test_bm25_query_with_no_matching_terms():
    chunks = [
        {"id": "c1", "document_id": "d1", "text": "Python backend engineering with FastAPI."},
        {"id": "c2", "document_id": "d2", "text": "PostgreSQL database optimization and indexing."},
    ]
    retriever = BM25PlusRetriever(chunks)
    res = retriever.search("astronomy mars rover voyage", top_k=5)
    assert res == []


def test_bm25_correct_ranking_order():
    # Document with higher frequency of matching term should rank higher
    chunks = [
        {
            "id": "low_tf",
            "document_id": "d1",
            "text": "Python is a programming language used for scripting.",
        },
        {
            "id": "high_tf",
            "document_id": "d2",
            "text": "Python is awesome. Learn Python, write Python, and master Python programming.",
        },
        {"id": "no_match", "document_id": "d3", "text": "Java and C++ are compiled languages."},
    ]
    retriever = BM25PlusRetriever(chunks)
    res = retriever.search("Python programming", top_k=3)
    assert len(res) == 2  # no_match should have score 0 and be excluded
    assert res[0]["id"] == "high_tf"
    assert res[1]["id"] == "low_tf"
    assert res[0]["score"] > res[1]["score"]


def test_bm25_empty_corpus_and_invalid_top_k():
    retriever = BM25PlusRetriever([])
    assert retriever.search("anything", top_k=5) == []

    chunks = [{"id": "c1", "document_id": "d1", "text": "sample text"}]
    retriever2 = BM25PlusRetriever(chunks)
    assert retriever2.search("sample", top_k=0) == []
    assert retriever2.search("sample", top_k=-1) == []
    assert retriever2.search("", top_k=5) == []
