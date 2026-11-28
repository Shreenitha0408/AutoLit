from pathlib import Path

from autolit.compose import render_citations, split_sentences, validate_paragraph
from autolit.evaluation.metrics import (average_precision, cohen_kappa, ndcg_at_k,
                                        precision_at_k, recall_at_k, wilson_ci)
from autolit.fulltext import chunk_text, clean_text
from autolit.grounding import is_grounded, match_score, normalize
from autolit.sources.arxiv import build_query, parse_feed

FIX = Path(__file__).parent / "fixtures"


# ---------- grounding
SRC = ("We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights "
       "and injects trainable rank decomposition matrices into each layer of the Trans-\nformer "
       "architecture, greatly reducing the number of trainable parameters.")


def test_exact_quote_is_grounded():
    ok, s = is_grounded("freezes the pre-trained model weights and injects trainable rank "
                        "decomposition matrices", SRC)
    assert ok and s == 100.0


def test_pdf_hyphenation_and_quotes_are_tolerated():
    ok, _ = is_grounded("each layer of the Transformer architecture, greatly reducing the number", SRC)
    assert ok


def test_fabricated_quote_is_rejected():
    ok, s = is_grounded("LoRA outperforms full fine-tuning on every benchmark by 10 points", SRC)
    assert not ok and s < 90


def test_ellipsis_segments_checked_separately():
    good = "freezes the pre-trained model weights ... greatly reducing the number of trainable parameters"
    bad = "freezes the pre-trained model weights ... and beats every baseline by a wide margin"
    assert is_grounded(good, SRC)[0]
    assert not is_grounded(bad, SRC)[0]


def test_too_short_quote_is_rejected():
    assert is_grounded("LoRA", SRC) == (False, 0.0)


def test_normalize_unicode():
    assert normalize("“Fine–tuning”  ﬁts") == "fine-tuning fits"


# ---------- citation validation
def test_validator_drops_uncited_and_unknown():
    dropped = []
    para = ("Hu et al. (2021) freeze the base weights [P1.c2]. This is clearly the best method. "
            "Dettmers et al. (2023) quantise to 4 bits [P9.c9]. Both cut memory [P1.c2, P2.c1].")
    kept = validate_paragraph(para, {"P1.c2", "P2.c1"}, "t", dropped)
    assert [ids for _, ids in kept] == [["P1.c2"], ["P1.c2", "P2.c1"]]
    assert len(dropped) == 2
    assert dropped[0]["reason"] == "no citation"


def test_render_citations_maps_to_reference_numbers():
    out = render_citations("Both cut memory [P1.c2, P2.c1].", ["P1.c2", "P2.c1"],
                           {"P1.c2": 3, "P2.c1": 1})
    assert out == "Both cut memory [1, 3]."


def test_split_sentences_keeps_decimals():
    s = split_sentences("Accuracy rose to 93.5 percent [P1.c1]. Memory fell [P2.c1].")
    assert len(s) == 2
    s = split_sentences("Hu et al. (2021) freeze weights, e.g. W0 [P1.c1]. Next [P2.c1].")
    assert s[0].startswith("Hu et al. (2021)") and len(s) == 2


# ---------- metrics
def test_ranking_metrics():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b", "c"}
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert recall_at_k(ranked, rel, 4) == 2 / 3
    assert 0 < ndcg_at_k(ranked, rel, 4) < 1
    assert ndcg_at_k(["a", "b", "c"], rel, 3) == 1.0
    assert abs(average_precision(ranked, rel) - (1 + 2 / 3) / 3) < 1e-9


def test_wilson_and_kappa():
    lo, hi = wilson_ci(36, 40)
    assert 0.76 < lo < 0.78 and 0.96 < hi < 0.97
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("aabb"), list("abab"))) < 1e-9


# ---------- arXiv parsing & text processing
def test_parse_arxiv_feed():
    papers = parse_feed((FIX / "arxiv_sample.xml").read_text(encoding="utf-8"))
    ids = {p.arxiv_id for p in papers}
    assert ids == {"2106.09685", "2305.14314"}
    lora = next(p for p in papers if p.arxiv_id == "2106.09685")
    assert lora.year == 2021 and lora.title.startswith("LoRA") and lora.cite_key == "hu2021lora"


def test_build_query():
    assert build_query('"prompt tuning" for llm') == 'all:"prompt tuning" AND all:llm'
    assert build_query('lora methods', 'ti') == 'ti:lora'


def test_clean_text_drops_references():
    body = "Intro text. " * 200 + "\nReferences\n[1] Someone. A paper. 2020."
    assert "Someone" not in clean_text(body)


def test_chunking_tracks_sections():
    text = "1 Introduction\n" + ("Intro sentence. " * 80) + "\n5 Limitations\n" + ("We cannot do X. " * 80)
    chunks = chunk_text(text, size=600, overlap=100)
    assert chunks[0].section == "introduction"
    assert chunks[-1].section == "limitations"


def test_short_name_and_influence():
    from autolit.models import Paper
    from autolit.retrieval import influence_scores, short_name
    assert short_name("LoRA: Low-Rank Adaptation of Large Language Models") == "LoRA"
    assert short_name("Sanity Checks for Saliency Maps") is None
    mk = lambda t, a: Paper("x:" + t, t, a, ["A B"], 2024, "")
    pool = [mk("LoRA: Low-Rank Adaptation", "we adapt"),
            mk("Better adapters", "we improve LoRA"), mk("Other", "LoRA-FA and LoRA work"),
            mk("Unrelated", "nothing here")]
    s = influence_scores(pool)
    assert s[0] == 1.0 and s[1] == 0.0


def test_retry_duration_parsing():
    from autolit.llm import _duration
    assert _duration("577ms") == 0.577
    assert _duration("40.1s") == 40.1
    assert _duration("12m3.5s") == 723.5
    assert _duration("1h2m") == 3720


def test_evidence_window_keeps_raw_symbols():
    from autolit.verify import locate_evidence
    src = "Intro. " * 50 + "The error decreases at a rate of Õ(dL/√n) where n is the sample size. " + "Tail. " * 50
    ex, (a, b) = locate_evidence("the error decreases at a rate of Õ(dL/√n)", src, radius=100)
    assert "√n" in ex and ex[a:b].startswith("The error decreases")


def test_dotenv_handles_notepad_bom(tmp_path, monkeypatch):
    import os
    from autolit.cli import load_dotenv
    f = tmp_path / ".env"
    f.write_bytes("\ufeffAUTOLIT_TEST_KEY=abc123\n# comment\nEMPTY=\n".encode("utf-8"))
    monkeypatch.delenv("AUTOLIT_TEST_KEY", raising=False)
    load_dotenv(f)
    assert os.environ["AUTOLIT_TEST_KEY"] == "abc123"
