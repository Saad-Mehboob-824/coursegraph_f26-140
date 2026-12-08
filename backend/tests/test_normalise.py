import pytest
from modules.compiler import normalise as n


@pytest.mark.parametrize("word,single", [
    ("exponents", "exponent"), ("copulas", "copula"), ("matrices", "matrix"), ("indices", "index"),
    ("analysis", "analysis"), ("series", "series"), ("queues", "queue"), ("trees", "tree"),
    ("classes", "class"), ("processes", "process"), ("dependencies", "dependency"), ("bus", "bus"),
    ("data", "data"), ("vertices", "vertex"), ("boxes", "box"), ("values", "value"),
])
def test_singular(word, single):
    assert n.singular(word) == single


@pytest.mark.parametrize("name,canon", [
    ("Linked Lists", "linked list"), ("the Pearson correlation coefficient", "pearson correlation coefficient"),
    ("self-attention mechanism", "self attention mechanism"), ("Kendall's tau", "kendall's tau"),
    ("  Big   O  ", "big o"), ("marginal distributions", "marginal distribution"), ("C++", "c++"),
    ("Archimedean copulas", "archimedean copula"), ("(hash) table.", "hash table"),
])
def test_canonical(name, canon):
    assert n.canonical(name) == canon


def test_slug_is_stable_and_safe():
    assert n.slug("Kendall's tau") == "kendall_s_tau"
    assert n.slug("linked lists") == n.slug("Linked List") == "linked_list"
    assert n.slug("???") == "concept"


def test_stems_join_inflections_but_not_specialisations():
    assert n.stem_set("sorting") == n.stem_set("sort")
    assert n.stem_set("generator functions") == n.stem_set("generator function")
    assert n.jaccard(n.stem_set("singly linked list"), n.stem_set("linked list")) < 0.75
    assert n.head("singly linked list") == n.head("linked list")


def test_vague_names():
    assert n.is_vague("the thing", {"thing"})
    assert not n.is_vague("hash thing", {"thing"})
