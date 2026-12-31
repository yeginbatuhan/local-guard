from local_guard.ocr import respace
from local_guard.pii import locate


def box(x0, x1):
    return [[x0, 0], [x1, 0], [x1, 20], [x0, 20]]


def test_respace_restores_wide_gaps_and_camel_case():
    text = "AdresNilufer"
    boxes = [box(i * 10, i * 10 + 9) for i in range(5)] + [box(60 + i * 10, 69 + i * 10) for i in range(7)]
    spaced, rects = respace(text, boxes)
    assert spaced == "Adres Nilufer"
    assert len(rects) == len(spaced)


def test_respace_keeps_email_glued():
    text = "ali@x.com"
    boxes = [box(i * 10, i * 10 + 9) for i in range(3)] + [box(45 + i * 10, 54 + i * 10) for i in range(6)]
    assert respace(text, boxes)[0] == "ali@x.com"


def test_locate_tolerates_ocr_noise():
    text = "Adres:Nilufer Mahallesi Meh met Caddesi No:8\nDaire 20 Nilufer/Bursa."
    found = locate(text, "ADRES", ["Nilüfer Mahallesi Mehmet Caddesi No: 8 Daire 20 Nilüfer/Bursa"])
    assert found and found[0].text.endswith("Nilufer/Bursa")


def test_demo_graph_routes():
    from local_guard.demo import GRAPH

    graph = GRAPH.get_graph()
    assert {"ocr", "detect", "mask", "cover_image", "guard_question", "answer", "leak_check", "redact"} <= set(graph.nodes)
