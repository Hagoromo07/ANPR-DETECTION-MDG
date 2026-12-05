import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tests.fakes import FakeDetector, FakeReader
from anpr_mas.config import load_config, p_star
from anpr_mas.plate_format import apply_confusion_rules, is_valid
from anpr_mas import zones as Z
from anpr_mas.decision import Calibrator, GainModel, ece, PolicyModels
from anpr_mas.agents.message_protocol import Conversation, DET, LECT, VAL, CORR
from anpr_mas.agents.orchestrator_agent import OrchestratorAgent
from anpr_mas.sequential import SequentialPipeline


def cfg(**kw):
    c = load_config({"memory_dir": "/tmp/anpr_mem", "policy_file": "/tmp/nonexistent.json"})
    c.update(kw)
    return c


def test_format():
    assert is_valid("0904FG") and is_valid("6173TBV")
    assert not is_valid("0904F") and not is_valid("09O4FG")
    assert apply_confusion_rules("1234T0A")["text"] == "1234TOA"
    assert apply_confusion_rules("1234TWA")["text"] == "1234TWA"
    assert apply_confusion_rules("1234TWA")["ambiguous"]
    assert apply_confusion_rules("I234T8A")["text"] == "1234TBA"
    assert apply_confusion_rules("12 34-tba")["text"] == "1234TBA"
    assert not apply_confusion_rules("3216IFEX")["valid"]
    assert apply_confusion_rules("ABC", fmt="libre")["valid"]


def test_p_star():
    assert abs(p_star(cfg()) - 0.7) < 1e-9


def test_partition_prop1():
    W, H = 1000, 600
    for m in (1, 2, 4):
        zs = Z.partition(W, H, m, 0.2)
        rng = np.random.default_rng(0)
        for _ in range(500):   # plaques de taille ≤ ρ : toujours entièrement dans une zone
            w, h = rng.uniform(10, 0.2 * W), rng.uniform(5, 0.2 * H)
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            assert any(Z.contains(z, (x, y, x + w, y + h)) for z in zs)


def test_fuse():
    d = [((0, 0, 10, 10), 0.9), ((1, 1, 10, 10), 0.8), ((50, 50, 60, 60), 0.7)]
    assert len(Z.fuse(d, 0.5)) == 2


def test_protocol():
    c = Conversation()
    c.send(DET, "A_D", "A_L"); c.send(LECT, "A_L", "A_C"); c.send(CORR, "A_C", "A_L")
    c.send(LECT, "A_L", "A_C"); c.send(VAL, "A_V", "x")
    try:
        Conversation().send(LECT, "A_L", "A_C"); assert False
    except RuntimeError:
        pass


def test_calibration_ridge():
    rng = np.random.default_rng(1)
    X = np.c_[np.ones(400), rng.uniform(0, 1, 400)]
    y = (rng.uniform(0, 1, 400) < X[:, 1]).astype(float)
    cal = Calibrator().fit(X, y)
    p = [cal.predict(x) for x in X]
    assert ece(p, y) < 0.1
    g = GainModel().fit({"a1": (X, 2 * X[:, 1])}, mu=1e-6)
    assert abs(g.predict("a1", np.array([1, 0.5])) - 1.0) < 1e-3


def scene(low_contrast=False, two=False):
    img = np.zeros((400, 800, 3), np.uint8)
    val = 210 if not low_contrast else 205
    img[100:140, 100:260] = val
    if low_contrast:
        img[...] = np.clip(img.astype(int) - 0, 0, 255)
        img[100:140, 100:260] = 205   # plaque claire sur fond … rendue peu contrastée dans le recadrage
    if two:
        img[300:340, 600:760] = 230
    return img


def test_pipelines():
    c = cfg()
    img = scene(two=True)
    seq = SequentialPipeline(c, FakeDetector(), FakeReader())
    out = seq.process(img)
    assert len(out["results"]) == 2
    for m in (1,):
        with OrchestratorAgent(dict(c, zones=m), FakeDetector(), FakeReader()) as orch:
            for strat in ("aucune", "adaptatif", "fixe", "aleatoire", "tout"):
                r = orch.process(img, strategy=strat)
                assert len(r["results"]) == 2, (strat, r)
                for x in r["results"]:
                    assert x["n_corrections"] <= (5 if strat == "tout" else 3)


def test_correction_recovers():
    """Recadrage uniforme (écart-type nul) → lecture fausse ; a4 (marge) ajoute du fond noir
    et augmente le contraste → lecture juste. La boucle doit récupérer la plaque."""
    c = cfg()
    img = np.zeros((400, 800, 3), np.uint8); img[100:140, 100:260] = 220
    with OrchestratorAgent(c, FakeDetector(), FakeReader()) as orch:
        assert orch.process(img, strategy="aucune")["results"][0]["output"] == "1234TBA"
    # table de confusion : I→1 et 8→B corrigés par A_V, sans boucle
    with OrchestratorAgent(c, FakeDetector(), FakeReader(wrong="1234T")) as orch:
        seq = orch.process(img, strategy="aucune")["results"][0]
        assert seq["output"] == "1234T" and seq["status"] == "rejeté"
        for strat in ("adaptatif", "tout"):
            r = orch.process(img, strategy=strat)["results"][0]
            assert r["output"] == "1234TBA" and r["status"] == "accepté", (strat, r["history"])
        r = orch.process(img, strategy="fixe")["results"][0]
        assert r["n_corrections"] >= 1
        print("   adaptatif:", orch.process(img, strategy="adaptatif")["results"][0]["actions"],
              "| fixe:", r["actions"], r["status"])


def test_zones_multiprocess():
    c = cfg(model_factory="tests.fakes:factory")
    img = scene(two=True)
    for m in (2, 4):
        with OrchestratorAgent(dict(c, zones=m)) as orch:
            r = orch.process(img, strategy="adaptatif")
            texts = sorted(x["output"] for x in r["results"])
            assert len(r["results"]) == 2, (m, r["results"])   # pas de doublon aux frontières
            print("   m =", m, "zones", r["zones"], "->", texts, {k: round(v) for k, v in r["timings_ms"].items()})


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
