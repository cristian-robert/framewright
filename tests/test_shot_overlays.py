"""Overlays that belong to a shot travel with it through a moving transition; everything else stays where it is."""

import numpy as np
import pytest

W, H = 320, 180


@pytest.fixture
def film(run, engine, request):
    """Two shots of 2 s, dark blue and dark green, with a transition of 0.6 s in the middle, and a white box over the first."""
    p = run("project_create", name=request.node.name[:30], format=f"{W}x{H}", fps=30).data["project"]
    run("edit", project=p, ops=[{"op": "add", "color": "#000060", "at": 0, "duration": 2, "track": "v1"}, {"op": "add", "color": "#004000", "at": 2, "duration": 2, "track": "v1"}])

    class Film:
        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def box(self, t, colour=(255, 255, 255)):
            """Middle of the pixels of a colour."""
            f = engine.frames(self.doc, None, [t], None)[0][..., :3].astype(int)
            ys, xs = np.nonzero(np.abs(f - colour).max(2) < 70)
            return (xs.mean(), ys.mean()) if len(xs) > 30 else None

        def frame(self, t):
            return engine.frames(self.doc, None, [t], None)[0][..., :3].astype(int)

        def shot_edge(self, t):
            """Where the green shot begins."""
            f = engine.frames(self.doc, None, [t], None)[0].astype(int)[4]
            g = np.nonzero(f[:, 1] > f[:, 2])[0]
            return g.min() if len(g) else W

        doc = property(lambda self: engine.store(p).doc)
        shots = property(lambda self: [c.id for c in self.doc.seq().tracks[0].clips])

    return Film()


def white(at, dur, x=100, **k):
    return {"op": "add", "shape": {"shape": "rect", "w": 40, "h": 30, "fill": "#FFFFFF"}, "at": at, "duration": dur, "x": x, "y": 90, "track": "v2", **k}


def test_a_card_slides_away_with_its_shot(film):
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, white(0.5, 1.5))
    still, seen = film.box(1.5)[0], []
    for t in (1.75, 1.85, 1.95, 2.05):
        b, edge = film.box(t), film.shot_edge(t)
        gone = W - edge
        seen.append(gone)
        want = still - gone
        if want > 25:
            assert b[0] == pytest.approx(want, abs=3), t  # as far as the shot itself, also after its own end at the cut
        elif want < -25:
            assert b is None
    assert seen == sorted(seen) and seen[-1] > 60


def test_a_title_of_the_next_shot_comes_in_with_it(film):
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, white(2, 1.5))
    for t in (1.95, 2.1, 2.2):
        edge, b = film.shot_edge(t), film.box(t)
        if edge + 100 < W - 25:
            assert b[0] == pytest.approx(edge + 100, abs=3), t
    assert film.box(2.6)[0] == pytest.approx(100, abs=1)


def test_a_title_over_two_cuts_of_one_scene(film):
    """The first shot is cut in two with a plain cut; its title lies over both halves and still leaves with the scene."""
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, {"op": "split", "at": 1.0}, white(0, 2))
    assert film.box(1.0)[0] == pytest.approx(100, abs=1)
    assert film.box(1.79)[0] == pytest.approx(100 - (W - film.shot_edge(1.79)), abs=3) and film.box(1.79)[0] < 95


@pytest.mark.parametrize(("why", "over", "kind"), [("a header over both shots", white(0.5, 3), "push"), ("told to stay", white(0.5, 1.5, shot="none"), "push"), ("a dissolve does not move", white(0.5, 1.5), "crossfade")])
def test_what_stays_in_place(film, why, over, kind):
    film.edit({"op": "transition", "type": kind, "clip": film.shots[1], "duration": 0.6}, over)
    assert film.box(1.9)[0] == pytest.approx(100, abs=1), why


def test_a_pinned_track_stays(film):
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, white(0.5, 1.5), {"op": "set_track", "track": "v2", "pinned": True})
    assert film.box(1.95)[0] == pytest.approx(100, abs=1)


def test_named_shot_fades_with_it(film):
    """Told which shot it belongs to, an overlay also goes along in a dissolve, up to its end."""
    a, b = film.shots
    film.edit({"op": "transition", "type": "crossfade", "clip": b, "duration": 0.6}, white(0.5, 1.5, shot=a))
    f = lambda t: film.doc and film.box(t, (255, 255, 255))
    assert f(1.6) and f(2.2) is None and film.box(2.05, (140, 160, 140))


def test_an_overlay_that_leaves_before_the_cut_is_not_brought_back(film):
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, white(0.5, 1.0))
    assert film.box(1.4) and film.box(1.6) is None and film.box(1.9) is None


def test_the_last_shot_takes_its_card_out(film):
    film.edit({"op": "set", "clip": film.shots[1], "transition_out": {"type": "push", "duration": 0.6}}, white(2.5, 1.5))
    assert film.box(3.0)[0] == pytest.approx(100, abs=1) and (film.box(3.7) is None or film.box(3.7)[0] < 95)


def test_copies_and_halves_keep_their_overlays(run, engine, film):
    film.edit(white(0.5, 0.5, shot=film.shots[0]), white(1.3, 0.5, shot=film.shots[0]), {"op": "split", "at": 1.2})
    a, b = film.doc.seq().tracks[1].clips
    first, second = film.shots[:2]
    assert a.shot == first and b.shot == second
    film.edit({"op": "add_sequence", "name": "copy", "id": "copy", "copy_of": "main"})
    s = film.doc.sequences["copy"]
    assert [c.shot for c in s.tracks[1].clips] == [c.id for c in s.tracks[0].clips[:2]]


def test_finished_parts_are_not_reused_when_a_travelling_card_changes(film):
    """The card ends at the cut and shows until the push is over, so the part after the cut depends on it and on what makes up its scene."""
    from framewright.render.export import fingerprint

    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, white(0.5, 1.5), {"op": "split", "at": 0.4})
    key = lambda: fingerprint(film.doc, film.doc.seq(), 2.15, 3.0, None, "")
    one = key()
    film.edit({"op": "set", "clip": "track:v2", "shape.fill": "#FF0000"})
    two = key()
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.1})  # far away: the card's scene starts later now
    assert len({one, two, key()}) == 3 and key() == key()


def test_the_look_of_a_track_stays_on_what_travels(film):
    """Half see-through before the move, and half see-through while it goes."""
    film.edit({"op": "transition", "type": "push", "clip": film.shots[1], "duration": 0.6}, white(0.5, 1.5), {"op": "set_track", "track": "v2", "opacity": 0.5})
    grey = film.frame(1.5)[90, 100]
    assert 100 < grey.max() < 190
    x = 100 - (W - film.shot_edge(1.79))
    assert 30 < x < 95 and np.abs(film.frame(1.79)[90, x] - grey).max() < 12
