from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from stackreg.config import AlignConfig
from stackreg.export import decompose, export_result
from stackreg.features import build_features
from stackreg.io import discover_slices
from stackreg.pipeline import align_stack

TISSUE_CENTER = np.array([60.0, 50.0])
GENE_RNG = np.random.default_rng(0)
GENE_CENTERS = GENE_RNG.uniform([15, 18], [110, 82], size=(40, 2))
GENE_SIGMA = GENE_RNG.uniform(6, 18, size=40)


def section_transform(angle, shift, flip=False):
    """3x3 map from tissue coordinates to the section's own coordinates."""
    th = np.deg2rad(angle)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    F = np.diag([-1.0 if flip else 1.0, 1, 1])
    T1 = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]], float)
    T0 = np.array([[1, 0, -TISSUE_CENTER[0]], [0, 1, -TISSUE_CENTER[1]], [0, 0, 1]])
    return T1 @ R @ F @ T0


def make_section(T, seed, size=200):
    ys, xs = np.mgrid[0:size, 0:size]
    q = np.c_[xs.ravel(), ys.ravel()].astype(float)
    Ti = np.linalg.inv(T)
    p = q @ Ti[:2, :2].T + Ti[:2, 2]
    inside = (((p[:, 0] - 60) / 48) ** 2 + ((p[:, 1] - 50) / 32) ** 2 < 1) | (
        np.hypot(p[:, 0] - 100, p[:, 1] - 22) < 17)
    q, p = q[inside], p[inside]
    d2 = ((p[:, None, :] - GENE_CENTERS[None]) ** 2).sum(-1)
    lam = 2 + 40 * np.exp(-d2 / (2 * GENE_SIGMA ** 2))
    X = np.random.default_rng(seed).poisson(lam).astype(np.float32)
    a = ad.AnnData(X=sp.csr_matrix(X), obsm={"spatial": q})
    a.var_names = [f"g{i}" for i in range(X.shape[1])]
    return a


def write_stack(folder: Path, specs):
    Ts = []
    for k, (angle, shift, flip) in enumerate(specs):
        T = section_transform(angle, shift, flip)
        make_section(T, seed=k).write_h5ad(folder / f"{k}.sec{k}.h5ad")
        Ts.append(T)
    return Ts


def expected_coords(Ts, k, ref, coords):
    M = Ts[ref] @ np.linalg.inv(Ts[k])
    return coords @ M[:2, :2].T + M[:2, 2]


def test_discover_orders_by_leading_number(tmp_path):
    for name in ("10.d.h5ad", "2.c.h5ad", "0.a.h5ad", "1.b.h5ad"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in discover_slices(tmp_path)] == ["0.a.h5ad", "1.b.h5ad", "2.c.h5ad", "10.d.h5ad"]


def test_rigid_recovers_known_transforms(tmp_path):
    Ts = write_stack(tmp_path, [(0, (80, 70), False), (35, (100, 95), False), (-60, (90, 110), False)])
    cfg = AlignConfig(reference=0, n_components=6)
    res = align_stack(build_features(discover_slices(tmp_path), cfg), cfg)
    for k in range(3):
        coords = res.images[k].coords
        err = np.linalg.norm(res.aligned_coords(k) - expected_coords(Ts, k, 0, coords), axis=1)
        assert err.mean() < 0.6, (k, err.mean())
    assert decompose(res.matrix(1))["rotation_deg"] == pytest.approx(-35, abs=0.5)


def test_flip_detection_and_export(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    Ts = write_stack(src, [(0, (80, 70), False), (20, (95, 100), True)])
    cfg = AlignConfig(reference=0, allow_flip=True, n_components=6)
    res = align_stack(build_features(discover_slices(src), cfg), cfg)
    assert decompose(res.matrix(1))["flip"]
    err = np.linalg.norm(res.aligned_coords(1) - expected_coords(Ts, 1, 0, res.images[1].coords), axis=1)
    assert err.mean() < 0.6

    out = export_result(res, tmp_path / "out")
    a = ad.read_h5ad(out / "aligned_h5ad" / "1.sec1.h5ad")
    assert np.allclose(a.obsm["spatial_aligned"], res.aligned_coords(1))
    assert np.allclose(a.obsm["spatial"], res.images[1].coords)
    for name in ("transforms.json", "transforms.csv", "pair_metrics.csv", "aligned_stack.tif",
                 "qc/overview_after.png", "qc/reslice.png", "qc/metrics.png"):
        assert (out / name).exists(), name


def test_nonrigid_corrects_local_deformation(tmp_path):
    from stackreg.pipeline import refine_nonrigid

    Ts = write_stack(tmp_path, [(0, (80, 70), False), (15, (95, 90), False), (-10, (85, 100), False)])
    path = tmp_path / "2.sec2.h5ad"
    a = ad.read_h5ad(path)
    true_xy = a.obsm["spatial"].copy()
    a.obsm["spatial"] = true_xy + 3.0 * np.sin(true_xy[:, ::-1] / 15.0)   # smooth local distortion
    a.write_h5ad(path)

    cfg = AlignConfig(reference=1, n_components=6, nonrigid_iters=30)
    res = align_stack(build_features(discover_slices(tmp_path), cfg), cfg)

    def error(k, xy):
        return np.linalg.norm(res.aligned_coords(k) - expected_coords(Ts, k, 1, xy), axis=1).mean()

    rigid = error(2, true_xy)
    kept = refine_nonrigid(res, [0, 2])
    assert 2 in kept
    assert error(2, true_xy) < 0.7 * rigid, (rigid, error(2, true_xy))
    assert error(0, res.images[0].coords) < 1.5


def test_ion_store_and_renderer(tmp_path):
    from stackreg import qc
    from stackreg.gui.render import Renderer
    from stackreg.ions import IonStore

    src = tmp_path / "in"
    src.mkdir()
    write_stack(src, [(0, (80, 70), False), (25, (95, 100), False)])
    paths = discover_slices(src)
    store = IonStore.open_or_build(paths, folder=tmp_path / "cache")
    assert store.find("g7") == 7 and store.find("G1") == 1 and store.find("nope") is None
    a = ad.read_h5ad(paths[1])
    raw = a.X.toarray()[:, 7]
    norm = np.log1p(raw * 1e4 / a.X.toarray().sum(1))
    assert np.allclose(store.values(7)[1], norm, atol=0.02)
    store.close()
    assert IonStore.open_or_build(paths, folder=tmp_path / "cache").n_sections == 2  # reused from cache

    cfg = AlignConfig(reference=0, n_components=6)
    res = align_stack(build_features(paths, cfg), cfg)
    R = Renderer()
    R.set_result(res)
    rgb_pca = R.color(1)
    store = IonStore.open_or_build(paths, folder=tmp_path / "cache")
    R.set_ion("g7", store.values(7))
    s, m = R.scalar(1)
    assert rgb_pca.shape == R.color(1).shape == (res.canvas, res.canvas, 3)
    assert 0 <= s.min() and s.max() <= 1 and (s[m > 0.5] > 0).mean() > 0.9
    assert len(R.spot_colors(1)) == len(R.spot_positions(1)) == len(res.images[1].coords)
    assert "g7" in R.describe(1, True, res.canvas // 2, res.canvas // 2)
    assert qc.checkerboard(rgb_pca, R.color(1), 8).shape == rgb_pca.shape
    flow = np.zeros((2, res.canvas, res.canvas), np.float32)
    assert np.allclose(qc.warped_grid(flow, 10) > 0.5, qc.grid_lines(flow.shape[1:], 10) > 0.5)
    store.close()


def test_infer_z_from_names():
    from stackreg.io import infer_z

    names = ["0.demoA_1_10.sm.h5ad", "1.demoA_2_20.sm.h5ad", "2.demoA__1.sm.h5ad", "3.demoB_1_40.sm.h5ad",
             "4.demoB_3_55.sm.h5ad", "5.demoB_9.h5ad"]
    z, src = infer_z([Path(n) for n in names])
    assert z.tolist() == [10, 20, 30, 40, 55, 65]
    assert src == ["file", "file", "interpolated", "file", "file", "interpolated"]
    z, src = infer_z([Path(f"{k}.a.h5ad") for k in range(4)])
    assert z.tolist() == [0, 1, 2, 3] and set(src) == {"index"}


def test_landmark_fit_and_params_roundtrip():
    from stackreg.register import fit_points, make_matrix, matrix_to_params, params_to_matrix

    A = make_matrix((50, 40), angle=23, tx=5, ty=-7, flip=True)
    src = np.array([[10, 12], [80, 30], [40, 90], [65, 70]], float)
    dst = src @ A[:2, :2].T + A[:2, 2]
    B, rms = fit_points(src, dst, allow_flip=True)
    assert np.allclose(A, B) and rms < 1e-9
    assert np.linalg.det(fit_points(src, dst)[0][:2, :2]) > 0  # no flip unless allowed
    p = matrix_to_params(A, (60, 60))
    assert p["flip"] and np.allclose(params_to_matrix(p, (60, 60)), A)


def test_damaged_section_is_bridged(tmp_path):
    from stackreg.pipeline import flag_suspicious

    specs = [(0, (80, 70), False), (8, (85, 75), False), (16, (90, 80), False), (24, (95, 85), False),
             (32, (100, 90), False), (40, (100, 95), False)]
    Ts = write_stack(tmp_path, specs)
    bad = tmp_path / "2.sec2.h5ad"
    a = ad.read_h5ad(bad)
    a.X = a.X[np.random.default_rng(1).permutation(a.n_obs)]   # same outline, scrambled molecules
    a.write_h5ad(bad)
    cfg = AlignConfig(reference=0, n_components=6)
    res = align_stack(build_features(discover_slices(tmp_path), cfg), cfg)
    assert res.damaged == {2}
    assert res.alignments[3].targets == [1, 0]
    m = res.pair_metrics()
    assert flag_suspicious(m, res.damaged)[1] and flag_suspicious(m, res.damaged)[2]
    for k in (3, 4, 5):
        err = np.linalg.norm(res.aligned_coords(k) - expected_coords(Ts, k, 0, res.images[k].coords), axis=1)
        assert err.mean() < 0.8, (k, err.mean())


def test_project_roundtrip_cache_and_import(tmp_path):
    from stackreg.export3d import export_3d
    from stackreg.ions import IonStore
    from stackreg.project import import_transforms, load_or_build_features, load_project, read_transforms

    src = tmp_path / "in"
    src.mkdir()
    write_stack(src, [(0, (80, 70), False), (20, (95, 100), False), (-15, (90, 85), False)])
    paths = discover_slices(src)
    cfg = AlignConfig(reference=1, n_components=6, z_spacing=2.5)
    fs = load_or_build_features(paths, cfg, folder=tmp_path / "cache")
    fs2 = load_or_build_features(paths, cfg, folder=tmp_path / "cache")
    assert np.allclose(fs.images[2].feat, fs2.images[2].feat) and len(list((tmp_path / "cache").iterdir())) == 1
    res = align_stack(fs2, cfg)
    res.apply_manual(2, angle=3, tx=1)
    out = export_result(res, tmp_path / "out", write_h5ad=True, write_report=False)

    r2 = load_project(out / "project.stackreg")
    assert r2.reference == 1 and r2.alignments[2].manual and r2.cfg.z_spacing == 2.5
    for k in range(3):
        assert np.allclose(r2.aligned_coords(k), res.aligned_coords(k))
    r3 = import_transforms(read_transforms(out / "transforms.json"), fs)
    for k in range(3):
        assert np.allclose(r3.aligned_coords(k), res.aligned_coords(k), atol=1e-4)
    a = ad.read_h5ad(out / "aligned_h5ad" / paths[2].name)
    assert np.allclose(a.obsm["spatial_aligned_3d"][:, 2], 2 * 2.5)

    store = IonStore.open_or_build(paths, folder=tmp_path / "cache")
    files = export_3d(res, tmp_path / "e3d", store, ["g3", "g5"], 1)
    import tifffile
    vol = tifffile.imread(files[0])
    assert vol.shape == (3, 3, res.canvas, res.canvas) and vol[0].max() > 0
    pts = np.loadtxt(files[1], delimiter=",", skiprows=1)
    assert pts.shape == (sum(len(img.coords) for img in res.images), 7)
    assert files[2].stat().st_size > 15 * len(pts)
    store.close()


def test_manual_adjustment_and_undo(tmp_path):
    write_stack(tmp_path, [(0, (80, 70), False), (10, (90, 80), False), (20, (95, 90), False)])
    cfg = AlignConfig(reference=0, n_components=6)
    res = align_stack(build_features(discover_slices(tmp_path), cfg), cfg)
    before = [res.matrix(k).copy() for k in range(3)]
    assert res.apply_manual(1, angle=5, tx=2, propagate=True) == [1, 2]
    assert not np.allclose(res.matrix(2), before[2])
    assert np.allclose(res.matrix(0), before[0])
    propagated = [res.matrix(k).copy() for k in range(3)]
    flow = np.zeros((2, res.canvas, res.canvas), np.float32)
    res.alignments[2].flow = flow
    res.set_matrix(2, np.eye(3), propagate=False)
    assert res.undo_manual(2, propagate=True) == [2]
    assert res.alignments[2].flow is flow and res.alignments[2].manual
    assert all(np.array_equal(res.matrix(k), propagated[k]) for k in range(3))
    assert res.undo_manual(1, propagate=False) == [1, 2]
    assert all(not a.manual for a in res.alignments)
    assert all(np.allclose(res.matrix(k), before[k]) for k in range(3))


def test_local_metrics_match_full_recalculation(tmp_path, monkeypatch):
    from stackreg import pipeline

    write_stack(tmp_path, [(i * 4, (80, 70), False) for i in range(6)])
    cfg = AlignConfig(reference=0, n_components=4)
    res = align_stack(build_features(discover_slices(tmp_path), cfg), cfg)
    original = res.pair_metrics()
    calls = []
    score = pipeline.score_parts

    def count_scores(*args):
        calls.append(None)
        return score(*args)

    monkeypatch.setattr(pipeline, "score_parts", count_scores)
    res.apply_manual(2, tx=4, propagate=False)
    incremental = res.pair_metrics()
    assert len(calls) == 4  # two adjacent and two skip-one pairs touch section 2
    res.invalidate()
    assert res.pair_metrics() == incremental
    assert incremental != original
    res.undo_manual(2, propagate=False)
    assert res.pair_metrics() == original


@pytest.fixture(scope="module")
def qt_app():
    with pytest.MonkeyPatch.context() as env:
        env.setenv("QT_QPA_PLATFORM", "offscreen")
        from stackreg.gui.app import W
        yield W.QApplication.instance() or W.QApplication([])


@pytest.fixture
def gui_window(tmp_path, monkeypatch, qt_app):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from stackreg.gui.app import MainWindow, QtCore, theme

    settings = QtCore.QSettings(str(tmp_path / "test.ini"), QtCore.QSettings.IniFormat)
    monkeypatch.setattr(QtCore, "QSettings", lambda *args: settings)
    monkeypatch.chdir(tmp_path)
    theme.Fonts.init()
    theme.apply(qt_app, theme.DARK)
    win = MainWindow()
    yield win
    win.dirty = False
    win.close()


def test_gui_rerun_and_review_navigation(tmp_path, monkeypatch, gui_window):
    from stackreg.gui.app import OVERLAY, CHECKER
    from stackreg.project import feature_cache_key

    win = gui_window
    src = tmp_path / "inputs"
    src.mkdir()
    write_stack(src, [(0, (80, 70), False), (6, (82, 70), False), (12, (84, 70), False)])
    win.in_edit.setText(str(src))
    monkeypatch.setattr(win, "_start", lambda job, done: done(job(lambda *_: None)))
    win._on_run()
    fs, key = win.fs, win.fs_key
    win._on_run()
    assert win.fs is fs
    changed = src / "1.sec1.h5ad"
    data = ad.read_h5ad(changed)
    data.X.data *= 0.5
    data.write_h5ad(changed)
    win._on_run()
    assert win.fs_key != key and win.fs is not fs
    cfg = win._config()
    cfg.seed += 1
    assert feature_cache_key(win.paths, cfg) != win.fs_key

    win._goto_section(1)
    win.propagate.setChecked(False)
    win.d_tx.setValue(70)
    win.apply_btn.click()
    assert win.flags == [True, True]
    assert win.metrics_plot._data is None
    win.cmp_combo.setCurrentIndex(1)
    win.disp_combo.setCurrentIndex(CHECKER)
    win.tabs.setCurrentIndex(0)
    win.review_button.click()
    assert win.tabs.currentIndex() == 2 and win.disp_combo.currentIndex() == OVERLAY
    for moving, fixed in ((1, 0), (2, 1), (1, 0)):
        assert (win._current(), win._partner(win._current())) == (moving, fixed)
        assert f"当前修正 #{moving}（绿）" in win.pair_context.text()
        assert f"对比 #{fixed}（品红）" in win.pair_context.text()
        assert f"#{moving} ↔ #{fixed}" in win.section_details.text()
        assert "Dice" in win.pair_note.text()
        assert f"{fixed} ↔ {moving}" in win.pair_note.text()
        win.review_next.click()
    win.tabs.setCurrentIndex(5)
    assert win.metrics_plot._data[0] == win.metrics


def test_reference_path_and_undo_through_gui(tmp_path, monkeypatch, gui_window):
    from stackreg.gui.app import W
    from stackreg.project import load_project, save_project

    win = gui_window
    src = tmp_path / "inputs"
    src.mkdir()
    write_stack(src, [(0, (80, 70), False), (6, (82, 70), False), (12, (84, 70), False)])
    win.in_edit.setText(str(src))
    win._scan_input()
    win.ref_combo.setCurrentIndex(2)  # 1.sec1.h5ad
    ref = src / "1.sec1.h5ad"
    (src / "0.sec0.h5ad").rename(src / "3.sec0.h5ad")
    monkeypatch.setattr(win, "_start", lambda job, done: done(job(lambda *_: None)))
    win.run_btn.click()
    res = win.result
    assert res.reference == 0 and res.images[res.reference].path == ref
    saved = save_project(tmp_path / "saved", res)

    before = [a.A.copy() for a in res.alignments]
    win._goto_section(1)
    win.propagate.setChecked(True)
    win.d_tx.setValue(5)
    win.apply_btn.click()
    assert "2 张" in win.undo_btn.text() and win.undo_btn.isEnabled()
    moved = [a.A.copy() for a in res.alignments]
    win.propagate.setChecked(False)
    win.tabs.setCurrentIndex(3)
    panel = win.landmarks
    panel.sec_spin.setValue(2)
    panel.propagate.setChecked(False)
    for x in (60, 90):
        panel.v_fixed.clicked.emit(x + 9, 60)
        panel.v_moving.clicked.emit(x, 60)
    panel.apply_btn.click()
    assert not np.allclose(res.alignments[2].A, moved[2])
    win._goto_section(0)
    assert "1 张" in win.undo_btn.text()
    win.undo_btn.click()
    assert all(np.array_equal(a.A, m) for a, m in zip(res.alignments, moved))
    win.undo_btn.click()
    assert all(np.array_equal(a.A, m) for a, m in zip(res.alignments, before))
    assert not win.undo_btn.isEnabled()

    # Reload after a new slice sorts ahead of the saved manual reference.
    (src / "0.sec0.h5ad").write_bytes((src / "3.sec0.h5ad").read_bytes())
    loaded = load_project(saved)
    win._on_loaded(loaded, loaded.pair_metrics(), msg="test")
    assert win._config().reference == 1 and win.ref_combo.currentData() == str(ref)
    ref.rename(src / "away")
    warnings = []
    monkeypatch.setattr(W.QMessageBox, "warning", lambda _, title, msg: warnings.append(msg))
    monkeypatch.setattr(win, "_start", lambda *_: pytest.fail("missing reference dispatched"))
    win._scan_input()
    win.run_btn.click()
    assert ref.name in warnings[-1] and win.ref_combo.currentData() == str(ref)
    (src / "away").rename(ref)
    win._scan_input()
    assert win._config().reference == 1
    win.ref_combo.setCurrentIndex(0)
    win._scan_input()
    assert win._config().reference is None


def test_rerun_protects_unsaved_edits(tmp_path, gui_window, monkeypatch):
    from stackreg.gui.app import W
    from stackreg.project import load_project

    win = gui_window
    src = tmp_path / "source"
    src.mkdir()
    write_stack(src, [(0, (80, 70), False), (6, (82, 70), False)])
    win.in_edit.setText(str(src))
    monkeypatch.setattr(win, "_start", lambda job, done: done(job(lambda *_: None)))
    win.run_btn.click()
    original = win.result
    win._goto_section(1)
    win.d_tx.setValue(3)
    win.apply_btn.click()
    adjusted = original.alignments[1].A.copy()

    calls = []
    monkeypatch.setattr(win, "_start", lambda *args: calls.append(args))
    box = W.QMessageBox
    replies = iter([box.Cancel, box.Save, box.Save, box.Discard, box.Save])
    monkeypatch.setattr(box, "question", lambda *_: next(replies))
    blocked_parent = tmp_path / "file"
    blocked_parent.touch()
    saved = tmp_path / "corrected.stackreg"
    filenames = iter(["", str(blocked_parent / "bad.stackreg"), str(saved)])
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *_: (next(filenames), ""))
    errors = []
    monkeypatch.setattr(box, "critical", lambda _, title, msg: errors.append(title))

    for _ in range(3):  # cancel rerun, cancel save dialog, save fails
        win.run_btn.click()
        assert not calls and win.dirty and win.result is original
        assert np.array_equal(win.result.alignments[1].A, adjusted)
    assert errors == ["工程保存失败"]
    win.run_btn.click()  # discard starts a job; keep the old edits until replacement succeeds
    assert len(calls) == 1 and win.dirty
    win.run_btn.click()  # save and run
    assert len(calls) == 2 and not win.dirty
    assert np.array_equal(load_project(saved).alignments[1].A, adjusted)
    win.run_btn.click()
    assert len(calls) == 3  # an already-saved edit needs no further prompt


def test_dataset_outputs_do_not_mix(tmp_path, gui_window, monkeypatch):
    from stackreg.gui.app import W
    from stackreg.project import load_project

    win = gui_window
    a, b = tmp_path / "A", tmp_path / "B"
    for folder in (a, b):
        folder.mkdir()
        write_stack(folder, [(0, (80, 70), False), (6, (82, 70), False)])
    out_a, out_b = tmp_path / "A_stackreg", tmp_path / "B_stackreg"
    win.h5ad_check.setChecked(False)
    win.report_check.setChecked(False)
    monkeypatch.setattr(win, "_start", lambda job, done: done(job(lambda *_: None)))
    monkeypatch.setattr("stackreg.gui.app.exec_", lambda _: 0)
    win.in_edit.setText(str(a))
    win.run_btn.click()
    assert Path(win.out_edit.text()) == out_a
    win._goto_section(1)
    win.d_tx.setValue(2)
    win.apply_btn.click()
    assert win.dirty
    win.in_edit.setText(str(b))
    win.in_edit.editingFinished.emit()
    assert Path(win.out_edit.text()) == out_b

    prompts = []
    def reply(_, title, message, *buttons):
        prompts.append(message)
        return answer
    monkeypatch.setattr(W.QMessageBox, "question", reply)
    answer = W.QMessageBox.Cancel
    win.export_btn.click()  # still displaying the result from A
    assert str(out_a) in prompts[-1] and not out_a.exists() and not out_b.exists()
    answer = W.QMessageBox.Yes
    win.export_btn.click()
    assert not win.dirty and not win._has_user_edits
    original = (out_a / "project.stackreg").read_bytes()
    assert not out_b.exists()

    win.run_btn.click()
    win.export_btn.click()
    assert load_project(out_b / "project.stackreg").images[0].path.parent == b
    win.out_edit.setText(str(out_a))  # user explicitly picks an occupied output
    win.in_edit.setText(str(a))
    win._scan_input()
    win.in_edit.setText(str(b))
    win._scan_input()
    assert Path(win.out_edit.text()) == out_a
    fresh = out_a / "B_run_001"
    answer = W.QMessageBox.Cancel
    win.export_btn.click()
    assert not fresh.exists() and str(fresh) in prompts[-1]
    answer = W.QMessageBox.Yes
    win.export_btn.click()
    assert load_project(fresh / "project.stackreg").images[0].path.parent == b
    assert (out_a / "project.stackreg").read_bytes() == original
    win.out_edit.clear()
    win.out_edit.editingFinished.emit()
    assert Path(win.out_edit.text()) == out_b


def test_output_reservation_and_legacy_preferences(tmp_path):
    from stackreg.gui.output import available_output, migrate_output, reserve_output

    src = tmp_path / "A"
    src.mkdir()
    target = tmp_path / "A_stackreg"
    assert migrate_output(str(target), str(tmp_path / "B")) == ""
    assert migrate_output(str(tmp_path / "chosen"), str(src)) == str(tmp_path / "chosen")
    with reserve_output(target):
        with pytest.raises(FileExistsError):
            with reserve_output(target):
                pytest.fail("claimed an active export")
        (target / "project.stackreg").touch()
    with pytest.raises(FileExistsError):
        with reserve_output(target):
            pytest.fail("reused a populated export")
    (target / "A_run_001").mkdir()
    assert available_output(target, "A") == target / "A_run_002"

def test_inspect_layout_at_laptop_width(gui_window, qt_app):
    from stackreg.gui.app import QtCore

    win = gui_window
    win.resize(1850, 900)
    win.show()
    win.tabs.setCurrentIndex(2)
    qt_app.processEvents()
    assert win.table.isVisible() and win.sidebar.isVisible()
    win.resize(1366, 768)
    qt_app.processEvents()
    assert win.size() == QtCore.QSize(1366, 768)
    assert not win.sidebar.isVisible() and not win.table.isVisible()
    wide_image = win.pair_before.width()
    win.list_button.click()
    qt_app.processEvents()
    assert win.table.isVisible() and win.table.columnCount() == 3
    assert win.pair_before.width() < wide_image
    for widget in (win.table, win.pair_before, win.pair_after, win.apply_btn):
        corner = widget.mapTo(win, widget.rect().bottomRight())
        assert win.rect().contains(corner)
        assert win.childAt(corner) is not None
    win.sidebar_button.click()
    qt_app.processEvents()
    assert win.sidebar.isVisible() and win.width() == 1366
    win.tabs.setCurrentIndex(0)
    qt_app.processEvents()
    def bounds(widget):
        return QtCore.QRect(widget.mapTo(win, QtCore.QPoint()), widget.size())
    sidebar = bounds(win.sidebar)
    for widget in (win.display_bar, win.tabs.tabBar(), win.ov_view):
        assert bounds(widget).left() > sidebar.right()
    reduced = win.ov_view.width()
    win.sidebar_button.click()
    qt_app.processEvents()
    assert win.ov_view.width() > reduced and bounds(win.ov_view).left() < sidebar.right()
    win.tabs.setCurrentIndex(2)
    win.list_button.click()
    win.resize(1850, 900)
    qt_app.processEvents()
    assert win.table.isVisible() and win.sidebar.isVisible()
    assert win.splitter.widget(0) is win.sidebar


def test_color_mode_roundtrip_and_sidebar_log(tmp_path, gui_window, qt_app, monkeypatch):
    from stackreg.gui.app import W

    win = gui_window
    win.resize(1366, 768)
    win.show()
    qt_app.processEvents()
    assert not win.ion_controls.isVisible()
    win.sidebar_button.click()
    assert win.in_edit.isVisible() and win.mode_combo.isVisible() and win.ref_combo.isVisible()
    assert not win.nr_iters.isVisible() and not win.out_edit.isVisible()
    controls = {b.text(): b for b in win.settings_panel.findChildren(W.QToolButton, "settingsFold")}
    controls["非刚性微调"].click()
    win.nr_iters.setValue(60)
    controls["非刚性微调"].click()
    assert win._config().nonrigid_iters == 60
    win._on_progress(0.5, "读取第二张切片")
    assert win.log_summary.text() == "读取第二张切片" and not win.log.isVisible()
    win.log_button.click()
    assert win.log.isVisible() and "读取第二张切片" in win.log.toPlainText()
    win.log_button.click()

    src = tmp_path / "input"
    src.mkdir()
    write_stack(src, [(0, (80, 70), False), (8, (82, 70), False)])
    win.in_edit.setText(str(src))
    monkeypatch.setattr(win, "_start", lambda job, done: done(job(lambda *_: None)))
    win.run_btn.click()
    win.src_combo.setCurrentIndex(1)
    assert win.ion_edit.isVisible() and win.range_label.isVisible()
    win._apply_ion("g7")
    win.cmap_combo.setCurrentText("viridis")
    scale = win.range_label.text()
    win.ion_edit.setText("unfinished search")
    win.src_combo.setCurrentIndex(0)
    assert win.R.mode == "pca" and not win.ion_edit.isVisible()
    win.src_combo.setCurrentIndex(1)
    assert win.R.ion_name == win.ion_edit.text() == "g7"
    assert win.R.cmap == "viridis" and win.range_label.text() == scale
    win.sidebar_button.click()
    monkeypatch.setattr(W.QMessageBox, "critical", lambda *_: None)
    win._on_failed("Traceback\n读取失败")
    assert win.sidebar.isVisible() and win.log.isVisible()
    assert win.log_summary.text() == "读取失败"
    win.ions.close()
