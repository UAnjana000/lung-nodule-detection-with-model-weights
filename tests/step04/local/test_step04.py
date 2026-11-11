"""Step 04 gate (local): the clustering, mask and label rules, on synthetic annotations.

The remote gate checks real data against LUNA16. This file checks the *rules* in
`lungscope.data.lidc` -- the part that can be wrong in a way real data hides, because a mask
that is one slice off still matches most LUNA16 centres.

Standard library plus numpy: no pylidc database, no DICOM, no network. That is what makes it
runnable on the workstation while the instance stays paused.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from lungscope.data.lidc import (
    Annotation,
    Contour,
    NoduleCluster,
    SliceGrid,
    bounding_box,
    cluster_nodules,
    consensus_mask,
    parse_coords,
    reader_mask,
    resolve_labels,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SHAPE = (20, 64, 64)

#: A grid whose slice 0 is at z=0 and whose slices are 2.5 mm apart. The absolute numbers are
#: arbitrary; what matters is that a contour's z position and this grid agree.
GRID = SliceGrid(origin_z=0.0, spacing_z=2.5, n_slices=SHAPE[0])


def _square_contour(z: int, row: float, col: float, half: float = 5.0) -> Contour:
    """A closed axis-aligned square centred on (row, col) on slice ``z``."""
    points = np.array(
        [
            [row - half, col - half],
            [row - half, col + half],
            [row + half, col + half],
            [row + half, col - half],
            [row - half, col - half],
        ],
        dtype=np.float64,
    )
    return Contour(z_mm=z * GRID.spacing_z + GRID.origin_z, points_rc=points)


def _annotation(annotation_id: int, contours: list[Contour], **ratings) -> Annotation:
    return Annotation(annotation_id=annotation_id, scan_id=1, contours=tuple(contours), **ratings)


def _row(scan_id: int = 1, patient_id: str = "LIDC-IDRI-0001", series_uid: str = "1.2.3"):
    return {"scan_id": scan_id, "patient_id": patient_id, "series_uid": series_uid}


# ------------------------------------------------------------------- rasterization


def test_reader_mask_fills_the_polygon():
    """The polygon is filled, not merely its outline."""
    annotation = _annotation(1, [_square_contour(z=5, row=30, col=30, half=5)])
    mask = reader_mask(annotation, SHAPE, GRID)
    assert mask.sum() > 0, "nothing was filled"
    # A half-width-5 square is near 100 px; the rasteriser is inclusive at the edges, so allow
    # a band rather than pinning an exact count.
    assert 60 <= int(mask.sum()) <= 200, f"implausible filled area: {int(mask.sum())}"
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}


def test_reader_mask_lands_on_one_slice():
    """A contour at slice 5's z must not touch any other slice."""
    annotation = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    mask = reader_mask(annotation, SHAPE, GRID)
    occupied = np.nonzero(mask.any(axis=(1, 2)))[0]
    assert occupied.tolist() == [5], f"mask spans slices {occupied.tolist()}"


def test_rows_and_columns_are_not_transposed():
    """An off-centre contour must stay off-centre in the same direction.

    This is what catches (row, col) being swapped: a transposed mask keeps the right area and
    slice, so only an asymmetric case reveals it.
    """
    annotation = _annotation(1, [_square_contour(z=3, row=10, col=50)])
    mask = reader_mask(annotation, SHAPE, GRID)
    _, y, x = np.nonzero(mask)
    assert y.mean() == pytest.approx(10, abs=1.5), f"row centre {y.mean():.2f}, expected ~10"
    assert x.mean() == pytest.approx(50, abs=1.5), f"col centre {x.mean():.2f}, expected ~50"


def test_contour_outside_the_volume_raises():
    """Refusing beats clipping into a plausible-looking wrong slice."""
    annotation = _annotation(1, [_square_contour(z=99, row=30, col=30)])
    with pytest.raises(ValueError, match="outside the volume"):
        reader_mask(annotation, SHAPE, GRID)


def test_contour_off_the_slice_grid_raises():
    """A z that does not sit on a slice plane means the annotation and volume disagree.

    Checked per scan, because nearest-plane snapping is always within half a spacing -- asking a
    single contour "are you close to a plane?" can never fail. Asking whether the whole set of
    positions lands on planes can.
    """
    contour = Contour(z_mm=5 * GRID.spacing_z + 1.2, points_rc=np.array([[1.0, 1.0]]))
    annotation = _annotation(1, [contour])
    with pytest.raises(ValueError, match="disagree"):
        cluster_nodules(_row(), [annotation], shape_zyx=SHAPE, grid=GRID)


def test_positions_on_the_grid_are_accepted():
    """The real data sits within 0.000 mm, so ordinary positions must not trip the check."""
    first = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    second = _annotation(2, [_square_contour(z=6, row=30, col=30)])
    # Only the absence of the geometry error matters here; slices 5 and 6 share no voxels,
    # so these are two clusters, which is correct and beside the point.
    clusters = cluster_nodules(_row(), [first, second], shape_zyx=SHAPE, grid=GRID)
    assert len(clusters) == 2


def test_reader_mask_requires_a_grid_when_no_index_is_stored():
    """Positions in mm cannot be resolved without the volume's geometry; refuse, do not guess."""
    annotation = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    with pytest.raises(ValueError, match="SliceGrid"):
        reader_mask(annotation, SHAPE, None)


def test_excluded_contours_are_ignored():
    """`inclusion = False` means the reader withdrew that slice's outline."""
    contour = _square_contour(z=5, row=30, col=30)
    annotation = _annotation(
        1, [Contour(z_mm=contour.z_mm, points_rc=contour.points_rc, inclusion=False)]
    )
    assert not reader_mask(annotation, SHAPE, GRID).any()


def test_slice_grid_maps_positions_to_indices():
    """The mapping the whole module depends on."""
    assert GRID.index_of(0.0) == 0
    assert GRID.index_of(25.0) == 10
    assert GRID.distance_mm(25.0) == pytest.approx(0.0)
    assert GRID.distance_mm(26.0) == pytest.approx(1.0)


# --------------------------------------------------------------------- clustering


def test_overlapping_annotations_become_one_cluster():
    """Two readers outlining the same voxels are one lesion."""
    first = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    second = _annotation(2, [_square_contour(z=5, row=31, col=30)])
    clusters = cluster_nodules(_row(), [first, second], shape_zyx=SHAPE, grid=GRID)
    assert len(clusters) == 1, f"expected 1 cluster, got {len(clusters)}"
    assert clusters[0].n_readers == 2


def test_disjoint_annotations_stay_separate():
    """Two readers marking different lesions must not be merged."""
    first = _annotation(1, [_square_contour(z=5, row=10, col=10)])
    second = _annotation(2, [_square_contour(z=5, row=50, col=50)])
    clusters = cluster_nodules(_row(), [first, second], shape_zyx=SHAPE, grid=GRID)
    assert len(clusters) == 2, f"expected 2 clusters, got {len(clusters)}"


def test_clustering_is_transitive():
    """A overlaps B and B overlaps C, so all three are one lesion even if A misses C."""
    a = _annotation(1, [_square_contour(z=5, row=20, col=20, half=4)])
    b = _annotation(2, [_square_contour(z=5, row=26, col=20, half=4)])
    c = _annotation(3, [_square_contour(z=5, row=32, col=20, half=4)])
    clusters = cluster_nodules(_row(), [a, b, c], shape_zyx=SHAPE, grid=GRID)
    # a and c are 12 px apart with half-width 4, so they do not touch; b bridges them.
    assert len(clusters) == 1, f"transitive overlap did not merge; got {len(clusters)}"
    assert clusters[0].n_readers == 3


def test_annotations_on_different_slices_do_not_merge():
    """No slice in common means no possible overlap."""
    first = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    second = _annotation(2, [_square_contour(z=9, row=30, col=30)])
    assert len(cluster_nodules(_row(), [first, second], shape_zyx=SHAPE, grid=GRID)) == 2


def test_cluster_uid_is_stable_and_traceable():
    """The uid names the series and the earliest annotation, so it is reproducible."""
    first = _annotation(7, [_square_contour(z=5, row=30, col=30)])
    second = _annotation(8, [_square_contour(z=5, row=31, col=30)])
    clusters = cluster_nodules(_row(series_uid="9.9.9"), [first, second], shape_zyx=SHAPE, grid=GRID)
    assert clusters[0].nodule_uid == "9.9.9_7"


def test_clusters_remember_the_grid():
    """A cluster without its grid cannot rasterize later; carrying it makes that impossible."""
    first = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    clusters = cluster_nodules(_row(), [first], shape_zyx=SHAPE, grid=GRID)
    assert clusters[0].grid is not None
    assert clusters[0].grid.spacing_z == pytest.approx(GRID.spacing_z)


# ---------------------------------------------------------------- consensus masks


def test_consensus_needs_half_the_readers():
    """level=0.5 with three readers needs two."""
    a = _annotation(1, [_square_contour(z=5, row=30, col=30, half=6)])
    b = _annotation(2, [_square_contour(z=5, row=30, col=30, half=6)])
    c = _annotation(3, [_square_contour(z=5, row=30, col=30, half=2)])
    cluster = NoduleCluster(
        scan_id=1, patient_id="p", series_uid="s", annotations=[a, b, c], grid=GRID
    )
    mask, bbox = consensus_mask(cluster, 0.5, shape_zyx=SHAPE)
    assert mask.any()
    # c's small square is inside a and b's, so the consensus equals a and b's outline.
    assert int(mask.sum()) >= int(reader_mask(a, SHAPE, GRID).sum()) - 4
    assert bbox[0].start == 5


def test_single_reader_consensus_is_that_reader():
    """With one reader, half of one reader is that reader."""
    a = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    cluster = NoduleCluster(scan_id=1, patient_id="p", series_uid="s", annotations=[a], grid=GRID)
    mask, _ = consensus_mask(cluster, 0.5, shape_zyx=SHAPE)
    assert np.array_equal(mask, reader_mask(a, SHAPE, GRID))


def test_full_agreement_level_requires_everyone():
    """level=1.0 must intersect: a slice only one reader drew is dropped."""
    a = _annotation(1, [_square_contour(z=5, row=30, col=30)])
    b = _annotation(
        2, [_square_contour(z=5, row=30, col=30), _square_contour(z=6, row=30, col=30)]
    )
    cluster = NoduleCluster(scan_id=1, patient_id="p", series_uid="s", annotations=[a, b], grid=GRID)
    mask, _ = consensus_mask(cluster, 1.0, shape_zyx=SHAPE)
    assert mask[5].any(), "slice 5 was drawn by both readers"
    assert not mask[6].any(), "slice 6 was drawn by one reader only, so level=1.0 excludes it"


def test_bounding_box_is_tight():
    """Slack in the bbox becomes padding in every crop, so it must hug the mask."""
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[7:10, 20:24, 30:33] = 1
    bbox = bounding_box(mask)
    assert [s.start for s in bbox] == [7, 20, 30]
    assert [s.stop for s in bbox] == [10, 24, 33]


def test_bounding_box_of_an_empty_mask_is_empty():
    bbox = bounding_box(np.zeros(SHAPE, dtype=np.uint8))
    assert all(s.start == s.stop for s in bbox)


# ------------------------------------------------------------------------- labels


def _cluster_from_pairs(pairs) -> NoduleCluster:
    """One reader per (texture, calcification) pair, so the two can vary independently."""
    annotations = []
    for index, (texture, calcification) in enumerate(pairs, start=1):
        annotations.append(
            _annotation(
                index,
                [_square_contour(z=5, row=30, col=30)],
                texture=texture,
                calcification=calcification,
            )
        )
    return NoduleCluster(
        scan_id=1, patient_id="p", series_uid="s", annotations=annotations, grid=GRID
    )


def test_solidity_thresholds():
    """The bands of ARCHITECTURE.md 5.3, including the gaps that must stay missing."""
    cases = {
        1.0: "ggo",
        1.5: "ggo",
        2.0: None,  # between GGO and part-solid: missing, not snapped
        3.0: "part_solid",
        4.0: None,  # between part-solid and solid: missing
        5.0: "solid",
    }
    for texture, expected in cases.items():
        labels = resolve_labels(_cluster_from_pairs([(texture, 6)]))
        assert labels["solidity"] == expected, f"texture {texture} -> {labels['solidity']}"


def test_solidity_uses_the_median_not_the_mean():
    """One reader calling 1 and two calling 5 gives a median of 5, so solid."""
    labels = resolve_labels(_cluster_from_pairs([(1, 6), (5, 6), (5, 6)]))
    assert labels["solidity"] == "solid", labels["solidity"]


def test_missing_texture_gives_a_missing_label():
    """A missing rating must not become a category -- that would be a fabricated negative."""
    labels = resolve_labels(_cluster_from_pairs([(None, 6)]))
    assert labels["solidity"] is None
    assert labels["median_texture"] is None


def test_calcification_uses_a_majority():
    """Rating 6 means absent; 1-5 mean a pattern is present."""
    assert resolve_labels(_cluster_from_pairs([(5, 1), (5, 6)]))["calcification"] is None  # tie
    assert resolve_labels(_cluster_from_pairs([(5, 1), (5, 1), (5, 6)]))["calcification"] is True
    assert resolve_labels(_cluster_from_pairs([(5, 6), (5, 6), (5, 1)]))["calcification"] is False


def test_calcification_missing_when_no_rating():
    labels = resolve_labels(_cluster_from_pairs([(5, None), (5, None)]))
    assert labels["calcification"] is None


def test_labels_keep_the_raw_ratings():
    """The gate compares labels against ratings; hiding the ratings would make that impossible."""
    labels = resolve_labels(_cluster_from_pairs([(3, 1), (4, 6)]))
    assert labels["textures"] == [3, 4]
    assert labels["calcifications"] == [1, 6]
    assert labels["n_readers"] == 2


# --------------------------------------------------------------------- XML plumbing


def test_parse_coords_swaps_to_row_col():
    """The database stores (x, y) = (col, row); arrays are (row, col).

    Pinned because the wrong reading is invisible: a transposed mask has the right area, the
    right slice and the right voxel count, and only an asymmetric case or the LUNA16 comparison
    reveals it. ``scripts/probe_coord_order.py`` measured the order, so this test guards the
    measurement rather than a convention.
    """
    points = parse_coords("50,10\n51,12")
    assert points.shape == (2, 2)
    assert points[0].tolist() == [10.0, 50.0], "first stored pair (50, 10) is (col=50, row=10)"


def test_parse_coords_tolerates_blank_lines():
    points = parse_coords("\n10,20\n\n30,40\n")
    assert points.shape == (2, 2)


def test_xml_edge_points_swap():
    """LIDC writes (xCoord, yCoord) = (col, row); arrays are (row, col)."""
    from lungscope.io.xml_io import edge_points_to_rc, rc_to_edge_points

    rc = np.array([[10.0, 50.0]])
    xy = rc_to_edge_points(rc)
    assert xy.tolist() == [[50.0, 10.0]], "rc_to_edge_points must put col first"
    assert edge_points_to_rc(xy).tolist() == [[10.0, 50.0]]


def test_xml_round_trip_preserves_geometry(tmp_path):
    """An augmented sample must be loadable by the same reader as the original."""
    from lungscope.io.xml_io import Roi, XmlNodule, read_lidc_xml, write_lidc_xml

    points = np.array([[10.0, 20.0], [12.0, 21.0], [11.0, 25.0]])
    nodule = XmlNodule(
        nodule_id=1,
        rois=[Roi(z_position=1550.5, points_rc=points)],
        ratings={"texture": 5, "calcification": 6, "subtlety": None},
    )
    path = write_lidc_xml(
        tmp_path / "annotation.xml",
        patient_id="LIDC-IDRI-0001",
        series_uid="1.2.3",
        nodules=[nodule],
    )
    parsed = read_lidc_xml(path)
    assert parsed.patient_id == "LIDC-IDRI-0001"
    assert parsed.series_uid == "1.2.3"
    assert parsed.n_nodules == 1
    restored = parsed.nodules[0]
    assert restored.ratings["texture"] == 5
    assert restored.ratings["calcification"] == 6
    assert restored.ratings["subtlety"] is None, "a missing rating must survive as missing"
    assert restored.rois[0].z_position == pytest.approx(1550.5)
    assert np.allclose(restored.rois[0].points_rc, points)


# -------------------------------------------------------------------- house rules


def test_lidc_module_does_not_call_pylidc_mask_helpers():
    """Reimplementing masks is documented in the module; calling the broken helpers undoes it."""
    source = (REPO_ROOT / "src" / "lungscope" / "data" / "lidc.py").read_text(encoding="utf-8")
    for banned in (".bbox(", ".boolean_mask(", ".contours_matrix("):
        assert banned not in source, f"lidc.py calls pylidc's numpy-2-broken helper {banned}"


def test_no_slice_index_is_read_from_the_contours_table():
    """The contours table has no index column; deriving one from a filename would be wrong.

    Pinned because the failure is silent: an index from the annotation's own file order still
    produces a mask, just on the wrong slice when the reader reordered or de-duplicated.
    """
    source = (REPO_ROOT / "src" / "lungscope" / "data" / "lidc.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and "image_k_position" in node.value
    ]
    assert not calls, "lidc.py still refers to image_k_position, which is not a table column"
