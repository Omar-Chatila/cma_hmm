import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from hmmcma import HMM, HMMStateAnnotator
from hmmcma.preprocessing import ColumnConfig


def input_points():
    times = pd.date_range('2026-01-01', periods=20, freq='5min')
    speed = np.r_[np.linspace(1, 2, 20), np.linspace(15, 20, 20)]
    return gpd.GeoDataFrame({
        'animal': ['slow'] * 20 + ['fast'] * 20,
        'timestamp': list(times) * 2,
        'speed': speed,
        'distance': speed * 300,
        'angular_diffusivity': np.tile(np.linspace(0, 1, 20), 2),
        'terrain': np.zeros(40),
    }, geometry=gpd.points_from_xy(np.arange(40) * 10, np.zeros(40)), crs=32632)


def annotator(**kwargs):
    return HMMStateAnnotator(ColumnConfig(id_cols='animal', feature_cols=(
        'angular_diffusivity', 'speed',
    )), num_states=2, random_seeds=(0,), **kwargs)


def test_legacy_tuple_and_states_for_animals_sharing_timestamps():
    points = input_points()
    original = points.copy(deep=True)
    output, trajectories, interval, mapping = annotator().annotate(points)
    pd.testing.assert_frame_equal(points, original)
    assert len(output) == len(points)
    assert output.crs == points.crs
    assert output.index.name == 'timestamp'
    assert set(output.loc[output.animal == 'slow', 'state']) == {0}
    assert set(output.loc[output.animal == 'fast', 'state']) == {1}
    assert {entry[3] for entry in trajectories['slow']} == {1}
    assert {entry[3] for entry in trajectories['fast']} == {2}
    assert interval == 5
    assert set(mapping['model_state_mapping'].values()) == {0, 1}
    assert set(mapping['state_names']) == {0, 1}
    assert isinstance(HMM(num_states=2), HMM)


def test_datetime_index_and_custom_geometry_preserve_row_alignment():
    points = input_points().sample(frac=1, random_state=1).set_index('timestamp').rename_geometry('location')
    model = annotator(scale=False)
    model.columns.geom_col = 'location'
    output, *_ = model.annotate(points)
    assert output.index.equals(points.index)
    assert output.geometry.name == 'location'
    assert output.animal.tolist() == points.animal.tolist()
    assert set(output.state) == {0, 1}


def test_gap_singleton_stays_unmodelled_without_cross_animal_fill():
    points = input_points()
    points.loc[0, 'timestamp'] = pd.Timestamp('2025-01-01')
    output, trajectories, *_ = annotator().annotate(points)
    assert output.iloc[0].state == -1
    assert len(trajectories['slow']) == 19
    assert (output.iloc[1:].state >= 0).all()


def test_missing_features_report_clear_error():
    with pytest.raises(ValueError, match='Missing input columns: angular_diffusivity'):
        annotator().annotate(input_points().drop(columns='angular_diffusivity'))


def test_no_valid_sequences_report_clear_error():
    with pytest.raises(ValueError, match='No valid trajectory sequences'):
        annotator().annotate(input_points().iloc[:1])


def test_legacy_rejects_terrain_and_redundant_builtin_features():
    with pytest.raises(ValueError, match='Terrain'):
        HMMStateAnnotator(ColumnConfig(feature_cols=('terrain',)))
    with pytest.raises(ValueError, match='Redundant'):
        HMMStateAnnotator(ColumnConfig(feature_cols=('distance', 'speed')))
