"""Build the K-means clustering pipeline."""

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.config import SEED
from hotel_booking.clustering.preprocessing.data_loader import build_preprocessor


def build_kmeans(n_clusters, feature_groups):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_groups)),
            ("kmeans", KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)),
        ]
    )
