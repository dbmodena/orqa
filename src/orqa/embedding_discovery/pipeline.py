"""
Semantic partner nomination: metadata embeddings + clustering.

Builds the neighbour index the semantic nominator queries
(``discovery.nominators.SemanticNominator``): one embedding document per
eligible table (``discovery.tables.eligible_tables``), cosine-KMeans clusters
with soft boundary overlap, and each table's cluster-mates ranked by cosine.
The discovery loop itself (gate, pair selector, checks) is shared by every
method: ``discovery.loop``.
"""

import logging

from conf import OrQAConfig

from ..agent.llm_client.EmbeddingClient import EmbeddingClient, solr_embedding_client
from ..discovery.tables import eligible_tables
from ..utils import dataset_id_to_resource_id
from .clustering import ClusterNeighborIndex, compute_cluster_projection, save_cluster_projection
from .embeddings import (
    EmbeddingCache,
    build_embedding_text,
    embedding_max_input_tokens,
    load_raw_normalized_metadata,
)

PRINT_PAD = 120


def discovery_embedding_client(cfg: OrQAConfig):
    """The client the metadata texts are embedded with:
    ``tasks.candidates_discovery.embedding_model`` by the Solr cores' rule
    (a local model on OrQA's embedding server, started if needed), else
    litellm.yaml's ``embedding_model``."""
    cd = cfg.candidates_discovery
    if not cd.embedding_model:
        return EmbeddingClient(
            cfg.llm_config_path / "litellm.yaml", batch_size=cd.embedding_batch_size
        )
    client = solr_embedding_client(
        cd.embedding_model, cd.embedding_url, cfg.llm_config_path,
        batch_size=cd.embedding_batch_size,
    )
    if cd.embedding_url is None and not cd.embedding_model.startswith(("cohere.", "ocid1.")):
        from solr.embedder import OllamaServer

        OllamaServer.from_env().ensure(cd.embedding_model)
    return client


def build_embedding_texts(cfg: OrQAConfig, max_tokens: int) -> dict[str, str]:
    """One embedding document per eligible table (``eligible_tables``: has
    metadata, has rows, at most ``limit_to_n_columns`` columns)."""
    raw_metadata = load_raw_normalized_metadata(cfg.normalized_metadata_filepath)
    return {
        dataset_id: build_embedding_text(
            raw_metadata[dataset_id_to_resource_id(dataset_id)],
            dataset_path=filepath,
            scan_opts=cfg.polars_opts.scan,
            max_tokens=max_tokens,
        )
        for dataset_id, filepath in eligible_tables(cfg).items()
    }


def build_neighbor_index(cfg: OrQAConfig) -> tuple[list[str], ClusterNeighborIndex]:
    """Embed every eligible table's metadata and cluster them. Returns the
    embedded ids and the index; also persists the cluster projection the
    query browser's Stats page draws."""
    cd = cfg.candidates_discovery

    print(" BUILDING METADATA EMBEDDINGS ".center(PRINT_PAD, "="))
    client = discovery_embedding_client(cfg)
    texts = build_embedding_texts(cfg, embedding_max_input_tokens(client.model))
    cache = EmbeddingCache(cd.embeddings_cache_path)
    ids, vectors = cache.get_or_compute(texts, client)

    print(" CLUSTERING DATASETS ".center(PRINT_PAD, "="))
    index = ClusterNeighborIndex(
        ids,
        vectors,
        target_cluster_size=cd.target_cluster_size,
        overlap_margin=cd.cluster_overlap_margin,
        max_cluster_size=cd.max_cluster_size,
        seed=cfg.seed,
    )
    if cd.clusters_path is not None:
        # Persisted purely for the query browser's Stats page (cluster
        # map), never read back by discovery, so a failure here must never
        # abort a discovery run.
        try:
            projection = compute_cluster_projection(
                ids,
                vectors,
                target_cluster_size=cd.target_cluster_size,
                overlap_margin=cd.cluster_overlap_margin,
                max_cluster_size=cd.max_cluster_size,
                seed=cfg.seed,
            )
            save_cluster_projection(cd.clusters_path, projection)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Could not persist cluster projection to %s: %s", cd.clusters_path, exc
            )
    print("=" * PRINT_PAD + "\n")
    return ids, index
