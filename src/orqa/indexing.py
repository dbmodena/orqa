from conf import OrQAConfig

from .blend_index import build_blend_index


def create_blend_index(cfg: OrQAConfig) -> dict:
    """The `index` step: build the index BLEND's join search runs on, BLEND's
    own cell index (``orqa.blend_index``) or the column value index
    (``orqa.value_index``, ``blend.index_format: value``)."""
    if cfg.blend_opts is not None and cfg.blend_opts.index_format == "value":
        from .value_index import build_value_index

        print(" INDEXING TABLES: COLUMN VALUE INDEX ".center(100, "="))
        manifest = build_value_index(cfg)
    else:
        print(" INDEXING TABLES WITH BLEND ".center(100, "="))
        manifest = build_blend_index(cfg)
    print(" INDEXING COMPLETED ".center(100, "="))
    return manifest
