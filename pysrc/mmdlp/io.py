"""Deterministic file writing.

gzip stores a modification timestamp in its header, so writing the same dataframe twice
produces different bytes. Under git annex that registers as a new object on every rerun,
even when nothing about the data changed. Pinning the timestamp makes the bytes a function
of the data alone.

Note the gzip header also embeds the output filename, so a file written to a temporary path
and then moved will not match one written directly to its final path. Write to the final
path.
"""

# mtime 0 drops the timestamp. compresslevel is pinned so the bytes do not depend on a
# future change to the pandas or python default.
GZIP_COMPRESSION = {'method': 'gzip', 'mtime': 0, 'compresslevel': 9}


def to_csv(df, filename, **kwargs):
    """ df.to_csv, but deterministic when the target is gzipped.

    Safe to use for any target: plain csv paths are written unchanged.
    """
    if str(filename).endswith('.gz') and 'compression' not in kwargs:
        kwargs['compression'] = GZIP_COMPRESSION

    return df.to_csv(filename, **kwargs)
