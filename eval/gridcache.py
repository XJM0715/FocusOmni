"""Bounded on-disk grid cache shared by the TIP evaluation scripts.

A grid image is only needed while its video is being probed. Across a sweep of
1,000+ videos a persistent cache wastes gigabytes, so evaluation scripts call
trim_grid_cache() after every generate_grid() to keep at most `keep` images
(oldest first to be deleted). Consecutive questions on the same video still
hit the cache because the same image was just generated.

keep <= 0 disables the bound.
"""

import os


def trim_grid_cache(cache_dir, keep=128):
    """Delete the oldest `*.jpg` files beyond `keep`. Returns #deleted."""
    if keep <= 0:
        return 0
    try:
        names = [n for n in os.listdir(cache_dir) if n.endswith('.jpg')]
    except OSError:
        return 0
    if len(names) <= keep:
        return 0
    paths = []
    for n in names:
        p = os.path.join(cache_dir, n)
        try:
            paths.append((os.path.getmtime(p), p))
        except OSError:
            continue
    paths.sort()
    removed = 0
    for _, p in paths[:len(paths) - keep]:
        try:
            os.unlink(p)
            removed += 1
        except OSError:
            pass
    return removed
