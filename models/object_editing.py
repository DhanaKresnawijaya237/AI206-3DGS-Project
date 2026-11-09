"""Render-time translation of one actor, leaving checkpoint tensors untouched."""


def translate_actor_centers(centers, graph_ranges, target, offset):
    if target not in graph_ranges:
        return centers
    background_count = graph_ranges.get('background', (0, 0))[1]
    start, end = graph_ranges[target]
    start, end = start - background_count, end - background_count
    assert 0 <= start < end <= len(centers), 'Actor range does not match center tensors'
    result = centers.clone()
    result[start:end] += offset
    return result
