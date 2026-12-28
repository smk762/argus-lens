"""Tests for argus_lens.engine module."""

from argus_lens.engine import _source_name


def test_source_name_fragment_stripped():
    """_source_name strips URL fragments when extracting the filename
    (audit pack-argus-lens-fc4cfefff7)."""
    assert _source_name("https://example.com/image.png#section") == "image.png"


def test_source_name_query_with_slash():
    """_source_name handles query params containing '/' without splitting on them
    (audit pack-argus-lens-fc4cfefff7)."""
    assert _source_name("https://example.com/image.png?format=image/webp") == "image.png"


def test_source_name_bare_url_returns_image():
    """_source_name returns 'image' for bare origin URLs with no path
    (audit pack-argus-lens-fc4cfefff7)."""
    assert _source_name("https://example.com") == "image"
