"""Use Python's zstd implementation when available, or the declared backport."""

try:
    from compression.zstd import compress, decompress
except ImportError:
    import zstandard

    def compress(data):
        return zstandard.ZstdCompressor().compress(data)

    def decompress(data):
        return zstandard.ZstdDecompressor().decompress(data)


__all__ = ["compress", "decompress"]
