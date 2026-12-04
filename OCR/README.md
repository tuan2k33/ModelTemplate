# OCR

Work in progress. So far: a page deskew benchmark and `dewarp/` (phone photo of a curved page to a flat A4, CPU, see [dewarp/README.md](dewarp/README.md)). Text detection and recognition are planned with PaddleOCR PP-OCRv6 (Apache-2.0).

## Deskew

`deskew.py` estimates the skew of a page (text lines against the horizontal, within +-15 deg) with two classical methods and benchmarks them on 100 SROIE test receipts rotated by known random angles:

| Method | Median error | p95 | Max | > 1 deg | CPU |
|---|---|---|---|---|---|
| Fourier (strongest ray of the log spectrum) | 0.03 deg | 0.16 deg | 3.6 deg | 1% | 64 ms |
| Projection profile (spikiest row histogram of the ink) | 0.08 deg | 0.34 deg | 31 deg | 4% | 16 ms |

The SROIE scans themselves are nearly straight (median skew 0.1 deg, max 3 deg). Neither method tells a page upside down or turned by 90 deg, and neither fixes curved or perspective-distorted photos.
