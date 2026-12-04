# Kẹp activation làm DINOv3 ConvNeXt-T tốt hơn (ghi chép 2026-12-04)

## Tóm tắt một dòng

Bản INT8 chính xác hơn bản FP16 (82.0% so với 81.4% trên CIFAR-100; **trên Tiny ImageNet thì không**, xem dưới). Lý do không phải INT8 tốt hơn: bước calibrate INT8 **tình cờ kẹp vài kênh activation khổng lồ** của DINOv3, và chính việc kẹp đó giúp head.

## Giải thích từ đầu

**INT8 làm gì.** Trước mỗi MatMul INT8, tensor đầu vào được ép vào 255 mức (−127..127):

- `scale` = độ rộng một bước, `amax = 127 × scale` = giá trị lớn nhất biểu diễn được.
- Giá trị nào vượt `amax` thì bị **kẹp** (saturate) về `amax`. Không xoá kênh hay trọng số nào, chỉ chặn trần.
- `amax` được chọn = percentile 99.99 của |x| trên 256 ảnh COCO, nên khoảng 0.01% giá trị bị kẹp.
- TensorRT chỉ nhận INT8 **đối xứng, zero-point = 0**, nên luôn là ±amax. Mỗi Q có scale riêng: 41 scale, không phải một scale chung.
- Scale và ngưỡng kẹp là **một núm duy nhất**. Scale thô hơn thì amax lớn hơn, kẹp ít hơn nhưng làm tròn thô hơn, và ngược lại.

**Massive activations.** Các mạng kiểu DINO có vài kênh cố định mang giá trị gấp 100–500 lần bình thường. Mạng dùng chúng như "hằng số nội bộ" (chỗ xả attention, mốc chuẩn hoá), chứ không phải để mô tả ảnh. Chúng to nên lấn át embedding. Kẹp chúng lại thì phần thông tin về ảnh chiếm tỉ trọng lớn hơn, và head (một MLP nhỏ) tách lớp dễ hơn.

## Kết quả (CIFAR-100, head MLP, cùng 3 seed và cùng cách chia train/val)

| Backbone | seed 1 | seed 2 | seed 3 | Trung bình | cos embedding so với INT8 99.99 |
|---|---|---|---|---|---|
| FP16, không kẹp | 81.44 | 81.51 | 81.34 | 81.43% | |
| FP16 + Clip 99.999 | 81.50 | 81.63 | 81.55 | 81.56% | 0.971 |
| **FP16 + Clip 99.99** | 81.74 | 81.88 | 81.97 | **81.86%** | 0.983 |
| FP16 + Clip 99.9 | 81.55 | 81.91 | 81.80 | 81.75% | 0.956 |
| **INT8 99.99** (bản ship) | 81.91 | 82.04 | 81.97 | **81.97%** | 1 |
| INT8 99 | 75.08 | 74.99 | 75.11 | 75.06% | 0.48 |
| INT8, scale làm tròn 2^n | 81.43 | 81.46 | 81.58 | 81.49% | 0.980 |

"FP16 + Clip" = mạng FP16, **không lượng tử gì**, chỉ thêm `Clip(−amax, amax)` đúng 40 chỗ bản INT8 có Q/DQ.

Đọc bảng:

1. **Kẹp là nguyên nhân chính.** Chỉ thêm Clip đã được +0.43 điểm, khoảng 80% mức chênh INT8 so với FP16. Mức này gấp khoảng 4 lần độ dao động giữa các seed (±0.1). Phần còn lại (+0.11) cỡ nhiễu seed.
2. **Có đỉnh ở 99.99.** Kẹp ít (99.999) gần như không tác dụng. Kẹp nhiều hơn (99.9) bắt đầu giảm. Kẹp 1% (99) mất 7 điểm vì cắt cả tín hiệu thật.
3. Embedding lệch khỏi model gốc (cos 0.99) nhưng vẫn mang tri thức DINOv3. Lệch theo hướng có lợi.

Độ dao động seed: cùng backbone, khác seed head chỉ lệch khoảng ±0.1. Ở CIFAR-10 (1 lần chạy) INT8 cũng hơn FP16 khoảng 0.5.

## Phân phối activation (bước thống kê, 256 ảnh calibrate)

Hai loại chỗ kẹp hành xử khác hẳn nhau:

- **Sau LayerNorm (vào fc1, amax 12–33): phần bị kẹp dồn vào 1–10 kênh cố định, lặp lại qua nhiều block.**
  - Kênh **334** chiếm 90% phần bị kẹp ở S3.0–S3.2.
  - Kênh **100** như vậy ở S3.4–S3.6, kênh **230** ở S3.7–S3.8.
  - Đây đúng là hình mẫu massive activation.
- **Sau GELU (vào fc2, amax khoảng 2–5): phần bị kẹp rải trên hàng trăm kênh.** Đây chỉ là cắt đuôi bình thường. Giả thuyết: phần có lợi đến từ fc1, còn kẹp ở fc2 trung tính hoặc có hại (chưa kiểm).
- **Tâm phân phối:**
  - Sau LN: trung bình ≈ 0 và gần đối xứng, nên ±amax hợp lý.
  - Sau GELU: lệch một phía, giá trị âm chỉ xuống khoảng −0.17. Với INT8 đối xứng, nửa âm chỉ dùng khoảng 8/127 mức, mất gần 1 bit độ phân giải. Đây là chuyện độ chính xác INT8, không phải chuyện kẹp. Cách sửa có thể: dịch GELU +0.17 rồi gộp phần dịch vào bias fc2.

Scale 2^n: amax ở fc1 đổi nhiều khi làm tròn (ví dụ 23.5 → 31.8, 19.1 → 15.9), nên mỗi layer kẹp ít đi hoặc nhiều hơn tuỳ chỗ. Scale nào trùng 1/4, 1/8 là do amax LN gom quanh 12–33, không phải quy luật.

## Bảng scale / amax (INT8 99.99, file `weight/backbone/dinov3-convnext-tiny-qdq-int8.onnx`)

Zero-point: tất cả là 0 (int8). Scale trọng số: theo từng kênh ra (fc1 khoảng 0.0005; fc2 và downsample lớn hơn, chưa kiểm phần nào do `unsubnormal` nhân 2^n). C = số kênh đầu vào. Ba cột cuối: % giá trị bị kẹp, số kênh chứa 90% phần bị kẹp, các kênh bị kẹp nhiều nhất.

| # | Vị trí | C | scale | amax | scale 2^n | amax 2^n | % kẹp | kênh chứa 90% | kênh kẹp nhiều nhất |
|---|---|---|---|---|---|---|---|---|---|
| 0 | stem | 48 | 0.02079 | 2.64 | 1/64 | 1.98 | 0.0000 | 0 | - |
| 1 | S1.0 fc1 (sau LN) | 96 | 0.2496 | 31.7 | 1/4 | 31.8 | 0.0085 | 5 | 9,92,38 |
| 2 | S1.0 fc2 (sau GELU) | 384 | 0.06134 | 7.79 | 1/16 | 7.94 | 0.0111 | 19 | 338,178,278 |
| 3 | S1.1 fc1 (sau LN) | 96 | 0.1972 | 25.1 | 1/4 | 31.8 | 0.0091 | 5 | 86,62,93 |
| 4 | S1.1 fc2 (sau GELU) | 384 | 0.02283 | 2.9 | 1/32 | 3.97 | 0.0096 | 57 | 2,311,22 |
| 5 | S1.2 fc1 (sau LN) | 96 | 0.2112 | 26.8 | 1/4 | 31.8 | 0.0105 | 2 | 80,41,44 |
| 6 | S1.2 fc2 (sau GELU) | 384 | 0.0263 | 3.34 | 1/32 | 3.97 | 0.0106 | 5 | 87,177,322 |
| 7 | downsample 2 | 384 | 0.001732 | 0.22 | 1/512 | 0.248 | 0.0098 | 15 | 282,378,90 |
| 8 | S2.0 fc1 (sau LN) | 192 | 0.1084 | 13.8 | 1/8 | 15.9 | 0.0148 | 8 | 70,29,26 |
| 9 | S2.0 fc2 (sau GELU) | 768 | 0.0152 | 1.93 | 1/64 | 1.98 | 0.0090 | 72 | 218,663,414 |
| 10 | S2.1 fc1 (sau LN) | 192 | 0.09567 | 12.2 | 1/8 | 15.9 | 0.0142 | 48 | 189,61,24 |
| 11 | S2.1 fc2 (sau GELU) | 768 | 0.01559 | 1.98 | 1/64 | 1.98 | 0.0102 | 264 | 394,355,578 |
| 12 | S2.2 fc1 (sau LN) | 192 | 0.1506 | 19.1 | 1/8 | 15.9 | 0.0095 | 10 | 59,100,117 |
| 13 | S2.2 fc2 (sau GELU) | 768 | 0.01835 | 2.33 | 1/64 | 1.98 | 0.0111 | 237 | 431,452,69 |
| 14 | downsample 3 | 768 | 0.001339 | 0.17 | 1/1024 | 0.124 | 0.0117 | 34 | 365,749,557 |
| 15 | S3.0 fc1 (sau LN) | 384 | 0.185 | 23.5 | 1/4 | 31.8 | 0.0080 | 1 | 334,89,67 |
| 16 | S3.0 fc2 (sau GELU) | 1536 | 0.01866 | 2.37 | 1/64 | 1.98 | 0.0115 | 194 | 711,1115,182 |
| 17 | S3.1 fc1 (sau LN) | 384 | 0.1599 | 20.3 | 1/8 | 15.9 | 0.0091 | 1 | 334,0,1 |
| 18 | S3.1 fc2 (sau GELU) | 1536 | 0.0178 | 2.26 | 1/64 | 1.98 | 0.0088 | 250 | 77,1280,873 |
| 19 | S3.2 fc1 (sau LN) | 384 | 0.2176 | 27.6 | 1/4 | 31.8 | 0.0096 | 1 | 334,0,1 |
| 20 | S3.2 fc2 (sau GELU) | 1536 | 0.0211 | 2.68 | 1/64 | 1.98 | 0.0087 | 358 | 57,1261,519 |
| 21 | S3.3 fc1 (sau LN) | 384 | 0.09567 | 12.2 | 1/8 | 15.9 | 0.0130 | 6 | 22,47,228 |
| 22 | S3.3 fc2 (sau GELU) | 1536 | 0.02047 | 2.6 | 1/64 | 1.98 | 0.0113 | 181 | 359,336,871 |
| 23 | S3.4 fc1 (sau LN) | 384 | 0.2569 | 32.6 | 1/4 | 31.8 | 0.0110 | 1 | 100,113,28 |
| 24 | S3.4 fc2 (sau GELU) | 1536 | 0.01882 | 2.39 | 1/64 | 1.98 | 0.0099 | 444 | 1366,1010,911 |
| 25 | S3.5 fc1 (sau LN) | 384 | 0.1446 | 18.4 | 1/8 | 15.9 | 0.0068 | 2 | 100,67,272 |
| 26 | S3.5 fc2 (sau GELU) | 1536 | 0.02094 | 2.66 | 1/64 | 1.98 | 0.0082 | 176 | 773,270,594 |
| 27 | S3.6 fc1 (sau LN) | 384 | 0.2202 | 28 | 1/4 | 31.8 | 0.0061 | 1 | 100,217,56 |
| 28 | S3.6 fc2 (sau GELU) | 1536 | 0.02055 | 2.61 | 1/64 | 1.98 | 0.0085 | 474 | 923,1415,710 |
| 29 | S3.7 fc1 (sau LN) | 384 | 0.128 | 16.3 | 1/8 | 15.9 | 0.0095 | 9 | 230,10,124 |
| 30 | S3.7 fc2 (sau GELU) | 1536 | 0.02173 | 2.76 | 1/64 | 1.98 | 0.0098 | 482 | 241,616,18 |
| 31 | S3.8 fc1 (sau LN) | 384 | 0.1415 | 18 | 1/8 | 15.9 | 0.0102 | 8 | 230,10,22 |
| 32 | S3.8 fc2 (sau GELU) | 1536 | 0.02409 | 3.06 | 1/32 | 3.97 | 0.0095 | 498 | 1435,941,1467 |
| 33 | downsample 4 | 1536 | 0.001654 | 0.21 | 1/512 | 0.248 | 0.0087 | 392 | 322,1090,1474 |
| 34 | S4.0 fc1 (sau LN) | 768 | 0.1304 | 16.6 | 1/8 | 15.9 | 0.0136 | 5 | 532,386,18 |
| 35 | S4.0 fc2 (sau GELU) | 3072 | 0.02575 | 3.27 | 1/32 | 3.97 | 0.0109 | 607 | 255,700,65 |
| 36 | S4.1 fc1 (sau LN) | 768 | 0.1483 | 18.8 | 1/8 | 15.9 | 0.0268 | 2 | 287,353,272 |
| 37 | S4.1 fc2 (sau GELU) | 3072 | 0.02197 | 2.79 | 1/64 | 1.98 | 0.0104 | 901 | 276,981,1925 |
| 38 | S4.2 fc1 (sau LN) | 768 | 0.2588 | 32.9 | 1/4 | 31.8 | 0.0169 | 7 | 482,765,480 |
| 39 | S4.2 fc2 (sau GELU) | 3072 | 0.03732 | 4.74 | 1/32 | 3.97 | 0.0108 | 602 | 2758,664,1382 |
| 40 | embedding `feat` | 768 | 0.05884 | 7.47 | — | — | | | |

## Kẹp ở đâu mới có lợi: chỉ fc1 (sau LayerNorm)

FP16 chạy trong PyTorch, hook kẹp đầu vào MatMul ở ±amax của bản INT8. Không build engine, khoảng 2 phút mỗi biến thể (`experiments/clipping/clip_groups.py`).

| Kẹp ở | Số chỗ | seed 1 | seed 2 | seed 3 | Trung bình |
|---|---|---|---|---|---|
| không kẹp | 0 | 81.49 | 81.52 | 81.45 | 81.49% |
| tất cả | 40 | 81.79 | 81.95 | 81.96 | 81.90% |
| **fc1** (sau LayerNorm) | 18 | 81.89 | 81.88 | 81.97 | **81.91%** |
| fc2 (sau GELU) | 18 | 81.36 | 81.51 | 81.43 | 81.43% |
| stem + downsample | 4 | 81.41 | 81.48 | 81.41 | 81.43% |

- Hai dòng kiểm tra khớp engine: không kẹp 81.49 so với 81.43, tất cả 81.90 so với 81.86. Dò bằng PyTorch là đáng tin.
- **Toàn bộ phần lợi đến từ fc1.** Đó đúng là chỗ phần bị kẹp dồn vào vài kênh khổng lồ cố định (334, 100, 230...). Kẹp fc2 và stem/downsample (đuôi rải đều) không giúp gì.
- Giả thuyết "kẹp massive activations" giờ đã khá chắc.
- amax làm tròn xuống 2 chữ số có nghĩa (ví dụ 23.49 → 23, `experiments/clipping/clip_2digit.py`): tất cả 81.92% (81.80 / 82.04 / 81.93), chỉ fc1 81.94% (81.86 / 82.02 / 81.95). Không đổi gì: outlier bị bỏ vì amax nằm dưới chúng (chúng lớn gấp 100–500 lần), còn làm tròn chỉ dịch ngưỡng 1–8%.

## Train accuracy: kẹp không phải chống overfit

Train / val / test (%), cùng 3 seed (`experiments/clipping/clip_trainacc.py`):

| | seed 1 | seed 2 | seed 3 | Trung bình |
|---|---|---|---|---|
| FP16 train | 89.87 | 90.41 | 89.15 | 89.81 (loss 0.666) |
| FP16 + Clip fc1 train | 90.34 | 90.38 | 89.70 | 90.14 (loss 0.647) |
| FP16 val / test | 81.14 / 81.49 | 82.50 / 81.52 | 80.80 / 81.45 | 81.48 / 81.49 |
| FP16 + Clip fc1 val / test | 81.78 / 81.89 | 82.78 / 81.88 | 81.08 / 81.97 | 81.88 / 81.91 |

Train và test cùng tăng khoảng 0.35–0.4. Khoảng cách train − test giữ nguyên (8.3 và 8.2). Nếu kẹp là kiểu regularization thì train phải giảm hoặc khoảng cách phải hẹp lại. Ở đây không như vậy: embedding sau khi kẹp **dễ tách lớp hơn** (head fit tốt hơn trên cả train lẫn test). Train acc phụ thuộc số epoch early stop nên hơi nhiễu: seed 2 train ngang nhau, train loss nhỉnh hơn 0.004.

Engine (embedding cache, `experiments/clipping/trainacc_cached.py`):

| | seed 1 | seed 2 | seed 3 | Trung bình train | val | test | train − test |
|---|---|---|---|---|---|---|---|
| FP16 engine | 89.86 / 81.44 | 90.42 / 81.51 | 89.13 / 81.34 | 89.80 (loss 0.666) | 81.49 | 81.43 | 8.4 |
| Mixed INT8 engine | 90.21 / 81.91 | 89.39 / 82.04 | 89.96 / 81.97 | 89.85 (loss 0.662) | 81.97 | 81.97 | 7.9 |

(ô seed = train / test). INT8: train gần như bằng FP16, test +0.54, khoảng cách hẹp lại 0.5. Khác FP16 + Clip fc1 (train cũng tăng). Có thể nhiễu lượng tử thêm chút regularization trên phần lợi của kẹp. Train acc dao động ±0.6 theo epoch early stop, nên đây chỉ là gợi ý.

### Có phải 0.5 điểm là may mắn? (kiểm McNemar, `experiments/clipping/mcnemar.py`)

Cùng 10k ảnh test, cùng seed và cách chia. Đếm ảnh INT8 đúng mà FP16 sai, và ngược lại:

| seed | INT8 đúng / FP16 sai | FP16 đúng / INT8 sai | Chênh | p (McNemar) |
|---|---|---|---|---|
| 1 | 250 | 203 | +47 | 0.031 |
| 2 | 265 | 212 | +53 | 0.017 |
| 3 | 254 | 191 | +63 | 0.003 |

Seed nào cũng có p < 0.05. Ba seed dùng chung tập test nên không độc lập, đừng nhân p lại với nhau. Cộng thêm các bằng chứng khác:

- CIFAR-10 cũng +0.5.
- FP16 + Clip (không lượng tử) tái tạo được mức tăng.
- Mức tăng khu trú ở fc1, đúng chỗ có các kênh khổng lồ (fc2 và stem không có).

May mắn thuần tuý khó giải thích được cả ba điều đó. Rủi ro còn lại: hiệu ứng có thể riêng cho CIFAR (ảnh 32 → 224). Cần thử Tiny ImageNet.

### Linear probe lồi: loại may mắn của optimizer (`experiments/clipping/linear_probe.py`)

Logistic regression đa lớp trên embedding đã chuẩn hoá theo từng chiều. L-BFGS chạy tới hội tụ nên có nghiệm duy nhất: không seed, không early stop. L2 chọn theo val. Train / test (%) ở mỗi mức L2 (val chọn 1e-3 cho cả ba):

| L2 | FP16 | FP16 + Clip 99.99 | Mixed INT8 |
|---|---|---|---|
| 1e-4 | 98.23 / 79.20 | 98.54 / 79.62 | 98.70 / 79.84 |
| 3e-4 | 95.20 / 80.26 | 95.63 / 80.84 | 95.94 / 80.78 |
| **1e-3** | **90.70 / 81.28** | **91.24 / 81.44** | **91.55 / 81.63** |
| 3e-3 | 86.59 / 80.83 | 87.09 / 81.13 | 87.40 / 81.42 |

- Ở **mọi mức L2**, bản kẹp và bản INT8 có train cao hơn **và** test cao hơn FP16. Với cùng mức regularization, embedding đã kẹp vừa dễ fit hơn vừa khái quát tốt hơn. Đây là tính chất của biểu diễn, không phải tối ưu "rùa" hay fit train ít hơn.
- Mức chênh nhỏ hơn với head MLP: Clip +0.16, INT8 +0.35 (head MLP: +0.43 và +0.54). Một lý do: chuẩn hoá từng chiều đã làm nhỏ bớt các chiều trội ở embedding cuối.

## Tiny ImageNet: không có hiệu ứng

FP16 trong PyTorch, 200 lớp, ảnh 64 px, 3 seed (`experiments/clipping/clip_tiny.py`):

| Kẹp ở | seed 1 | seed 2 | seed 3 | Trung bình |
|---|---|---|---|---|
| không kẹp | 80.10 | 80.03 | 79.81 | 79.98% |
| fc1 | 80.16 | 80.04 | 79.80 | 80.00% |
| tất cả 40 | 79.99 | 79.75 | 79.88 | 79.87% |

**Mức +0.5 chỉ có trên CIFAR** (ảnh 32 px phóng lên 224), không có trên Tiny ImageNet. Kẹp cũng không làm hại.

Giả thuyết, chưa kiểm: ảnh CIFAR phóng 7 lần là ảnh rất mờ, khác xa ảnh pretrain. Trên những ảnh đó các kênh khổng lồ có thể phản ứng bất thường và kéo embedding đi, giống tình huống OOD mà ReAct xử lý. Ảnh 64 px (phóng 3.5 lần) gần với ảnh thật hơn, nên kẹp không còn gì để sửa.

Kết luận thực tế:

- INT8 / Clip **không làm mất accuracy** ở cả hai bộ dữ liệu.
- Nó chỉ **giúp** khi ảnh đầu vào lệch xa phân phối pretrain (ảnh nhỏ bị phóng to).
- Đây không phải cải thiện chung cho DINOv3.

## Scale lũy thừa 2: thua

INT8 với mỗi scale activation làm tròn về 2^n gần nhất được 81.49%, ngang FP16, mất hết +0.5 điểm. Làm tròn đổi amax 0.71–1.41 lần, lệch khỏi ngưỡng tốt nhất ở từng layer:

- Có chỗ kẹp ít đi, ví dụ S3.0 fc1 23.5 → 31.8: đúng chỗ kênh 334 không còn bị kẹp.
- Có chỗ kẹp nhiều hơn: stem 2.64 → 1.98 kẹp cả pixel ảnh vào, phần lớn fc2 2.3–2.7 → 1.98, downsample 3 0.17 → 0.124.

Vậy cái có lợi là **ngưỡng đúng ở từng layer**, không phải scale "đẹp". Muốn scale 2^n thì phải kẹp riêng bằng Clip rồi mới Q.

## Có mới không

Phần đã biết:

- Massive activations / kênh outlier: Sun và cộng sự 2024, Darcet và cộng sự 2023, Dettmers và cộng sự 2022.
- Kẹp activation để model tốt hơn: ReAct 2021, cho phát hiện dữ liệu lạ.

Phần có thể mới (chưa tra kỹ): calibrate INT8 vô tình kẹp các kênh massive trong backbone, làm **linear/MLP probe** trên DINOv3 ConvNeXt tốt hơn bản FP16. Ngưỡng có đỉnh hẹp quanh percentile 99.99.

Paper (link ghi theo trí nhớ, chưa mở kiểm):

- Massive Activations in Large Language Models (Sun, Chen, Kolter, Liu 2024): https://arxiv.org/abs/2402.17762
- Vision Transformers Need Registers (Darcet và cộng sự 2023): https://arxiv.org/abs/2309.16588
- ReAct: Out-of-distribution Detection With Rectified Activations (Sun, Guo, Li, NeurIPS 2021): https://arxiv.org/abs/2111.12797
- LLM.int8() (Dettmers và cộng sự 2022): https://arxiv.org/abs/2208.07339

## Việc tiếp theo

1. ~~INT8 scale 2^n~~: 81.49%, mất hết phần lợi (xem dưới).
2. ~~Chỉ fc1 hay chỉ fc2~~: fc1 mang toàn bộ phần lợi.
3. Tiếp theo: chỉ kẹp đúng vài kênh (334, 100, 230...), các kênh khác để nguyên.
4. ~~Tiny ImageNet~~: không có hiệu ứng, hiệu ứng riêng cho CIFAR.
5. GELU lệch tâm: dịch +0.17 trước Q để INT8 dùng đủ dải.

## Cách chạy lại

Trong `Classifier/`:

- Núm thí nghiệm trong `export.convnext(int8=, act_pct=, clip=, pow2=)`. Mặc định là bản ship: INT8, 99.99.
- Script ở `experiments/clipping/`, chạy `python experiments/clipping/<tên>.py` từ `Classifier/`; ONNX, engine và embedding tạm ghi vào `cache/`. Mỗi script tự export, build engine, kiểm cos với onnxruntime, embed CIFAR-100 rồi train 3 seed:
  - `int8_seeds_c100.py`
  - `pct99_c100.py`
  - `fp16clip_c100.py [percentile]`
  - `pow2_c100.py`
- Thống kê phân phối: `act_stats.py`.
- Log nằm cạnh script.
