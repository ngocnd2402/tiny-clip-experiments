# Kết quả sơ bộ: nén CLIP ViT-B/32 bằng kỹ thuật TinyCLIP (29/11/2026)

**Đây là chạy trên tập con, một seed.** Chưa phải kết quả cuối của đồ án.

## Bảng chính (zero-shot với 1 template "a photo of a {}.", retrieval R@1, đơn vị %)

| Model | Tham số (M) | % so với CLIP | CIFAR-10 | CIFAR-100 | Flickr30k i2t | Flickr30k t2i | COCO i2t | COCO t2i |
|---|---|---|---|---|---|---|---|---|
| CLIP ViT-B/32 (OpenAI), teacher | 151,3 | 100 | 88,3 | 63,7 | 78,8 | 58,8 | 50,0 | 30,4 |
| **TinyCLIP (kế thừa + affinity)** | 84,2 | 56 | **54,9** | **22,9** | **31,7** | **22,4** | **16,4** | **10,3** |
| Plain loss (kế thừa + one-hot) | 84,2 | 56 | 49,4 | 17,8 | 21,3 | 15,7 | 9,8 | 7,8 |
| Random init + affinity | 84,2 | 56 | 29,9 | 8,4 | 2,9 | 1,7 | 1,1 | 0,9 |

## Bước trung gian (75%) và model cắt khi chưa train

| Model | Tham số (M) | CIFAR-10 | CIFAR-100 | Flickr30k i2t | Flickr30k t2i | COCO i2t | COCO t2i |
|---|---|---|---|---|---|---|---|
| TinyCLIP 75% | 115,4 | 65,7 | 29,8 | 47,9 | 36,1 | 25,2 | 16,5 |
| Plain loss 75% | 115,4 | 63,3 | 27,1 | 34,0 | 25,8 | 16,6 | 12,9 |
| Cắt 75%, chưa train | 115,4 | 9,8 | 1,4 | 0,1 | 0,3 | 0,0 | 0,1 |
| Cắt "50%", chưa train | 84,2 | 16,4 | 1,9 | 0,2 | 0,2 | 0,1 | 0,1 |

Phép kiểm tra riêng trên CIFAR-10 (model chưa train): chỉ cắt nhánh ảnh thì còn khoảng 10,5% (mức đoán mò).
Chỉ cắt nhánh chữ thì bản 40M còn 88,3% và bản 61M còn 80,6%.

## Tốc độ suy luận (mẫu/giây, RTX 2080 Ti, batch 256, fp16, trung vị 3 lần)

| Kiến trúc | Ảnh | Chữ |
|---|---|---|
| CLIP ViT-B/32 | 3027 | 3816 |
| 75% | 3810 | 4797 |
| "50%" | 5309 | 7096 |

Cả ba đo liên tiếp trên GPU 0, lúc đo có tiến trình khác giữ bộ nhớ nhưng mức sử dụng khi kiểm tra là 0%.
Chỉ dùng bảng này cho tốc độ. Số tốc độ trong `out/eval_*.json` đo ở các GPU và thời điểm khác nhau.

## Cấu hình

- Code gốc: microsoft/Cream, thư mục TinyCLIP, commit `4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9`, không sửa.
  Phần vá nằm trong `src/run_train.py` (tuỳ chọn bị thiếu, `len()` của loader, resume cuối epoch).
- Cắt thủ công: `TinyCLIP-ViT-61M-32-Text-29M` (75%) rồi `TinyCLIP-ViT-40M-32-Text-19M` ("50%").
- Dữ liệu: 50/576 file đầu của CC3M (`pixparse/cc3m-wds`), 252.250 mẫu mỗi epoch.
- 2 epoch mỗi bước (random init: 4 epoch ở cỡ 40M, bằng tổng số bước của hai model còn lại).
- Batch 256, 1 GPU, AdamW lr 1e-4, warmup 200 bước, gradient clip 5, seed 0.
- Affinity mimicking: temperature cố định (logit scale 50). Plain loss: temperature học được (cuối khoảng 15,7).

## Đối chiếu giả thuyết (slide 26): chỉ là dấu hiệu ban đầu

- **H1** (bản 50% "stays close" với CLIP): ở quy mô này **không đạt**. CIFAR-100 thấp hơn 40,8 điểm.
- **H2** (affinity tốt hơn plain loss): cả 6 số đều nghiêng về affinity.
- **H3** (kế thừa trọng số tốt hơn random init): cả 6 số đều nghiêng về kế thừa, chênh lớn.

## Giới hạn

- Khoảng 8,7% CC3M, một seed, chưa tính khoảng tin cậy.
- Không tinh chỉnh learning rate riêng. lr 1e-4 và 4 epoch nhiều khả năng quá ít cho random init
  (loss cuối vẫn 4,10), nên khoảng cách ở H3 không nên hiểu là giá trị khi train đủ.
- So sánh H2 khác nhau cả loss lẫn cách đặt temperature (cố định 50 và học được).
- Chưa đo ImageNet (chưa có quyền truy cập). CIFAR chỉ là 2 trong 27 dataset của paper CLIP.
- Slide ghi "one A100", thực tế dùng RTX 2080 Ti.
- Slide ghi giữ layer chữ cách đều. Code gốc chỉ cách đều khi cắt 12 xuống 6; qua hai bước 12 → 9 → 6
  thì giữ các layer đầu.

## Bổ sung (9/12/2026): quantization và hai ablation cùng quy mô bản thử

### Quantization int8 (chỉ lượng tử hoá trọng số)

Mô phỏng int8 đối xứng, một hệ số cho mỗi kênh đầu ra, áp dụng cho mọi tham số từ 2 chiều trở lên
(conv, linear, embedding, projection); norm, bias và temperature giữ ở dấu phẩy động.
Độ chính xác là của model int8, tốc độ chưa đo. Checkpoint TinyCLIP là `preview_p50`.

| Model | Dung lượng fp16 → int8 (MB) | CIFAR-10 | CIFAR-100 | Flickr30k t2i | COCO t2i |
|---|---|---|---|---|---|
| CLIP ViT-B/32 | 303 → 152 | 88,3 → 88,6 | 63,7 → 65,2 | 58,8 → 58,8 | 30,4 → 30,2 |
| TinyCLIP (bản thử) | 168 → 85 | 54,9 → 55,1 | 22,9 → 22,9 | 22,4 → 22,4 | 10,3 → 10,3 |

11 trong 12 phép đo lệch không quá 0,3 điểm; riêng CIFAR-100 của CLIP tăng 1,5 điểm.
Về dung lượng lưu trữ, CLIP int8 (152 MB) nhỏ hơn TinyCLIP fp16 (168 MB) mà chính xác hơn nhiều.
Lợi thế của TinyCLIP là phép tính (nhánh ảnh nhanh khoảng 1,75 lần), và hai cách dùng chung được (85 MB).
Kết quả đầy đủ: `out/eval_quant.json`.

### Hai ablation thêm (cùng dữ liệu, bước, batch, lr, seed với bốn model bản thử)

| Model | CIFAR-10 | CIFAR-100 | Flickr i2t | Flickr t2i | COCO i2t | COCO t2i |
|---|---|---|---|---|---|---|
| TinyCLIP, hai bước (p50) | 54,9 | 22,9 | 31,7 | 22,4 | 16,4 | 10,3 |
| Plain loss, τ học được (q50) | 49,4 | 17,8 | 21,3 | 15,7 | 9,8 | 7,8 |
| **Plain loss, τ cố định 1/50 (t50)** | 43,2 | 17,0 | 21,9 | 16,7 | 10,6 | 7,8 |
| **Cắt một lần, không qua 75% (o50, 4 epoch)** | 52,4 | 19,9 | 32,9 | 24,4 | 17,5 | 10,8 |

- **H2 khi bỏ nhiễu temperature:** với τ cố định như nhau, affinity mimicking vẫn hơn plain loss ở cả 6 phép đo.
- **Multi-stage so với cắt một lần:** chưa phân biệt được. Hai bước hơn 2,5 đến 3 điểm trên CIFAR,
  cắt một lần hơn 1 đến 2 điểm trên retrieval. Một seed, nên chưa kết luận.
- Bước trung gian của plain loss τ cố định (t75): 57,4 / 21,8 / 36,3 / 27,5 / 18,3 / 12,5.
- Kết quả: `out/eval_preview_extra_t.json`, `out/eval_preview_extra_o.json`.


## Kết quả bản đầy đủ (10/12/2026): toàn bộ CC3M, 3 epoch mỗi bước

| Model | Params | CIFAR-10 | CIFAR-100 | Flickr i2t | Flickr t2i | COCO i2t | COCO t2i |
|---|---|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 151.3M | 88.3 | 63.7 | 78.8 | 58.8 | 50.0 | 30.4 |
| TinyCLIP 75% | 115.4M | 79.2 | 47.6 | 59.7 | 44.7 | 35.5 | 22.1 |
| TinyCLIP 50% | 84.2M | 75.2 | 43.7 | 55.1 | 40.2 | 30.8 | 20.2 |
| Plain loss 75% | 115.4M | 76.9 | 39.0 | 41.5 | 34.1 | 22.5 | 16.5 |
| Plain loss 50% | 84.2M | 69.6 | 33.6 | 39.0 | 28.6 | 20.2 | 14.5 |

- Dữ liệu: cả 576 shard CC3M (2,9 triệu cặp), batch 256, lr 1e-4, một seed, 1 GPU RTX 2080 Ti. Kết quả: `out/eval_trained_p.json`, `out/eval_trained_qr.json`.
- **H2 đúng rõ:** ở 50%, affinity mimicking hơn plain loss 5,6 điểm (CIFAR-10), 10,1 (CIFAR-100), 11,6 (Flickr t2i), 5,7 (COCO t2i); i2t còn hơn nhiều (Flickr 16,1).
- **H1 chỉ đúng một phần:** model 50% giữ khoảng 70% recall retrieval của CLIP, thấp hơn 20 điểm trên CIFAR-100.
- Từ 75% xuống 50% mất khoảng 4 điểm trên CIFAR, 2 đến 5 điểm retrieval.
- Ba ablation phụ (random init, plain loss τ cố định, cắt một lần) vẫn đang chạy bản đầy đủ; số bản thử ở trên giữ nguyên cho đến khi chúng xong.

### int8 trên model bản đầy đủ (p50)
- fp16 168 MB, int8 85 MB. Sáu phép đo: 75,2 / 43,7 / 55,1 / 40,2 / 30,8 / 20,2 (fp) so với 75,2 / 43,8 / 55,3 / 40,3 / 30,9 / 20,2 (int8): lệch không quá 0,2 điểm. Kết quả: `out/eval_quant_full.json`.

### r50 bản đầy đủ (10/12, 20:00): random init + affinity, 6 epoch
- 45,0 / 16,4 / 20,6 (Flickr i2t) / 15,0 (Flickr t2i) / 10,7 (COCO i2t) / 7,2 (COCO t2i), so với p50 75,2 / 43,7 / 55,1 / 40,2 / 30,8 / 20,2. Dù gấp đôi số epoch, kém xa: H3 đúng. `out/eval_trained_qr.json`.
- t75 (plain loss τ cố định, 75%): 75,3 / 41,1 / 45,3 / 34,1 / 24,5 / 16,1 (`out/eval_extra_t.json`). t50 và o50 đang chạy.

### Hai ablation bản đầy đủ (12/12/2026)
- Plain loss τ cố định 1/50, 50% (t50): 69,9 / 36,3 / 28,5 (Flickr t2i) / 14,7 (COCO t2i); Flickr i2t 38,8; COCO i2t 20,5. So với plain loss τ học được (q50: 69,6 / 33,6 / 28,6 / 14,5): lệch tối đa 2,7 điểm, nên nhiễu do temperature không giải thích được H2.
- Cắt một lần, không qua 75% (o50, 6 epoch): 74,4 / 42,7 / 41,7 / 20,3; Flickr i2t 56,4; COCO i2t 32,0. So với hai bước (p50: 75,2 / 43,7 / 40,2 / 20,2): CIFAR thấp hơn khoảng 1 điểm, retrieval cao hơn 0 đến 1,5 điểm. Chưa thấy lợi ích của nén nhiều bước ở quy mô này; một seed nên chênh khoảng 1 điểm là nhiễu.
- Kết quả: `out/eval_extra_t.json`, `out/eval_extra_o.json`.

## Chẩn đoán kế thừa trọng số nhánh ảnh (11/12/2026, A100, chưa train)

Câu hỏi: vì sao student cắt từ CLIP về mức đoán mò ngay khi chưa train, và sửa được không.
Đo zero-shot CIFAR-10 (1 template, nhánh chữ giữ nguyên của teacher) và cosine giữa embedding ảnh
của student với của teacher trên 949 ảnh CC3M không dùng để hiệu chỉnh. Teacher: 88,3 / cosine 1,0.
Hiệu chỉnh trên 4.096 ảnh đầu của shard `cc3m-train-0575`. Script: `src/diagnose_cuts.py`, kết quả: `out/diagnose_cuts.json`.

**Cắt riêng từng chiều (giữ k đầu như code gốc):** residual 768 → 640 còn 29,0; head 12 → 8 còn 33,7;
MLP 3072 → 2560 còn 47,8, → 2048 còn 10,2. Mỗi chiều đã hỏng nhiều, cộng lại thì sụp.

**Xếp hạng theo độ quan trọng** (hoán vị trọng số để phần quan trọng đứng đầu, không đổi hàm của teacher)
giúp residual (640: 29,0 → 58,5) và head (8: 33,7 → 63,7), nhưng với MLP xếp theo độ lớn còn tệ hơn (14,2).

**Bù bias** (cộng đầu ra trung bình của head/neuron bị bỏ vào bias của lớp nhận) là chỗ quyết định cho MLP:

| Cắt | k đầu | k đầu + bù | act + bù | flap + bù | taylor + bù |
|---|---|---|---|---|---|
| MLP → 2560 | 47,8 | 62,2 | 77,8 | 76,5 | 73,4 |
| MLP → 2048 | 10,2 | 28,4 | 53,0 | 51,3 | 47,6 |
| Cả ba, 75% | 10,5 | 11,5 | **36,5** (cos 0,59) | 32,7 (cos **0,61**) | 30,9 (cos 0,56) |
| Cả ba, 50% | 10,6 | 11,5 | 10,3 | 10,8 | 12,2 |

- Không bù thì xếp theo dao động (flap) làm MLP sụp (10,7): nguyên nhân là lệch trung bình của residual stream, không phải chọn sai neuron.
- Bù bias cho head gần như không giúp, có khi hại (taylor, 8 head: 63,7 → 49,9). Phần lợi đến từ MLP.
- Bản 75% chưa train lần đầu thoát mức đoán mò. Kiểm tra đầu-cuối qua `weight_inherit` của code gốc
  (`eval_models.py inherit:<config>:ViT-B-32:<checkpoint>`): chỉ cắt ảnh 32,8; cắt cả hai nhánh 21,1 (cách cũ 9,8).
- Bản 50% cắt một lần vẫn sụp: cắt residual 768 → 512 không bù được (đổi thống kê LayerNorm). Vì vậy cách này
  hợp với lịch nhiều bước: 100% → 75% cắt từ điểm khởi đầu tốt hơn, rồi bước 75% → 50% tính lại trên s75 đã train.
- Lợi thế khởi đầu có còn sau khi train không: xem mục dưới.

## Kế thừa theo độ quan trọng sau khi train (11/12/2026, A100, bản thử, 3 seed)

Chuỗi `s` (`src/run_extra.sh s`): trước mỗi bước, nhánh ảnh của nguồn được sắp lại theo flap và bù bias cho cấu hình
đích; bước 75% → 50% tính lại độ quan trọng trên s75 đã train. Chuỗi `p` chạy lại trên cùng A100 để so cùng phần cứng.
Cùng ngân sách với bản thử cũ: 50 shard đầu, 2 epoch mỗi bước, batch 256, lr 1e-4, warmup 200; seed 0, 1, 2
(`SEED=` trong `src/train.sh`). Trung bình ± độ lệch chuẩn, CIFAR 1 template, retrieval R@1:

| Model | CIFAR-10 | CIFAR-100 | Flickr i2t | Flickr t2i | COCO i2t | COCO t2i |
|---|---|---|---|---|---|---|
| p75 | 65,6 ± 3,3 | 32,1 ± 0,5 | 47,2 ± 1,4 | 36,0 ± 0,3 | 25,1 ± 0,4 | 16,2 ± 0,1 |
| **s75** | **71,7 ± 1,0** | **37,3 ± 0,9** | **52,3 ± 0,5** | **39,2 ± 0,4** | **28,2 ± 0,8** | **18,4 ± 0,1** |
| p50 | 54,5 ± 1,8 | 22,4 ± 1,1 | 31,3 ± 0,9 | 23,2 ± 0,3 | 16,0 ± 0,4 | 10,3 ± 0,1 |
| **s50** | **62,9 ± 3,8** | **30,7 ± 1,0** | **38,3 ± 0,9** | **28,0 ± 0,6** | **19,7 ± 0,4** | **12,8 ± 0,3** |
| s75 không bù bias | 75,0 ± 0,2 | 39,3 ± 0,5 | 51,4 ± 0,1 | 39,3 ± 0,6 | 29,2 ± 0,2 | 18,6 ± 0,2 |
| s50 không bù bias | 65,2 ± 1,8 | 30,8 ± 2,2 | 37,4 ± 1,3 | 27,7 ± 0,7 | 19,7 ± 0,2 | 12,7 ± 0,2 |

- **s hơn p ở cả 6 phép đo và cả hai mức.** Ở 50%: +8,4 (CIFAR-10), +8,3 (CIFAR-100), +7,0 / +4,8 (Flickr),
  +3,7 / +2,5 (COCO). Seed tệ nhất của s vẫn hơn seed tốt nhất của p ở mọi phép đo (CIFAR-10: 59,2 so với 56,5;
  CIFAR-100: 29,9 so với 23,6). 7 template cho kết quả như vậy (s50 62,6 so với p50 54,9 trên CIFAR-10).
- s50 dao động mạnh trên CIFAR-10 (seed 0 / 1 / 2: 66,7 / 59,2 / 62,7); dùng số trung bình, không dùng riêng seed 0.
- **Bù bias không giúp sau khi train** (`COMPENSATE=0`, 3 seed): ở 50% hai bản ngang nhau trong độ dao động
  (không bù − có bù: +2,3 / +0,1 / −0,9 / −0,3 / 0,0 / −0,1). Ở 75% bản không bù còn hơn trên CIFAR (+3,2 CIFAR-10,
  +2,0 CIFAR-100; seed tệ nhất không bù 74,7 hơn seed tốt nhất có bù 72,8), retrieval ngang nhau. Bù bias chỉ giúp
  model khi chưa train (loss bước đầu 4,98 so với 5,48); toàn bộ phần lợi của chuỗi s đến từ việc chọn kênh nào
  để giữ. Bản không bù cũng hơn p ở cả 6 phép đo và hai mức. Vì vậy `run_extra.sh s` nay mặc định không bù
  (`COMPENSATE=1` để bật lại); các dòng s75/s50 "có bù" trong bảng chạy với `COMPENSATE=1`.
- p chạy lại trên A100 (seed 0) gần với bản thử cũ trên 2080 Ti: p50 53,4 / 22,1 / 30,4 / 22,9 / 15,9 / 10,3 so với
  54,9 / 22,9 / 31,7 / 22,4 / 16,4 / 10,3. Bảng trên chỉ dùng số A100.
- Ở bước 2, các kênh residual đầu của s75 gần như đã là các kênh quan trọng nhất (năng lượng giữ lại 0,881 với k đầu,
  0,882 với top-k): thứ tự sắp ở bước 1 còn giữ được sau khi train.
- 5 chuỗi seed 1/2 và không bù chạy đồng thời trên một A100 (dùng chung với job khác): số tốc độ trong các file p
  không dùng được.
- Kết quả: `out/eval_{,seed1_,seed2_}preview_extra_s.json`, `out/eval_nocomp{,_seed1,_seed2}_preview_extra_s.json`,
  `out/eval_{,seed1_,seed2_}a100_preview_trained_p.json`.

## MobileCLIP-B làm model gốc: lấy k đầu so với FLAP (13/12/2026)

Cắt MobileCLIP-B theo đúng công thức TinyCLIP (nhánh ảnh 768 → 640 → 512, nhánh chữ 12 → 9 → 6 layer, affinity
mimicking từ MobileCLIP-B). Cùng ngân sách với thí nghiệm mở rộng trên CLIP: 50 shard CC3M, 2 epoch mỗi giai đoạn,
3 seed, FLAP không bù bias. "MobileCLIP" trong bảng là cắt theo k đầu; MobileCLIP-B gốc (chưa cắt) đạt
98,0 / 86,4 / 76,9 / 49,6.

| 50% | CIFAR-10 | CIFAR-100 | Flickr t2i R@1 | COCO t2i R@1 |
|---|---|---|---|---|
| TinyCLIP | 54,5 ± 1,8 | 22,4 ± 1,1 | 23,2 ± 0,3 | 10,3 ± 0,1 |
| TinyCLIP + FLAP | 65,2 ± 1,8 | 30,8 ± 2,2 | 27,7 ± 0,7 | 12,7 ± 0,2 |
| MobileCLIP | 70,3 ± 0,8 | 36,1 ± 0,7 | 38,5 ± 0,1 | 18,8 ± 0,1 |
| MobileCLIP + FLAP | 71,4 ± 3,3 | 36,7 ± 0,7 | 43,5 ± 0,9 | 21,4 ± 0,4 |

Nhận xét:

- Trên MobileCLIP-B, FLAP cải thiện retrieval ở cả 3 seed (+5,0 Flickr, +2,6 COCO).
- Phân loại CIFAR không cải thiện: chênh lệch nằm trong nhiễu (+1,1 CIFAR-10, +0,5 CIFAR-100).
- Trên CLIP ViT-B/32, FLAP cải thiện cả bốn cột. Lợi ích của FLAP vì vậy phụ thuộc model gốc.
  Nguyên nhân chưa được kiểm tra.
- Bảng chỉ báo cáo mức 50%. Mức 75% (bước trung gian) có trong các file số thô; ở đó retrieval cũng tăng,
  còn CIFAR thấp hơn một chút.
- Chỉ so trong từng cặp cùng model gốc: hai model gốc khác patch size và dữ liệu pretrain, và hai hàng TinyCLIP
  chạy trên A100, hai hàng MobileCLIP chạy trên RTX 2080 Ti.

Số thô: `out/eval_mc*.json`. Chạy lại: `GPU=0 bash src/queue_mc.sh p:0 s:0` (cần weights
`apple/MobileCLIP-B-OpenCLIP` trong `pretrained/mobileclip_b/`, giấy phép chỉ cho nghiên cứu của Apple).
