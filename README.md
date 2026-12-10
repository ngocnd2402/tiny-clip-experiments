# tiny-clip-experiments

Seminar CS2311 (nhóm 20): nén CLIP ViT-B/32 bằng **TinyCLIP** (Wu et al., ICCV 2023) và kiểm chứng lại ở quy mô nhỏ
(CC3M, 1 GPU RTX 2080 Ti). Repo này gồm code chạy thí nghiệm, kết quả, và slide.

> Phương pháp (affinity mimicking, weight inheritance, nén nhiều bước) và code train là của paper / repo
> [microsoft/Cream](https://github.com/microsoft/Cream) (`TinyCLIP`, commit `4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9`), giữ nguyên, không sửa.
> Phần của nhóm: chạy lại ở quy mô nhỏ, bộ đánh giá, các ablation, so sánh với quantization int8. Không có phương pháp mới.

## Đã làm xong (anh Tùng không cần làm lại)

Toàn bộ CC3M (576 shard, 2,9 triệu cặp), batch 256, 3 epoch mỗi bước, 1 seed. Zero-shot 1 template; retrieval là R@1 (%).

| Model | Params | CIFAR-10 | CIFAR-100 | Flickr t2i | COCO t2i |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 151,3M | 88,3 | 63,7 | 58,8 | 30,4 |
| TinyCLIP 75% (inherit + affinity) | 115,4M | 79,2 | 47,6 | 44,7 | 22,1 |
| TinyCLIP 50% (inherit + affinity) | 84,2M | 75,2 | 43,7 | 40,2 | 20,2 |
| Plain loss 75% (inherit + one-hot) | 115,4M | 76,9 | 39,0 | 34,1 | 16,5 |
| Plain loss 50% | 84,2M | 69,6 | 33,6 | 28,6 | 14,5 |
| Random init + affinity (6 epoch) | 84,2M | 45,0 | 16,4 | 15,0 | 7,2 |

Còn đang chạy trên server: plain loss với τ cố định (t50) và cắt một lần không qua 75% (o50). Đã làm thêm:
int8 weight-only quantization (CLIP 303 → 152 MB, TinyCLIP 168 → 85 MB, độ chính xác lệch không quá 0,2 điểm trên TinyCLIP),
đo tốc độ (nhánh ảnh nhanh 1,75 lần, nhánh text 1,86 lần). Chi tiết số liệu: `KET_QUA_SO_BO.md` và `out/*.json`.

## Việc nhờ anh Tùng (hai ý nhanh trong tin nhắn)

Cả hai chỉ cần đánh giá, không train. Cần các checkpoint (xem mục dưới) và dữ liệu đánh giá.

1. **Cắt từ vựng của token embedding.** Model "50%" thực ra là 56% tham số vì bảng token embedding (25,3M) không bị cắt.
   Đếm các token id (BPE) xuất hiện trong caption CC3M và trong các prompt/caption đánh giá, giữ các hàng đó, đánh lại id,
   rồi kiểm tra độ chính xác không đổi và đếm lại tham số (kỳ vọng khoảng 67M, tức khoảng 44% CLIP; đây là ước tính chưa đo).
2. **Hình học embedding của student so với teacher.** Với CLIP gốc, TinyCLIP 50% (`p50`), plain loss 50% (`q50`), random init (`r50`):
   modality gap (khoảng cách giữa tâm embedding ảnh và tâm embedding text), alignment và uniformity (Wang & Isola), logit scale.
   Câu hỏi: affinity mimicking có sao chép cấu trúc embedding của teacher không?

Bỏ qua ý "robustness với nhiễu" (đã thống nhất là không thú vị).
Kết quả: đẩy lên một nhánh riêng (ví dụ `phan/vocab-prune`, `phan/geometry`) cùng một file markdown ngắn ghi số liệu.

## Cấu trúc

```
src/eval_models.py   dựng model (teacher | inherit | random | ckpt | w8: int8) và đánh giá
src/run_all.sh       p75->p50, q75->q50, r50 (toàn CC3M)         src/run_extra.sh   t (τ cố định), o (cắt một lần)
src/train.sh, run_train.py   bọc code train gốc để chạy 1 GPU    src/queue_full.sh  xếp hàng chạy dài
out/*.json           kết quả đánh giá                             KET_QUA_SO_BO.md   tổng hợp bằng tiếng Việt
slides/main.tex      slide seminar (beamer, build bằng tectonic: bash slides/build.sh)
```

## Chạy lại

1. `git clone https://github.com/microsoft/Cream` rồi lấy thư mục `TinyCLIP` ở commit trên đặt vào `base_code/TinyCLIP`.
2. Tạo `.venv` với `base_code/TinyCLIP/requirements*.txt` (cần QuickGELU, teacher `ViT-B-32@openai`).
3. Dữ liệu (không có trong repo, quá lớn): CC3M dạng webdataset ở `data/cc3m/cc3m-train-{0000..0575}.tar` (`src/download_cc3m.py`),
   CIFAR ở `data/cifar10/test.parquet` (cùng định dạng cho CIFAR-100), Flickr30k và COCO val2017 ở thư mục `../bow_pilot/data`
   (xem `PILOT` trong `src/eval_models.py`).
4. Train trên 1 GPU: `GPU=0 EPOCHS=3 ONLY=p bash src/run_all.sh` (p75 -> p50); đánh giá:
   `python src/eval_models.py teacher p50=ckpt:TinyCLIP-ViT-40M-32-Text-19M:<đường dẫn checkpoint> --out out/x.json`.

## Checkpoint

Mỗi checkpoint khoảng 1 GB (có cả optimizer), không đưa lên git. Cần cho anh Tùng: `p50`, `q50`, `r50` (epoch cuối), Ngọc gửi qua Drive.
