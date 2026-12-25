# Tiêu chí ghi trước khi chạy (2026-12-24)

Viết trước khi có bất kỳ kết quả RCI nào của phiên bản theo từng câu.

## Bước 1: RCI có phân biệt được mạng có lõi và không có lõi không

Mạng nhỏ, 5 kỹ năng + 1 bài kiến thức, 256 nơ-ron, 10 seed mỗi loại. Cỡ tập giữ lại: 25%.

| Mạng | Cấu trúc cài sẵn | RCI phải nói |
|---|---|---|
| `core` | mọi kỹ năng dùng chung 48 nơ-ron, cộng phần riêng của từng kỹ năng | có lõi |
| `separate` | mỗi kỹ năng một phép tính, nơ-ron riêng | không |
| `copies` | mọi kỹ năng cùng một phép tính nhưng mỗi kỹ năng có bản sao nơ-ron riêng | không |
| `generic` | mọi kỹ năng và kiến thức dùng chung nơ-ron | lõi không riêng cho suy luận (kiểm tra kiến thức phải báo) |

**Đạt** nếu: `core` được nhận ở ít nhất 9/10 seed; `separate` và `copies` bị nhận nhầm ở tối đa 1/10 seed mỗi loại;
`generic` bị kiểm tra kiến thức chặn ở ít nhất 9/10 seed. Không đạt thì sửa định nghĩa trước khi sang bước 2.

**Sửa sau khi chạy thử seed 0 và 1 (trước khi chấm chính thức):** mạng `core` ban đầu không có lõi thật, vì nơ-ron riêng
cũng học được phép tính chung (giữ đúng 48 nơ-ron đã cài chỉ còn 0,0-0,6). Nay nơ-ron riêng không đọc được các bit chung.
Chỉ số và ngưỡng đạt giữ nguyên. Chấm chính thức trên seed 10-19. Thêm cột "đưa đúng tập đã cài" để tách lỗi của chỉ số khỏi lỗi của cách tìm.

**Chốt cách tìm trước khi chấm chính thức.** Trên seed 0-5, đưa đúng lõi thì chỉ số nhận 6/6, nhưng κ lấy `min` theo từng nơ-ron chỉ nhận 4/6
(nhiễu của một kỹ năng kéo cả nơ-ron xuống), còn trung bình các kỹ năng nhận 6/6 và bản đặt `min` ở mức cả tập cũng 6/6.
Vì vậy bản chính của κ từ đây là **trung bình**; `min` là bản phụ. Điều này áp dụng cho cả bước 2 và 3.

"Có lõi" = mọi kỹ năng bị giấu có cận dưới một phía 95% của phần hơn ngẫu nhiên lớn hơn 0,
VÀ bỏ K không làm mất kiến thức nhiều hơn bỏ ngẫu nhiên (cận dưới 95% của phần mất thêm không lớn hơn 0).

## Bước 2: Granite dense 2B instruct

2a. *Điểm có dự đoán đúng không.* Nhóm 256 nơ-ron cùng lớp, sau khi đã bỏ 0%, 30%, 50%. Dự đoán từ câu hiệu chỉnh,
KL thật đo trên câu mới. **Đạt** nếu tương quan hạng của Ĉ cao hơn cả điểm cũ và năng lượng, với khoảng tin cậy 95%
của chênh lệch (lấy mẫu lại theo nhóm) không chứa 0, ở cả hai mức 30% và 50%.

2b. *RCI.* Kỹ năng giấu theo cụm; đếm nằm cùng cụm với tính toán. Cỡ giữ chính: 50%; phụ: 25%.
λ = 1. So với điểm cũ và năng lượng, đều cắt dần.

## Bước 3: OLMoE-1B-7B-0125-Instruct

Cùng quy trình 2b. Đơn vị là nơ-ron trong từng expert. Cỡ giữ: 50% và 25%. Router chạy tự do là bản chính.
Dừng sau bước này, không làm 35B.

**Kết luận "không tìm thấy lõi chung ở cỡ model này"** nếu RCI của κ không vượt 0 ở cả hai model.

---

# Kết quả bước 1 và chi tiết bước 2-3 (ghi trước khi có số liệu cắt nào trên Granite hoặc OLMoE)

**Bước 1 đạt** (seed 10-19): `core` 10/10, `separate` 0/10, `copies` 0/10, `generic` bị kiểm tra kiến thức chặn 10/10. Bản `min` chỉ nhận `core` 3/10.

**Bỏ hai dạng bài** `kind` và `code`: Granite chưa cắt chỉ đúng 0,66 và 0,49. Ngưỡng 0,8 cũng áp dụng cho OLMoE.

**2a, chi tiết.**
- Các nơ-ron bỏ trước được chọn theo *năng lượng* (cắt dần). Đây là đường của đối thủ, nên không thiên vị Ĉ. Bản phụ: bỏ ngẫu nhiên.
- 4 nhóm mỗi lớp: 1 ngẫu nhiên, 3 nhóm còn lại lấy từ một phần tư ngẫu nhiên trong bảng xếp hạng của Ĉ, điểm cũ, năng lượng.
- Thước đo: với từng dạng bài, tương quan hạng giữa dự đoán và KL tăng thêm (đáp án ngắn + lời giải); rồi lấy trung bình các dạng bài. Bản phụ: chỉ đáp án ngắn.
- Phụ: chỉ bậc một, chỉ bậc hai, và Ĉ tính trên model nguyên vẹn.

**2b, chi tiết.** 24 câu mỗi dạng để chọn, 200 câu để thi, 5 tập ngẫu nhiên khớp số lượng từng lớp cho mỗi tập K.
Thêm bản `lam0` (κ không trừ kiến thức), để biết phần hơn điểm cũ đến từ Ĉ hay từ việc trừ kiến thức.
Năng lượng có chia cho độ lớn dòng dữ liệu, như công thức gốc của dự án.

**Điểm yếu biết trước:** bỏ ngẫu nhiên từ 24% đã xóa gần hết kiến thức của Granite (README mục 8). Ở cỡ giữ 25-50%, điểm "cần" và kiểm tra kiến thức
vì vậy gần như bão hòa: chúng khó báo động dù K không riêng cho suy luận. Sẽ báo riêng Suf, Nec và mức ngẫu nhiên của chúng.
Chỉ số phụ để bù: khi *chỉ còn K*, kiến thức còn bao nhiêu so với kỹ năng bị giấu.

## Sửa cách tìm κ (2026-12-25, trước khi có điểm thi nào của kỹ năng bị giấu)

**2a đạt**, xem `analyze_rci.py granite`. Nhưng κ dùng để cắt 12% mỗi vòng thì phá model ngay trên câu dùng để chọn: KL 0 → 85 sau một vòng (trừ kiến thức), 0 → 40 sau hai vòng (không trừ).
Ĉ đúng cho nhóm nhỏ; khi bỏ hàng chục nghìn nơ-ron cùng có đạo hàm âm, tác động cộng dồn và vượt đích. Bản ghi: `results/rci/dev/*overshoot*`.

Các cách sửa đem so, trên đường giấu `logic`, chấm bằng câu mới (seed 777) của các kỹ năng **không** bị giấu:
- `bound`: thay đạo hàm có dấu bằng trung bình theo câu của trị tuyệt đối, tức cận trên của tác hại bậc một khi bỏ cả nhóm. λ = 0; 0,25; 0,5; 1.
- `slow0`: giữ dấu, mỗi vòng chỉ cắt 4%, λ = 0.

**Quy tắc chọn:** lấy bản có điểm kỹ năng trung bình cao nhất ở cỡ giữ 50%; nếu hơn kém dưới 0,03 thì lấy λ lớn hơn. Bản được chọn là bản chính `kappa`, dùng cho cả Granite và OLMoE, không chỉnh thêm.

**Kết quả chọn** (điểm kỹ năng không bị giấu, giữ 50%): cận trên λ=0 **0,81**; λ=0,25 0,76; λ=0,5 0,32; λ=1 −0,05; có dấu cắt chậm −0,01; điểm cũ 0,88.
Vậy `kappa` = cận trên, trung bình các kỹ năng, λ = 0. Bản phụ `lam25`. Bỏ `mean`, `min`, `lam0` (có dấu) khỏi bước 2b và 3.
Vì κ không còn trừ kiến thức, chỉ còn phép kiểm tra kiến thức và chỉ số "chỉ còn K" cho biết lõi có riêng cho suy luận hay không.
Chạy lại mạng nhỏ (seed 10-19) với `bound`, cùng ngưỡng đạt của bước 1.

## Sửa định nghĩa "riêng cho suy luận" (2026-12-25, trước khi có điểm thi Granite)

Chạy lại bước 1 với `bound`: `core` 10/10, `separate` 0/10, `copies` 0/10, nhưng `generic` chỉ bị chặn 8/10: **không đạt** ngưỡng 9/10.
Phép kiểm tra cũ chỉ báo khi có bằng chứng là K hại kiến thức, nên thiếu bằng chứng cũng thành "riêng cho suy luận".

**Định nghĩa mới:** thêm điều kiện *chọn lọc*: với mọi kỹ năng bị giấu t, cận dưới một phía 95% của G_t(K) − G_kiến thức(K) lớn hơn 0.
"Có lõi" = dùng chung VÀ chọn lọc VÀ không bị phép kiểm tra cũ báo. Chấm trên seed mới 20-29, cả bốn loại mạng, ngưỡng đạt như bước 1.

**Kết quả trên seed 20-29:** `core` 10/10, `separate` 0/10, `copies` 0/10, `generic` bị chặn 9/10. Đạt, nhưng sát ngưỡng.
Riêng điều kiện chọn lọc chỉ loại được 3/10 mạng `generic`; phần lớn vẫn do phép kiểm tra cũ chặn. Phần "riêng cho suy luận" của chỉ số là phần yếu.

## Thêm sau khi thấy kết quả Granite (nên là phân tích khám phá, không phải tiêu chí ghi trước)

- **Đối chứng `facts`:** cắt dần bằng năng lượng nhưng chỉ dùng 200 câu SciQ không đoạn văn, không có kỹ năng nào. Nếu nó cho RCI ngang `energy`, tập tìm được là phần chung của model chứ không phải lõi suy luận.
- **Bản thận trọng của phần hơn ngẫu nhiên:** khi G của tập ngẫu nhiên âm (model hỏng trả lời dưới mức đoán mò) thì coi là 0, để K không được cộng điểm nhờ tập ngẫu nhiên tệ hơn đoán mò.
- Bảng theo từng dạng bài, vì trung bình trong cụm có thể che một dạng bài hỏng hẳn.

## OLMoE, ghi trước khi cắt

Model chưa cắt chỉ đạt ≥ 0,8 ở `elim` 0,94, `lookup` 0,91, `arith` 1,00, `box` 0,95. Bỏ `order` 0,66, `rule` 0,63, `hop` 0,76, `csv` 0,55, `word` 0,44, `count` 0,65, `most` 0,73, `give` 0,77.
Mỗi cụm vì vậy còn một dạng bài. Để số câu dùng để chọn gần bằng Granite, lấy 72 câu mỗi dạng thay vì 24. Phép thử yếu hơn Granite về độ đa dạng.

# Kết quả bước 3 và kết luận (2026-12-25)

- RCI của κ lớn hơn 0 ở cỡ chính 50% trên cả hai model (Granite +0,27; OLMoE +0,48), nên **không** rơi vào kết luận "không tìm thấy lõi chung".
- Tuyên bố đầy đủ "có lõi" **không đạt** với κ ở cả hai model: bỏ K làm mất kiến thức nhiều hơn bỏ ngẫu nhiên. Trên OLMoE không cách chọn nào đạt.
- κ không hơn năng lượng: kém rõ trên Granite, ngang trên OLMoE (`compare_rci.py`, thêm sau khi thấy kết quả). *Cập nhật: chọn lại 5 lần thì κ kém cả trên OLMoE, xem cuối file.*
- Dừng ở đây, không chạy 35B.

# Chọn tập lại nhiều lần trên OLMoE (2026-12-25, ghi trước khi có kết quả nào của các lần chọn mới)

**Câu hỏi:** kết quả bước 3 là của model hay của một lần rút câu hỏi hiệu chỉnh?

**Cách làm.** 5 lần chọn mới, seed 1901, 2901, 3901, 4901, 5901, mỗi lần dùng câu hiệu chỉnh khác và 3 tập ngẫu nhiên riêng. Câu thi giữ nguyên.
Cách chọn: κ (chính), năng lượng, và đối chứng `facts`. Bỏ điểm cũ và `lam25` để tiết kiệm thời gian. Quy trình cắt giữ như bước 3.
Lần chọn đầu (seed 901) đã biết kết quả nên chỉ in cạnh, không tính vào trung bình. Khoảng tin cậy: phân phối t trên 5 lần chọn (4 bậc tự do).
Câu SciQ của `facts` trùng nhau tối đa 84/200 giữa hai lần chọn vì kho câu có hạn, nên các lần của `facts` không độc lập hẳn.

**Tiêu chí** (κ, cỡ giữ chính 50%; 25% là phụ):
- *Phần dùng chung lặp lại được:* điều kiện 1 đạt ở ít nhất 4/5 lần VÀ khoảng tin cậy của RCI trung bình nằm trên 0.
- *Có lõi suy luận theo định nghĩa đầy đủ:* đủ ba điều kiện ở ít nhất 4/5 lần.
- *Kiến thức cũng cần tập này:* điều kiện 3 trượt ở ít nhất 4/5 lần, ở cả hai cỡ.
- *Tách biệt một chiều:* khi chỉ còn K (50%), khoảng tin cậy của (điểm kỹ năng − điểm kiến thức) nằm trên 0 với cả bốn kỹ năng, VÀ cận trên của (kiến thức với K − kiến thức với tập ngẫu nhiên) dưới 0,10.
- *κ so với năng lượng:* nếu khoảng tin cậy của chênh lệch RCI chứa 0 thì coi là không phân biệt được.

**Báo thêm, không có ngưỡng:** các lần chọn trùng nhau bao nhiêu nơ-ron so với mức trùng ngẫu nhiên khi cùng số lượng từng lớp.

**Kết quả** (`results/rci/repeat/olmoe_tables.txt`): phần dùng chung lặp lại được: đạt (5/5; +0,43 [0,38; 0,49]). Lõi theo định nghĩa đầy đủ: không đạt (0/5). Kiến thức cũng cần tập này: đạt (5/5 ở cả hai cỡ).
Tách biệt một chiều ở 50%: đạt (kiến thức −0,06 [−0,07; −0,04] so với ngẫu nhiên). κ so với năng lượng: κ kém hơn, −0,11 [−0,22; −0,01].

# Bỏ riêng từng phần trên OLMoE (2026-12-25, ghi trước khi có kết quả nào)

**Câu hỏi:** K (chọn bằng kỹ năng) và F (chọn bằng 200 câu SciQ không đoạn văn) chỉ trùng nhau khoảng 60%, nhưng bỏ tập nào cũng hỏng hết. Phần *chỉ có* ở K có riêng cho kỹ năng không, và phần chỉ có ở F có riêng cho kiến thức không?

**Các phần, cùng số nơ-ron:** K\F, F\K, và một phần của K∩F. Cặp chính: cả K và F đều chọn bằng κ (dựng thêm tập F bằng κ). Cặp phụ: cả hai chọn bằng năng lượng. Mỗi cặp dùng cùng một cách chấm nên khác biệt chỉ đến từ câu hỏi.
K luôn được chọn khi giấu kỹ năng dùng để thi. Phần kiến thức thi bằng thủ đô (không dùng để chọn) và SciQ mới.

**Liều.** Cỡ tập 50% hoặc 25%; bỏ ngẫu nhiên 1, 1/2 hoặc 1/4 của phần hiệu. Liều chính chọn trên seed 901 (không dùng để kết luận), chỉ theo cặp κ:
liều có mức hỏng trung bình gần 0,5 nhất, trung bình trên cả hai phía (K\F, F\K) và cả kỹ năng lẫn kiến thức. Quy tắc này không nhìn vào độ tách biệt.

**Kết luận trên 5 seed 1901-5901**, khoảng tin cậy 95% theo phân phối t. "Hại" = 1 − điểm còn lại (0 = đoán mò, 1 = model gốc):
- *Tách kép:* với cả bốn kỹ năng bị giấu, hại(K\F) − hại(F\K) có cận dưới trên 0; VÀ với kiến thức, hại(F\K) − hại(K\F) có cận dưới trên 0.
- *Có phần riêng cho suy luận:* tách kép, VÀ bỏ K\F hại cả bốn kỹ năng hơn 3 tập ngẫu nhiên khớp từng lớp (cận dưới trên 0), VÀ hại kiến thức của K\F trừ ngẫu nhiên có cận trên dưới 0,10.
- Không đạt thì claim dừng ở "có nền dùng chung". Đạt một phần thì báo đúng phần đạt.

Các liều khác, cặp năng lượng và K∩F là phụ.

**Kiểm tra thêm, nghĩ ra sau khi thấy kết quả (khám phá):** hai kỹ năng bị hại nhiều khi bỏ K\F là tra bảng và cộng trừ, đều trả lời bằng số; loại trừ và hộp trả lời bằng chữ. Phần K\F có thể là phần xử lý chữ số chứ không phải suy luận.
Cách thử: cặp câu hỏi giống nhau, chỉ đổi đáp án giữa số và chữ, cho ba dạng tra bảng, loại trừ, hộp. Nếu là chữ số thì bản số phải bị hại hơn bản chữ ở cả ba dạng. Ghi trước khi chạy phép thử này.

**Kết quả** (`results/rci/split/`). Liều chính: toàn bộ phần hiệu ở cỡ 50% (mức hỏng thử nghiệm 0,19, là liều gần 0,5 nhất trong các liều đã định).
Tách kép: **không đạt**; tra bảng, cộng trừ và kiến thức đạt, loại trừ và hộp không. Phần riêng cho suy luận: **không đạt**. Claim dừng ở "có nền dùng chung".
Kiểm tra số/chữ: bản số bị hại hơn bản chữ ở cả ba dạng (tra bảng +0,24, loại trừ +0,49, hộp +0,65; khoảng tin cậy đều trên 0). Vậy K\F chủ yếu là phần xử lý con số. Cộng trừ viết bằng chữ vẫn hỏng.

# Lõi cài bằng gradient (2026-12-25, ghi trước khi chạy)

**Câu hỏi:** nếu một nhóm nơ-ron chỉ nhận gradient từ câu suy luận, RCI có nhận ra nhóm đó không? Khác bước 1: mọi mạng nối đầy đủ, cùng dữ liệu, chỉ khác đường đi của gradient.

Nhóm P = 64/256 nơ-ron. 5 kỹ năng + 1 bài kiến thức, dữ liệu kiểu `core`. Seed 0-1 để kiểm tra mạng học được; chấm trên seed 30-39.

| Mạng | P học từ | Phần còn lại học từ | RCI phải nói |
|---|---|---|---|
| `routed` | chỉ suy luận | chỉ kiến thức | có lõi |
| `plain` | mọi thứ | mọi thứ | P không phải lõi (P là nhóm tùy ý) |
| `split` | mỗi kỹ năng một nhóm 32 nơ-ron riêng | chỉ kiến thức | không |
| `all` | mọi thứ | không học | không riêng cho suy luận |
| `leaky` | chỉ suy luận | mọi thứ | không định trước, chỉ mô tả |
| `open` | chỉ suy luận, nhưng bài kiến thức được đọc P | chỉ kiến thức | không định trước, chỉ mô tả |

- *Chỉ số đạt* nếu khi đưa đúng P: `routed` được nhận ≥ 9/10; `plain`, `split`, `all` ≤ 1/10 mỗi loại.
- *Cách tìm đạt* (κ bản cận trên, và năng lượng, không cho biết P): `routed` ≥ 9/10; `split`, `all` ≤ 1/10. Báo thêm tỷ lệ P được tìm thấy (ngẫu nhiên: 0,25).

**Kết quả** (`results/rci/route_tables.txt`): chỉ số **đạt** (`routed` 10/10; `plain`, `split`, `all` 0/10). Cách tìm **đạt** với cả κ và năng lượng (`routed` 10/10; `split`, `all` 0/10).
Ngoài tiêu chí: `leaky` 0/10 khi đưa đúng P. Tập tự tìm trên `plain` và `leaky` được tuyên bố "có lõi" 10/10 dù không trùng P hơn ngẫu nhiên.
