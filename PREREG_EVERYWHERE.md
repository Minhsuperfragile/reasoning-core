# Tiêu chí ghi trước: có một lõi cho nhiều kiểu suy luận không, đo ở mọi token (2026-12-28)

Code: `everywhere.py`. Model: Granite 3.1 2B instruct. Khi ghi phần này, **chưa bài suy luận thật nào được chấm điểm đơn vị hay thử bỏ nhóm nào**; mới chỉ xem tỉ lệ trả lời đúng của chúng để chọn câu chữ. Mọi lựa chọn được chỉnh trên bảng cài sẵn, seed 1.

## Vì sao làm lại phép đo

`swap_real.py` chỉ nhìn MLP ở token cuối, nơi sáu trong bảy bài suy luận gần như không dùng tới (README mục 14). Ở đây đo mọi token, cả nơ-ron MLP (327.680) lẫn đầu attention (1.280).

## Phép đo

- **Câu hỏi 2×2.** Mỗi câu có hai dữ kiện, đổi từng cái và đổi cả hai được bốn ô, cùng số token. Chỉ dùng câu mà model đúng cả bốn ô.
- **Phần ghép** của một đơn vị: phần hoạt động ở ô này mà không bằng tổng tác động của từng dữ kiện. Đơn vị chỉ đọc đề thì không có phần ghép.
- **Tác hại** của một nhóm: bỏ phần ghép của nhóm ở mọi token. 0 = đáp án không đổi, 1 = như khi bỏ ở mọi đơn vị.
- **Chọn nhóm cho bài bị giấu:** mỗi đơn vị được tính theo bài dùng nó *ít nhất* trong các bài còn lại; loại đơn vị mà bài tra cứu ghép cặp của các bài đó dùng từ 1/10 trở lên; lấy 300 đơn vị đầu. Bài bị giấu và bài tra cứu của nó không tham gia chọn.
- **R** = tác hại của nhóm này chia cho tác hại của nhóm chọn bằng chính bài đó. Điểm của một họ bài là **R của bài kém nhất**.

## Đối chứng cài sẵn

Thêm nơ-ron vào Granite, dạy chúng bảng ngẫu nhiên "a op b = chữ số"; mọi trọng số gốc bị khóa.

- `one`: một bảng, một nhóm nơ-ron, bốn cách hỏi (hai cách trả lời bằng chữ số, hai cách bằng chữ). Mỗi cặp số chỉ được dạy ở hai cách hỏi, và chỉ được thi ở hai cách kia. Trả lời đúng chứng tỏ dùng chung.
- `many`: cùng bảng đó, nhưng mỗi cách hỏi một phép và một nhóm nơ-ron riêng. Nhóm bị tắt hẳn khi phép của nó không có trong câu.

## Hai cách đo đã bỏ trong lúc thử

1. Đổi giá trị của nhóm sang giá trị từ câu có đáp án khác: `many` được 0,88–0,98, gần như `one` (0,98–0,99).
2. Như trên, bỏ thêm đơn vị mà bài tra cứu dùng: `many` vẫn được 0,40–0,98.

Cả hai sai vì đổi nơ-ron đọc đề cũng là đổi đề. Với phần ghép, ở seed 1 bài kém nhất được 0,80 (`one`) và 0,37 (`many`); ở bản cài trước đó là 0,83 và 0,37. Ở từng bài lẻ thì hai loại gần nhau hơn (`many` cao nhất 0,72), nên chỉ đọc bài kém nhất.

## Lượt chính thức

Seed 2 và 3: bảng mới, nơ-ron cài mới, câu hỏi mới. Mỗi seed một lần, 48 câu mỗi bài cho mỗi bước, không chỉnh gì thêm.

| Tiêu chí | Cần, ở cả hai seed |
|---|---|
| E1. `one` | bài kém nhất ≥ 0,70 |
| E2. `many` | bài kém nhất ≤ 0,55 |
| E3. Bốn cách nói của cùng một bài xếp thứ tự (`orders`) | bài kém nhất ≥ 0,70 |
| E4. Nhóm ngẫu nhiên cùng số đơn vị ở từng lớp | tác hại ≤ 0,15 ở mọi bài |

**Câu hỏi chính** (họ `reason`: `order`, `rule`, `elim`, `hop`, `box`, `give`) chỉ được đọc khi E1–E4 đạt:

- **"Một lõi cho mọi bài":** bài kém nhất ≥ 0,70, và tác hại trên mọi bài tra cứu ghép cặp ≤ 0,20.
- **"Không có lõi cho mọi bài":** bài kém nhất ≤ 0,55.
- Còn lại, hoặc hai seed khác tên: "không rõ".
- Nếu có lõi: nó tách khỏi kiến thức khi tác hại trên câu kiến thức (thủ đô, ngôn ngữ) ≤ 0,20.

Bài nào có dưới 24 câu đúng cả bốn ô thì bị bỏ khỏi họ và ghi rõ; cần còn ít nhất bốn bài.

**Báo thêm, không có ngưỡng:** từng cặp bài (nhóm chọn bằng bài này, thử trên bài kia); nhóm nằm ở lớp nào, gồm mấy đầu attention.

**Dự đoán.** E1–E4 đạt. Câu hỏi chính: "không có lõi cho mọi bài".

**Điểm yếu biết trước.** (1) "Không có lõi" chỉ nói về đơn vị là nơ-ron và đầu attention, và về lõi mà *mọi* bài đều dùng; lõi mã hóa theo hướng trải trên nhiều nơ-ron có thể bị bỏ sót. (2) Bảng cài sẵn nằm trong MLP, nên đối chứng không kiểm tra riêng khả năng tìm lõi trong attention. (3) Chọn theo bài dùng ít nhất khắt khe hơn khi có sáu bài so với bốn. (4) Các bài đều ngắn, đáp án một token.

## Kết quả (2026-12-28): câu hỏi chính KHÔNG được đọc

Tiêu chí và code không đổi trong lúc chạy (mã băm: `results/everywhere/frozen.txt`). Sau khi ghi tiêu chí nhưng trước mọi phép đo, câu của bài `elim` được sửa ("lacks/has" thành "does not/does indeed have"), vì bốn ô lệch số token.

| Tiêu chí | Cần | Seed 2 / seed 3 | |
|---|---|---|---|
| E1 `one`, bài kém nhất | ≥ 0,70 | 0,89 / 0,77 | đạt, nhưng seed 2 chỉ còn hai bài |
| E2 `many`, bài kém nhất | ≤ 0,55 | 0,54 / 0,37 | đạt; seed 2 sát ngưỡng và chỉ còn ba bài |
| E3 `orders`, bài kém nhất | ≥ 0,70 | 0,24 / 0,11 | **trượt** |
| E4 nhóm ngẫu nhiên | ≤ 0,15 | cao nhất 0,24 (`one`, seed 3) | **trượt** |
| `reason`, bài kém nhất | – | −0,01 / −0,01 | **không đọc** |

- **Tỉ lệ R vô nghĩa ở phần lớn bài thật.** Ở `order`, `hop`, `box`, `give` và cả họ `orders`, nhóm chọn bằng *chính bài đó* chỉ gây hại 0,00–0,08. Chia cho số gần 0 thì ra nhiễu. Tiêu chí đã không lường trước điều này: đáng lẽ phải đòi mẫu số đủ lớn.
- Chỉ `rule` và `elim` có nhóm riêng đủ mạnh (0,87–0,97). Nhóm do năm bài kia chọn không gây hại gì ở hai bài này (−0,01–0,00).
- Ở seed 2, ba trong tám cách hỏi cài sẵn bị bỏ vì học chưa đủ (`one.story`, `one.code`, `many.sym`). Quy tắc "ít nhất bốn bài" chỉ được ghi cho họ `reason`, nên E1, E2 ở seed 2 đạt theo chữ nhưng yếu.
- E4 trượt ở bảng chung. Giải thích có thể đúng, chưa kiểm tra: mỗi lớp chỉ có 80 nơ-ron cài thêm, nên nhóm ngẫu nhiên khớp số lượng hay trúng chính bảng đó.
- Dự đoán "E1–E4 đạt" sai.

### Chẩn đoán sau khi xem kết quả (khám phá, seed 3)

`everywhere_diagnose.py`. Tác hại trên bài suy luận:

| Nhóm 300 đơn vị | `order` | `hop` | `box` | `give` | `rule` | `elim` |
|---|---|---|---|---|---|---|
| Của chính bài, không loại gì | 1,01 | 1,03 | 1,04 | 1,02 | 1,01 | 0,99 |
| Của chính bài, loại đơn vị tra cứu (×10) | 0,02 | 0,01 | 0,03 | 0,04 | 0,97 | 0,86 |
| **Của bài tra cứu ghép cặp** | **1,01** | **1,03** | **1,04** | **1,02** | **1,00** | **0,96** |

Vậy thước đo không yếu; bước loại đơn vị tra cứu đã loại gần hết những gì bốn bài này dùng. Lấy 20.000 đơn vị thay vì 300 cũng chỉ được 0,04–0,15.

Khi không loại gì, nhóm chung (chọn bằng năm bài kia):

| Tác hại trên | Nhóm chung | Nhóm ngẫu nhiên cùng cỡ (3 lần) |
|---|---|---|
| Bài suy luận bị giấu | 0,79–0,93 | 0,19–0,61 |
| Bài tra cứu của nó | 0,75–0,88 | 0,18–0,46 |
| Kiến thức | 0,28–0,33 | 0,06–0,28 |

Tác hại gần như hoàn toàn do 113–125 đầu attention; 175–187 nơ-ron còn lại chỉ gây 0,04–0,10.

**Không dùng để kết luận "có lõi".** Khi không loại gì, phép đo này cũng cho `many` tới 0,68–1,00 ở seed 1, nên nó không phân biệt được chung với riêng.
