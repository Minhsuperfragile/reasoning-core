# Tiêu chí ghi trước khi chạy: transformer nhỏ (2026-12-25)

Viết trước khi huấn luyện bất kỳ model nào. Code: `run_tcore.py`, `tcore/`.

## Câu hỏi

Trên mạng một lớp ẩn, RCI nhận ra lõi cài bằng gradient (README mục 10, phần cuối). Ở transformer, nơi attention cũng học và có nhiều lớp, điều đó còn đúng không? Nếu đúng, transformer huấn luyện bình thường trông giống loại có lõi hay loại không có lõi?

## Thiết kế

- Model: transformer chỉ có decoder, 4 lớp, d = 256, 4 head, MLP SwiGLU 1024 nơ-ron mỗi lớp (4096 nơ-ron đo được). Tokenizer theo từ.
- Dữ liệu cố định cho mọi model: 5 kỹ năng (`order` xếp thứ tự, `hop` tra hai bước trong đoạn, `track` theo dõi đồ vật, `arith` cộng trừ, `count` đếm) và 400 câu kiến thức học thuộc (`fact`). Mỗi câu có 4 lựa chọn, đáp án là một token.
- Đáp án cân bằng ngay từ đầu: `order`, `hop`, `track` trả lời bằng tên hoặc nhãn số, mỗi loại một nửa; `arith`, `count` bằng chữ số hoặc số viết bằng chữ; kiến thức có cả ba loại.
- Câu thi của kỹ năng không bao giờ xuất hiện khi huấn luyện (khóa câu chia hết cho 5 sau khi băm). Câu kiến thức thì thi đúng các câu đã học, vì đó là định nghĩa của học thuộc.

| Loại | Nhóm P (25% đầu mỗi lớp) học từ | Phần còn lại học từ | Đáp án biết trước |
|---|---|---|---|
| `routed` | chỉ 5 kỹ năng | chỉ kiến thức | có lõi suy luận |
| `shared` | mọi thứ | không học (giữ nguyên lúc khởi tạo) | có phần dùng chung, nhưng không riêng cho suy luận |
| `split` | (không có P) mỗi kỹ năng 10% riêng mỗi lớp | chỉ kiến thức (50% cuối) | không có phần dùng chung |
| `plain` | mọi thứ | mọi thứ | không biết: đây là câu hỏi chính |

Chỉ nơ-ron MLP được điều hướng. Attention, embedding và norm học từ mọi câu, như ở model thật, nên attention có thể làm thay phần việc của P.

Huấn luyện: Adam không weight decay, lr 5e-4, batch 256, tối đa 40.000 bước. Dừng khi mọi bài đạt ≥ 0,98 trên câu kiểm định (seed 4242, khác câu thi seed 777) ở hai lần kiểm tra liên tiếp.

Đo: giống hệt Granite và OLMoE. κ bản cuối (cận trên, trung bình các kỹ năng, λ = 0) và năng lượng, cắt 12% mỗi vòng rồi chấm lại, mỗi lớp giữ tối thiểu 2%. Hiệu chỉnh: 256 câu mỗi kỹ năng nhìn thấy, lấy từ phần câu huấn luyện. 20 tập ngẫu nhiên khớp số lượng từng lớp. Ba điều kiện của "có lõi" như README mục 10.

## Kế hoạch chạy

1. **Thử, seed 0 và 1** (không dùng để kết luận): xem model có học được không và mất bao lâu. Sau bước này được sửa **huấn luyện** (số bước, lr, cỡ model) nhưng không sửa phép đo hay tiêu chí. Mọi lần sửa ghi vào cuối file này trước khi chấm.
2. **Chấm chính thức, seed 10–19**, cả bốn loại.
3. Model dưới 0,9 ở bất kỳ bài nào bị loại và báo số lượng. Nếu một loại bị loại quá 3/10, sửa huấn luyện trên seed 0–1 rồi chấm lại trên seed mới 20–29.

## Tiêu chí

Cỡ giữ chính là **25%**, bằng cỡ của P; 50% là phụ.

1. **Chỉ số đạt** nếu khi đưa đúng tập đã cài: `routed` được nhận "có lõi" ≥ 9/10; `shared`, `split`, `plain` ≤ 1/10 mỗi loại.
2. **Cách tìm đạt** (κ và năng lượng xét riêng, không cho biết P): `routed` ≥ 9/10; `shared`, `split` ≤ 1/10. Báo thêm tỷ lệ P nằm trong K (ngẫu nhiên: 0,25).
3. **Câu hỏi chính**, chỉ đọc khi 1 và 2 đạt với κ. So *kiến thức còn lại khi chỉ giữ K* (κ, giữ 25%) giữa `plain` và `routed`, khoảng tin cậy 95% Welch trên các seed:
   - cận trên của (`plain` − `routed`) dưới 0,10 → "`plain` tách bạch như lõi cài sẵn";
   - cận dưới trên 0 → "`plain` tách bạch kém hơn lõi cài sẵn";
   - còn lại → chưa phân định.
   Báo kèm số lần `plain` được tuyên bố "có lõi". Tham chiếu từ mạng một lớp ẩn: 0,57 so với 0,13.

**Cách đọc nếu trượt:**
- Nếu `routed` trượt tiêu chí 1 vì bỏ P không làm hỏng kỹ năng (attention hoặc phần còn lại làm thay), thì cách cài lõi hỏng chứ chưa phải phép đo hỏng. Báo như vậy và không đọc tiêu chí 3.
- Nếu `shared` hoặc `split` bị nhận nhầm, thì phép đo hỏng.

## Báo thêm, không có ngưỡng

- Kết quả theo loại đáp án (tên, chữ số, số viết bằng chữ), để biết K có thiên về con số không.
- Nếu còn thời gian: `routed` với độ rò 0,01; 0,1; 0,3 (`--leak`), seed 10–14, để biết lõi phải rõ đến mức nào thì phép đo mới thấy.

## Điểm yếu biết trước

- Model 4 lớp, bài tổng hợp. "Kiến thức" chỉ là 400 câu học thuộc, "suy luận" là bài trắc nghiệm ngắn.
- Attention không được điều hướng và không được đo.
- `shared` để 75% nơ-ron ở trạng thái ngẫu nhiên, khác model thật.
- Câu thi kiến thức trùng câu đã học; câu thi kỹ năng thì không.
