# Tiêu chí ghi trước khi chạy: transformer nhỏ (2026-12-25)

Viết trước khi huấn luyện bất kỳ model nào. Dữ liệu và cách huấn luyện đã sửa ba lần (một lần ngày 2026-12-25, hai lần ngày 2026-12-26). Hai lần đầu trước khi đo RCI trên bất kỳ model nào; lần thứ ba sau khi đã xem RCI của `plain` và `shared` ở seed 0–1. Xem "Các lần sửa" ở cuối. Code: `run_tcore.py`, `tcore/`.

## Câu hỏi

Trên mạng một lớp ẩn, RCI nhận ra lõi cài bằng gradient (README mục 10, phần cuối). Ở transformer, nơi attention cũng học và có nhiều lớp, điều đó còn đúng không? Nếu đúng, transformer huấn luyện bình thường trông giống loại có lõi hay loại không có lõi?

## Thiết kế

- Model: transformer chỉ có decoder, 4 lớp, d = 256, 4 head, vị trí kiểu RoPE, MLP SwiGLU 1024 nơ-ron mỗi lớp (4096 nơ-ron đo được). Tokenizer theo từ.
- Dữ liệu sinh ngẫu nhiên, cùng một nguồn cho mọi model: 6 kỹ năng (bảng dưới) và 312 kiến thức học thuộc (`fact`): 24 chủ thể, mỗi chủ thể 12 thuộc tính và một liên kết. Token đầu là tên bài, token cuối là thứ được hỏi. Đáp án là một token. Model không thấy 4 lựa chọn; chúng chỉ dùng để chấm.
- Đáp án không lệch về con số: `order`, `rule`, `track` trả lời bằng tên hoặc nhãn số; `hop` thêm loại "chủ thể"; `arith`, `count` bằng chữ số hoặc số viết bằng chữ; kiến thức có cả bốn loại.
- Câu thi của kỹ năng không bao giờ xuất hiện khi huấn luyện, **kể cả dưới cách viết khác** (khóa câu chia hết cho 5 sau khi băm). Khóa mô tả bài toán: bỏ qua thứ tự câu, chỗ trống, số hay chữ, và thứ tự các số hạng.
- Câu kiến thức thì thi đúng các kiến thức đã học, vì đó là định nghĩa của học thuộc.

| Kỹ năng | Câu hỏi | Độ sâu |
|---|---|---|
| `order` | chuỗi 6 phần tử bị xáo trộn, hỏi vị trí 2 đến 5 | – |
| `hop` | 10 cạnh xáo trộn (hai vòng, mỗi vòng 5 phần tử), đi k bước | k |
| `rule` | hai phép toán, mỗi phép có bảng ngẫu nhiên riêng cho từng câu; áp dụng k lần | k |
| `track` | "i j": đặt món i vào hộp j hoặc lên món j; 11 câu, câu sau về i thay câu trước; hỏi món q cuối cùng ở hộp nào | k |
| `arith` | một số, rồi k lần cộng hoặc trừ | k |
| `count` | một tên xuất hiện mấy lần trong 12 tên | – |

**Độ sâu.** Huấn luyện và câu thi chính dùng k = 1–2. Câu thi sâu dùng k = 3–4, chưa model nào thấy. Độ dài câu không đổi theo k, nhờ chỗ trống (`hop`, `rule`, `arith`) hoặc nhờ số câu cố định (`track`), nên trượt ở k = 3–4 không phải do câu dài hơn.

**Bảng 2×2.** Một nửa số câu kiến thức khi huấn luyện (24 liên kết) có dạng câu như `hop`, nhưng token đầu là `fact` và điểm xuất phát không có trong các cạnh, nên đáp án phải lấy từ trí nhớ. Nhờ vậy có bốn ô cùng bố cục, cùng độ dài, cùng loại đáp án:

| | 1 bước | 2 bước |
|---|---|---|
| **Dữ kiện trong đề** | tra cứu | suy luận |
| **Dữ kiện đã học thuộc** | nhớ | suy luận trên kiến thức (không bao giờ được huấn luyện) |

Ô cuối nhiều khả năng model không làm được. Nó không được đưa vào huấn luyện, vì khi đó gradient sẽ phải đi vào cả hai nhóm nơ-ron và lõi cài sẵn không còn rõ. Ô nào model gốc dưới 0,9 thì bỏ trống.

**Lối tắt.** `tests/test_shortcuts.py` thử 51 luật rẻ tiền (vế trái/phải, dừng sớm, món được nhắc nhiều nhất, thói quen vị trí học được…) và đòi mỗi luật đúng không quá 0,40; đoán mò là 0,25. Luật dừng sớm chỉ chấm ở câu từ 2 bước. Cao nhất hiện là 0,37, ở `rule`: áp dụng một hoán vị hai lần thường về lại chỗ cũ.

| Loại | Nhóm P (25% đầu mỗi lớp) học từ | Phần còn lại học từ | Đáp án biết trước |
|---|---|---|---|
| `routed` | chỉ 6 kỹ năng | chỉ kiến thức | có lõi suy luận |
| `shared` | mọi thứ | không học (giữ nguyên lúc khởi tạo) | có phần dùng chung, nhưng không riêng cho suy luận |
| `split` | (không có P) mỗi kỹ năng 10% riêng mỗi lớp | chỉ kiến thức (40% cuối) | không có phần dùng chung |
| `plain` | mọi thứ | mọi thứ | không biết: đây là câu hỏi chính |

Chỉ nơ-ron MLP được điều hướng. Attention, embedding và norm học từ mọi câu, như ở model thật, nên attention có thể làm thay phần việc của P.

Mức phạt nhiễu: khi huấn luyện, nơ-ron bị phạt theo năng lượng nó phát ra ở những câu mà nó không được học (hệ số 1, tính trên 1/4 số câu). Mức phạt chỉ sửa trọng số vào của chính nơ-ron đó. Với `plain` và `shared` nó bằng 0.

Huấn luyện: Adam không weight decay, lr 1e-3, batch 1024, tối đa 20.000 bước. Dừng khi mọi bài đạt ≥ 0,98 trên câu kiểm định (seed 4242, khác câu thi seed 777) ở hai lần kiểm tra liên tiếp.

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
4. **Được gọi tập tìm thấy là gì** (κ, giữ 25%, tập chọn khi giấu `hop`). Đo phần mất đi khi bỏ tập đó, trừ tập ngẫu nhiên, trên từng ô 2×2, rồi lấy hai hiệu trong từng model:
   - *nguồn* = (trong đề, 2 bước) − (học thuộc, 1 bước);
   - *số bước* = (trong đề, 2 bước) − (trong đề, 1 bước).

   Một hiệu "đạt" khi cận dưới của khoảng tin cậy 95% (t, trên các seed) lớn hơn 0.
   - Cả hai đạt → được gọi là "lõi suy luận".
   - Chỉ *nguồn* đạt → chỉ được gọi là "phần xử lý dữ kiện trong đề", kể cả khi tiêu chí 1–3 đạt.
   - *Nguồn* không đạt → không được gọi là phần riêng của suy luận.
   - Với mỗi hiệu, lấy ô mất ít hơn trong hai ô (chưa trừ ngẫu nhiên), rồi tính trung bình trên các model. Nếu số này từ 0,9 trở lên thì hiệu đó bão hòa: ghi "không phân định được".

   Tiêu chí này không dùng để xét phép đo đúng hay sai: `routed` cài lõi cho *mọi* câu kỹ năng, kể cả câu một bước, nên hiệu *số bước* của nó không có đáp án biết trước.

**Cách đọc nếu trượt:**
- Nếu `routed` trượt tiêu chí 1 vì bỏ P không làm hỏng kỹ năng (attention hoặc phần còn lại làm thay), thì cách cài lõi hỏng chứ chưa phải phép đo hỏng. Báo như vậy và không đọc tiêu chí 3.
- Nếu `shared` hoặc `split` bị nhận nhầm, thì phép đo hỏng.

## Báo thêm, không có ngưỡng

- Độ chính xác theo độ sâu 1–4. Độ sâu 3–4 **không** dùng để loại model hay để tuyên bố có lõi: model 4 lớp trả lời ngay bằng một token chỉ làm được số bước tính có hạn, nên trượt ở đó không chứng minh là học vẹt.
- Kết quả theo loại đáp án (tên, chữ số, số viết bằng chữ), để biết K có thiên về con số không.
- Nếu còn thời gian: `routed` với độ rò 0,01; 0,1; 0,3 (`--leak`), seed 10–14, để biết lõi phải rõ đến mức nào thì phép đo mới thấy.

## Điểm yếu biết trước

- Model 4 lớp, bài tổng hợp. "Kiến thức" chỉ là 312 câu học thuộc, "suy luận" là bài trắc nghiệm ngắn.
- Attention không được điều hướng và không được đo.
- `shared` để 75% nơ-ron ở trạng thái ngẫu nhiên, khác model thật.
- Câu thi kiến thức trùng câu đã học; câu thi kỹ năng thì không.
- "Nhiều bước" ở đây chỉ là hai bước, nên hiệu *số bước* là phép so giữa một và hai lần tra cứu.
- Định dạng câu được chọn vì model học được nó. Kết luận chỉ đúng cho định dạng này.
- `hop`, `rule`, `track` có thể dựa nhiều vào attention, là phần không được đo.
- Câu 2 bước khó hơn nên có thể dễ hỏng hơn trước mọi tác động. Trừ tập ngẫu nhiên chỉ khử được một phần.
- Danh sách lối tắt chỉ gồm những gì đã nghĩ ra.

- Ở `routed` và `split`, mức phạt nhiễu dạy từng nhóm im lặng ngoài phần việc của mình. Lõi cài sẵn vì thế rõ hơn lõi có thể tự hình thành, nên nhận ra được `routed` là điều kiện cần, chưa đủ, để tin kết quả ở `plain`.
- Trong bảng 2×2, hai hàng khác nhau cả ở token đầu (`hop` hoặc `fact`), nên hiệu *nguồn* có thể chứa một phần tác động của token này.

## Các lần sửa

**2026-12-25, trước khi huấn luyện bất kỳ model nào.** Lý do: bản dữ liệu đầu có lối tắt và rò rỉ. Ba dòng đầu đo trên 4.000 câu thi mỗi dạng; `track` và `count` thấy khi đọc code.

| Bài | Vấn đề | Cách sửa |
|---|---|---|
| `arith` | 81% câu thi có cùng bộ số trong phần được phép huấn luyện, chỉ khác số/chữ; 98% nếu tính cả đổi chỗ hai số cộng | khóa theo bộ số hạng; tối đa 3 phép tính |
| `order` | "first", "last" giải được 100% nhờ nhìn vế của dấu `>` | chỉ hỏi bốn vị trí giữa |
| `hop` | chọn phần tử chỉ nằm bên phải là đúng 50% | cạnh xếp thành vòng, phần tử nào cũng có ở cả hai vế |
| `track` | chỉ cần tìm lần nhắc cuối | chỗ mới phụ thuộc chỗ hiện tại của món khác |
| `count` | số 0 và 10–12 có trong lựa chọn nhưng không bao giờ là đáp án; độ dài câu thay đổi | lựa chọn 1–9, luôn 12 tên |

Thêm: kỹ năng `rule`, độ sâu, bảng 2×2, tiêu chí 4, test chống lối tắt. Vì có 6 kỹ năng nên ở `split` kiến thức còn 40% nơ-ron thay vì 50%. Tiêu chí 1–3, cách chọn tập và cỡ model không đổi.

**2026-12-26, sau lần chạy thử đầu, trước khi đo RCI trên bất kỳ model nào.** Lần chạy thử đầu (seed 0, bốn loại) bị dừng giữa chừng vì model không học được bốn bài tra cứu; không có số đo RCI nào từ nó. Kế hoạch chỉ cho sửa huấn luyện sau bước này, nhưng dữ liệu cũng phải sửa. Đây là một lần **lệch khỏi kế hoạch**. Phép đo, cỡ giữ và ngưỡng của tiêu chí 1–4 không đổi. Riêng ô "2–3 bước" thành "2 bước" theo độ sâu mới.

| Sửa | Lý do |
|---|---|
| Điều hướng chỉ chặn gradient ở trọng số nơ-ron, không chặn phần chảy ngược về attention và embedding | chặn cả hai làm `routed` và `split` không học được bài nào |
| RoPE thay vị trí học được; embedding khởi tạo với độ lệch chuẩn 1 | embedding nhỏ làm kiến thức kẹt ở 0,67 |
| Thứ được hỏi đứng cuối câu; bỏ `?`, `:`, `=`, `>` | token cuối giống nhau ở mọi câu làm phép tra cứu không hình thành |
| Bài tra cứu dùng 50 ký hiệu thay vì 240 | với 240, model vẫn đoán mò trong thời gian đã thử |
| Độ sâu 1–2, thi thêm 3–4 (trước: 1–3 và 4–5); vòng 5 phần tử thay vì 6 | độ sâu 3 học quá chậm |
| Mỗi chủ thể có 12 thuộc tính (trước: 1) | giữ đủ kiến thức khi chỉ còn 24 chủ thể |
| `track` thiết kế lại | bản cũ kẹt ở mức đoán mò, kể cả khi chạy riêng và rút còn 4 lần chuyển |
| `rule`: phép toán đầu tiên đứng sát điểm xuất phát | có lần model kẹt ở 0,60: nó bỏ qua phép toán được hỏi |
| lr 1e-3, batch 1024, tối đa 20.000 bước | batch 256 ở lr này học được hay không là may rủi |

Các lựa chọn trên chỉ dựa vào độ chính xác khi huấn luyện `plain` và `routed`, chưa dựa vào phép đo nào.

**2026-12-26, lần hai, sau khi đo thử seed 0–1.** Tám model đã được huấn luyện với bản sửa ở trên. `plain` và `shared` học được mọi bài (4/4 model). `routed` và `split` trượt cả bốn: bốn bài tra cứu vẫn đoán mò. Trọng số của `routed` phình to từ hàng chục đến hàng nghìn lần, vì mỗi nhóm gây nhiễu ở câu của nhóm kia rồi cả hai lấn át nhau. **RCI của `plain` và `shared` đã được xem trước lần sửa này**, còn của `routed` và `split` thì chưa có. Kết quả cũ nằm ở `results/tcore/trial_a/`.

| Sửa | Lý do |
|---|---|
| Thêm mức phạt nhiễu | không có nó, các nhóm lấn át nhau và phép tra cứu không hình thành |
| Câu liên kết đã học bắt đầu bằng `fact` thay vì `hop` | nhóm kiến thức không phân biệt được hai loại câu nên phát đáp án cả ở câu `hop` thật |

Đã thử mà không đủ khi dùng riêng: chặn trần độ lớn nơ-ron, chặn trần kèm eps 1e-5, weight decay 1, và mức phạt nhiễu mà không đổi token đầu. Các lựa chọn này chỉ dựa vào độ chính xác khi huấn luyện, không dựa vào RCI. Phép đo và ngưỡng của tiêu chí 1–4 không đổi.

**2026-12-26, kết quả chạy thử với bản cuối (seed 0–1), chưa sửa gì thêm.** Cả tám model học được. Đưa đúng tập đã cài: `routed` 2/2, ba loại kia 0/2. Tự tìm khi giữ 25%: κ nhận `routed` 0/2; năng lượng nhận `routed` 1/2 và nhận nhầm `split` 1/2. Hai seed không đủ để chấm, nhưng nếu giữ nguyên cách tìm thì tiêu chí 2 nhiều khả năng trượt, và tiêu chí 3 sẽ không được đọc. Mọi thay đổi ở cách tìm hoặc ở ba điều kiện sau thời điểm này là lệch khỏi kế hoạch (kế hoạch chỉ cho sửa huấn luyện), phải ghi ở đây và chấm trên seed chưa dùng.

**2026-12-26, phân tích thêm trên seed 0–1, sau khi thấy kết quả trên.** Chỉ để khám phá; tiêu chí 1–4, κ, năng lượng và cỡ giữ không đổi.

- **Thêm phép thử trùng nhau** (`run_tcore.py overlap`): bỏ vừa đủ nơ-ron để mất một nửa một kỹ năng, rồi xem kỹ năng khác mất bao nhiêu. Ô cần bỏ quá 10% nơ-ron (cỡ một nhóm riêng của `split`) thì không xét. Mức 10% này chọn sau khi đã xem số liệu. Chưa đặt ngưỡng.
- **Kết quả:** `routed` 0,15, `split` 0,03, cùng kỹ năng khác ký hiệu khoảng 0,97 (xếp hạng theo năng lượng). Xếp hạng bằng κ bị loại khỏi cách đọc này vì cho 0,36 ở `split`.
- **Hệ quả:** ô "có lõi suy luận" của `routed` trong bảng thiết kế nói quá. `routed` bảo đảm kỹ năng tách khỏi kiến thức, không bảo đảm các kỹ năng dùng chung nơ-ron. Tiêu chí 1 và 2 vì vậy không kiểm tra được phần "dùng chung" của tuyên bố, và cần một loại model có phần dùng chung thật trước khi chấm chính thức.
- **Đã thử, không dùng:** κ trừ λ lần điểm trên một nửa số kiến thức, với λ = 0,25; 0,5; 1, ở seed 0. Mọi mức đều làm `arith` bị giấu về mức đoán mò khi giữ 25% ở `routed`.

**2026-12-26, thử vùng cài hẹp, ghi trước khi có kết quả.** `routed` với P = 5% và 2,5% mỗi lớp (`--p`), seed 0. Mục đích: xem thu hẹp P có ép các kỹ năng dùng chung nơ-ron không, để có mẫu "có lõi dùng chung". Chỉ để khám phá, một seed mỗi cỡ. Cách đọc:

- *Học được:* mọi bài từ 0,9 trở lên.
- *Dùng chung:* phép thử trùng nhau, xếp hạng theo năng lượng, cho trung bình "kỹ năng khác" từ 0,5 trở lên, với ít nhất 5/10 ô xét được.
- *Đối chứng thêm:* P càng hẹp thì bỏ vài nơ-ron càng là bỏ một phần lớn của P, nên mọi bài có thể cùng hỏng dù mỗi bài có mạch riêng. Vì vậy so thêm với việc bỏ cùng số nơ-ron lấy ngẫu nhiên **trong P**. Nếu tập ngẫu nhiên trong P cũng làm hỏng các bài ngang tập được chọn, kết quả là "P quá chật", không phải bằng chứng về một lõi chung.
- Đạt cả ba thì mới đáng chạy thêm seed. Không đạt thì chuyển sang thiết kế các bài cần chung một phép tính.

**2026-12-26, kết quả vùng cài hẹp: không đạt.** Một seed (0) mỗi cỡ, đọc theo quy tắc ghi ở trên.

| P | Học được | Kỹ năng khác hỏng theo (năng lượng) | Ô xét được | Đạt |
|---|---|---|---|---|
| 5% | có (thấp nhất 0,99) | 0,10 | 4/10 | không |
| 2,5% | có (thấp nhất 0,96) | 0,15 | 3/10 | không |

- **Kỹ năng không dùng chung nơ-ron mà rời khỏi MLP.** Đóng băng toàn bộ nơ-ron MLP (đo thêm, không ghi trước): ở P = 2,5%, `track` chỉ mất 0,01, `rule` 0,15, `hop` 0,33, `order` 0,46; ở P = 5% lần lượt là 0,10; 0,38; 0,18; 0,96. Ở `plain` thì mọi bài mất từ 0,97 trở lên. Phần còn lại chỉ có attention, embedding và norm, nên các phép tra cứu đã chuyển sang đó.
- `arith` và `count` vẫn cần MLP (mất từ 0,94), nhưng mỗi bài dùng nơ-ron riêng: phá một bài làm kỹ năng khác mất trung bình 0,03–0,06.
- RCI của P giảm còn +0,10 và +0,04 nhưng vẫn đạt cả ba điều kiện. Vậy ba điều kiện có thể đạt cả khi không có phần dùng chung và khi phần lớn kỹ năng gần như không cần P.

**2026-12-26, hai bộ bài "cùng phép" và "khác phép", ghi trước khi huấn luyện.** `--suite same|diff`, `routed`, P = 25%, seed 0. Sáu bài, mỗi bài tìm hai chữ số a, b theo một cách riêng rồi trả lời T[a][b]:

| Bài | Cách tìm a, b |
|---|---|
| `look`, `back` | tra hai tên trong sáu cặp "tên số" hoặc "số tên" |
| `mix` | một số cho sẵn, một số phải tra |
| `both` | tra một tên và một chủ thể |
| `place` | hai vị trí trong dãy tám số |
| `pick` | tra một tên ra cả hai số |

- *Cùng phép:* sáu bài dùng chung một bảng T. *Khác phép:* mỗi bài một bảng. T là hình vuông Latin 10×10 ngẫu nhiên, nên biết một toán hạng không nói gì về đáp án. Câu hỏi của hai bộ giống hệt nhau, chỉ khác bảng.
- *Khác đề xuất ban đầu* (cộng, trừ, lấy số lớn hơn): trừ là cộng với số đối nên có thể tự dùng chung mạch, còn "số lớn hơn" luôn là một trong hai toán hạng.
- *Giới hạn:* bảng T được học thuộc (đủ 100 cặp khi huấn luyện); phần giữ lại để thi là câu hỏi bao quanh. Bộ "khác phép" phải nhớ gấp sáu lần số ô, nên có thể khó hơn. Đây là mẫu để kiểm tra thước đo, không phải mẫu của suy luận.

Cách đọc:

1. *Học được:* mọi bài từ 0,9.
2. *Cần MLP:* đóng băng toàn bộ MLP làm mỗi kỹ năng mất từ 0,9.
3. *Tách được:* phép thử trùng nhau (năng lượng, ít nhất 5/10 ô) cho "kỹ năng khác" từ 0,5 ở "cùng phép" và không quá 0,25 ở "khác phép".
4. Nếu 1–3 đạt: xem RCI của P. Nếu RCI cũng nhận "khác phép" là có lõi thì ba điều kiện không đủ, và phép thử trùng nhau phải thành điều kiện thứ tư.

Nếu "cùng phép" không đạt mục 3 thì model đã học mạch riêng cho từng bài dù phép tính là một. Một seed mỗi bộ, chỉ để khám phá.

**2026-12-26, kết quả hai bộ bài: chưa so được, vì "khác phép" không học được.** Một seed (0) mỗi bộ, đọc theo quy tắc ghi ở trên.

| | Cùng phép | Khác phép |
|---|---|---|
| 1. Học được | có (thấp nhất 0,99; 12.000 bước) | **không** (bốn bài 0,35–0,55, `pick` 0,70, `place` 1,00; hết 20.000 bước) |
| 2. Cần MLP | có (mất từ 0,97) | không xét |
| 3. Kỹ năng khác hỏng theo | 0,53, đủ 10/10 ô (cần từ 0,5) | không xét |
| 4. RCI của P | +0,97, trượt điều kiện 3 | không đo |

- **"Cùng phép" chỉ vừa đủ ngưỡng, vì phép tính được học hai lần** (đo thêm, không ghi trước). Các bài chia thành hai nhóm. Tập của `look`, `both` nằm chủ yếu ở lớp 4; phá chúng thì `mix`, `pick`, `place` chỉ mất 0,00–0,01. Tập của `mix`, `pick`, `place` nằm chủ yếu ở lớp 3. `back` ở giữa. Đối chứng: cùng số nơ-ron ngẫu nhiên trong P làm kỹ năng khác mất 0,01–0,19, so với 0,11–0,52 của tập được chọn.
- **RCI bác mẫu này ở điều kiện 3** dù bỏ P chỉ làm mất 0,09 kiến thức, so với 0,03 khi bỏ ngẫu nhiên. Điều kiện 3 không cho phép mức chênh nào, dù nhỏ.
- **"Khác phép" kẹt ở khâu tìm số, không phải ở bảng.** `place` học trọn bảng riêng sau 2.000 bước. Ở `mix`, đáp án sai luôn nằm đúng hàng của toán hạng cho sẵn, hoặc là do đổi chỗ hai toán hạng: model biết bảng nhưng không tra được số còn lại. Ở "cùng phép", các bài học nhờ bảng mà bài khác đã học trước.

**2026-12-26, thêm câu "cho thẳng hai số", ghi trước khi huấn luyện.** `--direct 0.2`, nhãn `routed-same-d0.2` và `routed-diff-d0.2`, seed 0, tối đa 20.000 bước. Khi huấn luyện, 20% câu của mỗi kỹ năng thay phần được hỏi bằng chính hai toán hạng a, b, để bảng được học trước khâu tra. Câu thi và câu dùng để chọn tập không có dạng này. Hai bộ vẫn giống nhau từng câu, trừ bảng. Cách đọc giữ nguyên mục 1–4 của lần trước.

Dự đoán có thể sai: ở `mix`, model đã biết bảng mà vẫn không tra được, nên học bảng sớm có thể không đủ. Nếu "khác phép" vẫn dưới 0,9 thì cách này hỏng và phải đổi cách khác, không nới ngưỡng.

**2026-12-26, soát thiết kế của RCI, ghi trước khi chạy.** `check_rci.py`, trên các model đã có (seed 0–1). Mỗi phép thử là một tình huống biết trước câu trả lời đúng:

| | Phép thử | RCI đúng thì | RCI sai nếu |
|---|---|---|---|
| A | `split`: đưa cho RCI hợp của cả sáu nhóm riêng | bác, vì không có gì dùng chung | nhận là có lõi |
| B | Điều kiện 3 với ít câu kiến thức hơn (20, 40, 80, 160, tất cả) | kết luận không đổi | càng ít câu càng dễ đạt |
| C | Thay cách tắt nơ-ron: trung bình, bằng 0, giá trị lấy từ câu khác | kết luận không đổi | kết luận đổi theo cách tắt |
| D | Thay dần nơ-ron của P bằng nơ-ron ngẫu nhiên cùng lớp (0, 10, 25, 50, 100%) | RCI giảm dần | không giảm, hoặc rơi hết ngay từ 10% |

A là lỗi về định nghĩa, B là lỗi về thống kê, C và D là lỗi về cách đo.

**2026-12-26, phép thử "dạy bài mới", ghi trước khi chạy.** Chạy thử trên `routed-same_0`. Bài thứ bảy chưa từng có khi huấn luyện: sáu cặp "tên số", hỏi "tên số" (số đầu phải tra, số sau cho sẵn). Khóa toàn bộ MLP, chỉ dạy attention và embedding của token tên bài. Bốn nhánh: (1) bảng T cũ; (2) bảng mới, chưa model nào thấy; (3) bảng cũ nhưng P bị đóng băng ở mức trung bình; (4) bảng cũ, đóng băng một tập ngẫu nhiên khớp số lượng từng lớp. Nếu P là phần tính dùng lại được thì (1) và (4) học nhanh, còn (2) và (3) chậm hơn rõ. Nếu (2) cũng nhanh thì attention tự học được bảng và phép thử này vô dụng.

*Kết quả:* vô dụng theo đúng quy tắc trên. Đạt 0,95 sau khoảng 600 bước ở (1) và (2), 400 ở (3), 200 ở (4): attention tự học thuộc được cả bảng lạ. *Sửa, ghi trước khi chạy lại:* chỉ dạy 40 trong 100 cặp (a, b), thi trên 60 cặp chưa dạy, đoán mò là 0,10. Học thuộc không giúp được ở 60 cặp đó. Nếu P là phần tính dùng lại được: (1) và (4) cao, (2) và (3) gần 0,10.

*Kết quả lần sửa* (`routed-same_0`, một cách chọn 40 cặp, 800 bước): (1) 0,51; (2) 0,01; (3) 0,00; (4) 0,85. Đúng dự đoán. Dưới 0,10 vì model trả lời bằng đáp án của cặp đã dạy, mà trong hình vuông Latin các đáp án đó thường bị loại. Hiệu giữa (1) và (4) chưa giải thích được; cần thêm cách chọn cặp để biết có phải dao động không.

*Chạy tiếp, ghi trước* (`check_rci.py E`): hai model `--direct 0.2`, ba cách chọn 40 cặp, 600 bước, bảng cũ là bảng của `mix`. Phép thử này hỏi "phép tính có dùng lại được cho bài mới không", khác với "các bài cũ có dùng chung không". Vì vậy "khác phép" cũng có thể đạt ở (1): bài mới có thể mượn mạch riêng của `mix`. Đối chứng âm là (2) và (3), không phải bộ "khác phép".

**2026-12-26, kết quả soát RCI** (phép thử A–D ở trên). A sai: hợp của sáu nhóm riêng đạt cả ba điều kiện, 2/2 seed. B sai: ở `plain_0`, điều kiện 3 đạt 67% số lần với 20 câu và 0% với 312 câu. C sai: RCI của cùng một P từ 0,22 đến 0,87 tùy cách tắt, và điều kiện 3 của `routed` đổi kết luận khi dùng giá trị từ câu khác. D đúng: RCI giảm dần ở cả hai seed; nhưng tuyên bố "có lõi" vẫn đứng khi một phần tư P đã là nơ-ron ngẫu nhiên (cả hai seed), và ở `routed_1` cả khi một nửa. Hệ quả: tiêu chí 1–2 của file này không đủ để tuyên bố "lõi dùng chung". Đề xuất: chưa chạy seed 10–19 khi chưa sửa tiêu chí.

**2026-12-26, kết quả `--direct 0.2`: hỏng.** Hết 20.000 bước, "khác phép" vẫn 0,29–0,59 ở năm bài tra số (`place` 1,00). "Cùng phép" cũng không đạt: `look` 0,67, `back` 0,34, `both` 0,58, trong khi lần trước không có câu này thì học xong sau 12.000 bước. Mục 2–4 không đọc. Vì cả hai model không đạt, `check_rci.py E` chạy ba cách chọn cặp trên `routed-same_0`.

*Chẩn đoán, ghi trước khi chạy:* nếu chỗ kẹt là khâu tra, thì thay câu "cho thẳng hai số" bằng câu "chỉ tra một số" (20%, đáp án là chính số tra được) phải giúp "khác phép" học. Chạy một lần, tối đa 6.000 bước. Đạt nếu `mix` từ 0,9 (hai lần trước dừng ở 0,48–0,65).

*Kết quả chẩn đoán:* đạt. Với câu "chỉ tra một số", "khác phép" học xong cả sáu bài sau 3.000 bước (mọi bài từ 0,996). Chỗ kẹt là khâu tra. `check_rci.py E` trên `routed-same_0`, ba cách chọn cặp: phép cũ 0,65 / 0,39 / 0,59; phép lạ 0,00 / 0,01 / 0,01; bỏ P 0,00 cả ba; bỏ ngẫu nhiên 0,68 / 0,68 / 0,62.

**2026-12-26, hai bộ bài với `--lookup 0.2`, ghi trước khi huấn luyện.** Nhãn `routed-same-l0.2`, `routed-diff-l0.2`, seed 0 và 1. Cách đọc: giữ nguyên mục 1–4 của hai bộ bài, xét từng seed. Thêm hai điều:

- *RCI đúng đến đâu:* ở "khác phép", vùng P chứa sáu bảng riêng. Nếu RCI của P đạt cả ba điều kiện thì đó là lần thứ hai nó nhận nhầm, trên model không dùng để nghĩ ra lời chê này.
- *Dạy bài mới* (`check_rci.py E`): cả hai bộ phải cho phép cũ cao hơn phép lạ và bỏ P thì về dưới 0,10. Bộ "khác phép" cũng được phép đạt, vì bài mới có thể mượn bảng của `mix`.

Giới hạn: khâu tra số giờ được dạy chung cho cả hai bộ, nên ở "khác phép" vẫn có một phần dùng chung là khâu tra. Nếu phần này nằm trong MLP thì con số trùng nhau của "khác phép" sẽ không về 0.

**2026-12-27, kết quả hai bộ bài với `--lookup 0.2`** (seed 0 / seed 1).

| | Cùng phép | Khác phép |
|---|---|---|
| 1. Học được (mọi bài từ 0,9) | đạt / đạt | đạt / đạt |
| 2. Cần MLP (mỗi kỹ năng mất từ 0,9) | đạt / đạt | đạt / đạt |
| 3. Kỹ năng khác hỏng theo | 0,65 với 4/10 ô / 0 ô: **không đạt** | 0,40 / 0,31: **không đạt** |
| RCI của P | +0,99 / +0,99, đủ ba điều kiện | +0,92 / +0,93, đủ ba điều kiện: **nhận nhầm** |
| Dạy bài mới, phép cũ | 1,00 / 0,99 | 0,01 / 0,02 |

- Mục 4 chỉ được đọc khi 1–3 đạt, nên không đọc. Dòng "RCI đúng đến đâu" được ghi riêng và đọc được: RCI nhận nhầm ở cả hai seed, kể cả với tập do κ và năng lượng tự tìm (giữ 25%).
- Phép thử trùng nhau trượt cả hai phía, nên chưa dùng được làm điều kiện thứ tư như đã dự tính.
- Dự đoán "cả hai bộ phải cho phép cũ cao hơn phép lạ" sai ở "khác phép". Đo thêm, không ghi trước: chép token `mix` sang token của bài mới vẫn chỉ 0,01–0,08.
- Việc phép thử này tách được hai bộ là quan sát sau khi chạy, không phải tiêu chí ghi trước. Muốn dùng nó thì phải ghi tiêu chí rồi thử trên seed mới.

## Tiêu chí cho phép thử "dạy bài mới" (2026-12-27, ghi trước khi huấn luyện)

**Câu hỏi.** (1) Phép thử này có đáng tin không? (2) Nếu có, transformer huấn luyện bình thường có tự tạo ra một phép tính dùng lại được không?

**Model.** Seed 2 và 3, `--lookup 0.2`, tối đa 20.000 bước, năm loại, tổng cộng 10 model:

| Nhãn | Bảng phép tính | Gradient |
|---|---|---|
| `routed-same` | sáu bài chung một bảng | P chỉ học kỹ năng |
| `routed-half` | `look`, `mix`, `place` chung một bảng; `back`, `both`, `pick` bảng riêng | P chỉ học kỹ năng |
| `routed-diff` | mỗi bài một bảng | P chỉ học kỹ năng |
| `plain-same`, `plain-diff` | như trên | mọi nơ-ron học mọi thứ |

**Phép đo** (`check_rci.py F`). Bài thứ bảy như phần E: khóa MLP, dạy 40/100 cặp trong 600 bước, thi 60 cặp chưa dạy, trung bình ba cách chọn cặp; đoán mò 0,10. Thử với *mọi* bảng khác nhau của bộ bài và một bảng lạ. Rồi, với bảng của `mix`, tắt một phần MLP từ đầu đến cuối: K, tập ngẫu nhiên khớp số lượng từng lớp, mọi thứ trừ K, toàn bộ MLP. K là 25% nơ-ron do năng lượng chọn từ cả sáu bài, **không dùng P**, nên quy trình giống nhau ở mọi loại.

**Gọi tên:** từ 0,80 là "dùng lại được"; không quá 0,20 là "không"; ở giữa là "một phần". Lượt nào không học được chính các cặp đã dạy (dưới 0,90) khi MLP còn nguyên thì không đọc.

**Tiêu chí.** Model dưới 0,9 ở bất kỳ bài nào bị loại và báo ra.

1. *Đối chứng dương:* `routed-same` cho bảng cũ từ 0,80 và bảng lạ không quá 0,20, cả hai seed.
2. *Đối chứng âm:* `routed-diff` cho cả sáu bảng không quá 0,20, cả hai seed.
3. *Dùng chung một phần:* ở `routed-half`, bảng chung hơn mọi bảng riêng ít nhất 0,50, cả hai seed.
4. *Định vị:* ở `routed-same`, bỏ K thì không quá 0,20, bỏ ngẫu nhiên thì từ 0,80, cả hai seed.

Phép thử **đạt** nếu 1 và 2 đạt. Trượt 3 nghĩa là nó chỉ nhận ra dùng chung hoàn toàn. Trượt 4 nghĩa là nó trả lời được "có hay không" nhưng không chỉ ra được ở đâu.

5. *Câu hỏi chính*, chỉ đọc khi 1 và 2 đạt, và khi bảng lạ ở `plain` không quá 0,20: `plain-same` và `plain-diff` được gọi tên theo ngưỡng trên, từng seed. Hai seed cho hai tên khác nhau thì ghi "chưa rõ".
6. *Có phải lõi không*, chỉ đọc khi `plain-same` là "dùng lại được": gọi là "lõi dùng lại được, nằm trong K" nếu bỏ K thì không quá 0,20, bỏ ngẫu nhiên thì từ 0,80, và phần kiến thức mất thêm so với bỏ ngẫu nhiên có cận trên 95% dưới 0,10 (thay cho điều kiện 3 cũ, vốn coi thiếu bằng chứng là đạt).

RCI cũng được đo để xem nó có nhận nhầm `routed-diff` lần nữa không; không dùng để quyết định.

**Dự đoán.** 1, 2, 4 đạt. 3 đạt, nhưng ít chắc hơn. `plain-same` dùng lại được, vì ở đây học một bảng rẻ hơn học sáu bảng; tôi không chắc K tách được khỏi kiến thức, vì ở `plain` trước đây các tập tìm được đều hại kiến thức.

**Giới hạn biết trước.** Bài mới giống `mix` nhất, mà ở `routed-half` thì `mix` thuộc nhóm bảng chung, nên bảng chung có thể thắng nhờ giống dạng. Đối chứng cho việc đó là bảng của `mix` ở `routed-diff`. "Phép tính" là một bảng học thuộc, không phải suy luận. Hai seed chỉ đủ để loại các kết quả không lặp lại.

### Kết quả seed 2 và 3 (2026-12-27): phép thử TRƯỢT

Cả 10 model học được mọi bài (thấp nhất 0,99), không model nào bị loại. Mọi lượt đều học được các cặp đã dạy (từ 0,996). Số dưới đây là trung bình ba cách chọn cặp, seed 2 / seed 3.

| Tiêu chí | Cần | Được | |
|---|---|---|---|
| 1. `routed-same`, bảng cũ | ≥ 0,80 | 1,00 / 1,00 | đạt |
| 1. `routed-same`, bảng lạ | ≤ 0,20 | 0,05 / 0,00 | đạt |
| 2. `routed-diff`, bảng cao nhất trong sáu bảng | ≤ 0,20 | **0,98 / 0,98** (đều là `pick`) | **trượt** |
| 3. `routed-half`, bảng chung trừ bảng riêng cao nhất | ≥ 0,50 | **+0,20 / −0,44** (đều là `back`) | **trượt** |
| 4. `routed-same`, bỏ K | ≤ 0,20 | 0,00 / 0,00 | đạt |
| 4. `routed-same`, bỏ ngẫu nhiên | ≥ 0,80 | 1,00 / 0,99 | đạt |

Từng bảng của `routed-diff`: `look` 0,04 / 0,18; `back` 0,04 / 0,28; `mix` 0,01 / 0,01; `both` 0,07 / 0,19; `place` 0,31 / 0,10; `pick` 0,98 / 0,98; bảng lạ 0,00 / 0,01. Của `routed-half`: bảng chung 0,99 / 0,55; `back` 0,80 / 0,99; `both` 0,44 / 0,48; `pick` 0,02 / 0,18; bảng lạ 0,01 / 0,01.

**Vì trượt 2 nên không đọc mục 5 và 6: câu hỏi chính chưa có câu trả lời.** Số của `plain` ghi lại cho đủ, không dùng để kết luận. `plain-same`: bảng cũ 1,00 / 1,00, bảng lạ 0,01 / 0,02, bỏ K 0,87 / 0,19, bỏ ngẫu nhiên 1,00 / 0,98, cận trên phần kiến thức mất thêm 0,04 / 0,06. `plain-diff`: `pick` 0,98 / 0,99, `place` 0,52 / 0,05, bốn bảng còn lại không quá 0,08.

**Vì sao trượt.** Đối chứng âm được đặt sai. Bảng lạ luôn gần 0, nên phép thử vẫn cho biết trong MLP có sẵn bảng đó và bài mới với tới được. Nhưng bài mới mượn được cả bảng *riêng* của một bài. "Có phần dùng lại được" vì vậy không có nghĩa là "các bài cũ dùng chung phần đó".

**Dự đoán:** đúng ở 1 và 4, sai ở 2 và 3.

**RCI lại nhận nhầm.** Tập P của `routed-diff` được gọi là lõi ở cả hai seed (RCI 0,93 / 0,92, đủ ba điều kiện). Ở model huấn luyện bình thường, tập 25% do κ và năng lượng chọn được gọi là lõi trong `plain-diff`, nơi mỗi bài một bảng (RCI 0,21 / 0,10 và 0,32 / 0,14), nhưng không được trong `plain-same`, nơi có một bảng chung (trượt điều kiện kiến thức).

**Soát lại seed 0 và 1** (sau khi biết kết quả, chỉ để sửa kết luận cũ). Trước đây ở `routed-diff` chỉ thử bảng của `mix`. Thử đủ sáu bảng: seed 0 mượn được `pick` (0,99); seed 1 mượn được `pick` 0,97, `back` 0,99, `look` 0,96 và `both` 0,94. Vậy "phép thử tách được hai bộ" ở seed 0 và 1 chỉ là do chọn đúng một trong số ít bảng không mượn được.

### Thử nháp phép đo thay thế: "sửa một bài, xem bài khác có đổi theo" (2026-12-27, chưa có tiêu chí)

Khóa attention và embedding, dạy MLP trả lời *một* bài theo bảng lạ trong 300 bước, rồi hỏi năm bài kia. Số ghi là tỷ lệ bài kia trả lời theo bảng lạ; nếu bài kia không đổi thì tỷ lệ này là 0,07–0,15 do hai bảng tình cờ trùng ô. Mỗi model sáu lượt sửa, một lần chạy, script nháp chưa nằm trong repo. Chưa chạy trên `plain`, để dành cho lần có tiêu chí.

| Cặp bài | Seed | Tỷ lệ đổi theo |
|---|---|---|
| `routed-diff`, mọi cặp (bảng riêng) | 0 / 1 | cao nhất 0,28 / 0,18 |
| `routed-half`, mọi cặp khác bảng | 2 / 3 | cao nhất 0,33 / 0,27 |
| `routed-half`, `look` và `mix` (chung bảng) | 2 / 3 | 0,98–1,00 / 0,65–0,94 |
| `routed-half`, `place` với `look`, `mix` (chung bảng) | 2 / 3 | 0,22–0,39 / 0,15–0,46 |
| `routed-same`, giữa `look`, `back`, `mix`, `both` | 0 / 1 | 0,59–1,00 / 0,79–1,00 |
| `routed-same`, các cặp có `place` hoặc `pick` | 0 / 1 | 0,11–0,90 / 0,15–0,75 |

Tỷ lệ cao chỉ thấy ở các cặp chung bảng. Chiều ngược lại không đúng: `place` có cùng bảng mà phần lớn không đổi theo. Có thể model học bảng đó thành nhiều bản, cũng có thể phép sửa đi đường vòng; chưa phân biệt được. Vì vậy "chung bảng" trong dữ liệu không bảo đảm "chung phép tính" trong model, và bộ `same` không chắc là đối chứng dương cho cả sáu bài. Kết quả còn phụ thuộc chiều sửa và số bước sửa.

## Tiêu chí cho phép quét cỡ (2026-12-27, ghi sau kết quả phần F, trước mọi số đo ở cỡ dưới 25% trên seed 2 và 3)

**Câu hỏi.** Một phép tính dùng lại được cho bài mới chiếm bao nhiêu phần trăm nơ-ron MLP?

**Phép này không trả lời được gì.** Phần F đã trượt: bài mới mượn được cả bảng riêng của một bài. Vì vậy cỡ đo ở đây là cỡ của *một phép tính mà bài mới với tới được*, **không được gọi là cỡ của "lõi dùng chung"**, kể cả khi mọi tiêu chí dưới đây đều đạt. Muốn nói "dùng chung" thì phải có một phép thử khác đạt trước. Mục 5 và 6 của phần F vẫn không được đọc.

**Đã thấy gì trước khi ghi.**

- Seed 2 và 3, chỉ ở cỡ 25% (phần F, seed 2 / seed 3). `routed-same`: chỉ còn K 1,00 / 0,99, bỏ K 0,00 / 0,00. `plain-same`: chỉ còn K 1,00 / 1,00, bỏ K 0,87 / 0,19. Vì vậy "cỡ cần" của `plain-same` seed 2 gần như chắc chắn là "trên 25%"; đó không phải dự đoán.
- `routed-same` seed 0 và 1, đo thăm dò ở các cỡ nhỏ (seed 0 / seed 1; 2% và mọi tập ngẫu nhiên, bỏ K: một lượt; còn lại hai lượt). Chỉ còn K: 1,00 / 0,99 ở 10%, 0,99 / 0,96 ở 5%, 0,50 / 0,35 ở 2%. Chỉ còn ngẫu nhiên: 0,31 / 0,14 ở 10%, 0,07 / 0,00 ở 5%. Bỏ K 10%: 0,54 / 0,03. Các ngưỡng dưới đây được chọn sau khi thấy những số này, nên seed 0 và 1 không dùng để chấm.

**Phép đo** (`check_rci.py F --sizes`, kết quả ghi riêng ở `F_sizes_*.json`). K là 25, 15, 10, 5, 2% nơ-ron do năng lượng chọn từ cả sáu bài, không dùng P, cắt dần nên tập nhỏ nằm trong tập lớn. Khác phần F một điểm: bỏ mức tối thiểu 2% mỗi lớp, vì ở cỡ 2% chính mức đó sẽ quyết định tập được chọn. Bài mới, 40 cặp, 600 bước và ba cách chọn cặp như phần F, luôn dùng bảng của `mix`. Mỗi cỡ có bốn nhánh: chỉ còn K, chỉ còn tập ngẫu nhiên, bỏ K, bỏ tập ngẫu nhiên. Tập ngẫu nhiên khớp số lượng từng lớp.

**Model.** `routed-same` và `plain-same`, seed 2 và 3. Chỉ đọc model nào ở phần F có bảng của `mix` từ 0,80 và bảng lạ không quá 0,20 khi MLP còn nguyên; cả bốn model đều đạt. Không chạy trên `routed-diff` và `plain-diff`, vì ở đó bài mới không mượn được bảng của `mix`.

**Hai con số, đọc riêng từng model** (hàm `read_sizes`):

- *Cỡ đủ:* cỡ nhỏ nhất mà chỉ còn K thì bài mới đạt từ 0,80, ở cỡ đó và mọi cỡ lớn hơn. Riêng tại cỡ đó, K phải hơn tập ngẫu nhiên ít nhất 0,50.
- *Cỡ cần:* cỡ nhỏ nhất mà bỏ K thì bài mới không quá 0,20, ở cỡ đó và mọi cỡ lớn hơn. Riêng tại cỡ đó, bỏ tập ngẫu nhiên phải còn từ 0,80.

Không cỡ nào đạt thì ghi "không tìm thấy trong 2–25%". Báo thành khoảng giữa hai mức đo, ví dụ "đủ ở 5%, chưa đủ ở 2%", không báo một con số lẻ.

**Tiêu chí.**

1. *Đối chứng:* `routed-same` có cỡ đủ không quá 10% và cỡ cần không quá 25%, cả hai seed. Trượt thì không đọc mục 2 và 3.
2. *Câu hỏi chính:* cỡ đủ của `plain-same`. Hai seed bằng nhau hoặc lệch một mức thì báo khoảng chung; lệch hơn, hoặc chỉ một seed có số, thì ghi "chưa rõ".
3. *Có gọn không:* `plain-same` được ghi là "gọn như model cài sẵn" nếu cỡ đủ ở cả hai seed không lớn hơn cỡ đủ lớn nhất của `routed-same`.

**Báo thêm, không có ngưỡng:** cỡ cần của `plain-same`; số nơ-ron ở từng lớp; sáu bài cũ và kiến thức ở mỗi cỡ, cả bốn nhánh (0 là đoán mò, 1 là như model gốc).

**Dự đoán.** 1 đạt, cỡ đủ của `routed-same` là 5%. Cỡ đủ của `plain-same` lớn hơn, 10–15%, nên 3 trượt.

**Giới hạn biết trước.**

- Phần trăm tính trên 4096 nơ-ron MLP (74% tham số). Attention và embedding luôn còn nguyên, và attention được dạy thêm trong phép thử, nên K không phải một model chạy độc lập.
- K được xếp hạng cho cả sáu bài, không riêng cho bảng của `mix`. Cỡ đủ vì vậy là cận trên: có thể có tập nhỏ hơn mà cách chọn này bỏ sót.
- Bỏ K mà bài mới vẫn làm được có thể vì model giữ nhiều bản của bảng, chứ không phải vì K không chứa bảng.
- Bảng lạ không được thử lại ở từng cỡ. Ở `routed-same` seed 0 và 1, chỉ còn K 10% thì bảng lạ đạt 0,00 (một lượt).
- Hai seed, một bài mới, một bảng học thuộc. Không suy ra được cho Granite hay OLMoE.

## Tiêu chí cho phép thử "sửa một bài" (2026-12-27, ghi trước khi huấn luyện seed 4 và 5)

**Câu hỏi.** (1) Phép thử này có nhận ra đúng các bài dùng chung phép tính không? (2) Nếu có, transformer huấn luyện bình thường có tự dùng chung một phép tính cho nhiều bài không?

**Phép đo** (`check_rci.py G`). Khóa mọi thứ trừ trọng số MLP, dạy *một* bài trả lời theo bảng lạ trong 300 bước, rồi hỏi mọi bài. "Đổi theo" là tỷ lệ trả lời theo bảng lạ, chỉ tính ở ô mà bảng lạ khác bảng của bài đó, nên bài không bị ảnh hưởng được 0. **Điểm của một cặp là số nhỏ hơn trong hai chiều sửa.** Từ 0,50 là "dùng chung", không quá 0,30 là "không thấy dùng chung", ở giữa là "không rõ".

**Model.** Seed 4 và 5, `--lookup 0.2`, tối đa 20.000 bước, năm loại, tổng cộng 10 model: `routed-diff`, `split-same`, `plain-same`, `plain-half`, `plain-diff`. Đổi so với lượt trước: bỏ `routed-same` và `routed-half`, vì không biết chắc bài nào dùng chung trong đó; thêm `split-same` (có cách kiểm tra độc lập) và `plain-half` (trong cùng một model có cả cặp chung bảng lẫn cặp khác bảng). RCI không đo lại.

**Nháp trước khi ghi tiêu chí** (đã xem kết quả, không dùng để kết luận; chưa chạy trên model `plain` nào):

| Model nháp | Chắc chắn chung: sửa `pick`, hỏi bài mới | Cặp khác bảng, cao nhất | Cặp cùng bảng |
|---|---|---|---|
| `routed-diff` 0 / 1 | 0,96 / 0,99 | 0,09 / 0,01 | – |
| `routed-half` 2 / 3 | không đọc: bài mới không học được bảng `pick` | 0,11 / 0,10 | `look`–`mix` 0,98 / 0,59; hai cặp có `place` ≤ 0,18 |
| `routed-same` 0 / 1 | – | – | giữa `look`, `back`, `mix`, `both` 0,46–1,00 / 0,75–1,00; cặp có `place` hoặc `pick` ≤ 0,25 |
| `split-same` 0 | – | – | hai nhóm: `look`, `back`, `both` 1,00 và `mix`, `place`, `pick` 0,94–0,99; giữa hai nhóm ≤ 0,24 |

- *Giả định của tôi về `split-same` sai.* Tôi tưởng mỗi bài một nhóm nơ-ron thì tách hẳn. Chỉ giữ nhóm của một bài rồi hỏi các bài kia (không sửa trọng số nào) cho thấy đúng hai nhóm mà phép thử tìm ra: chỉ giữ nhóm của `back` thì `look` và `both` vẫn đúng 0,76 và 0,75. Vì vậy `split-same` được dùng làm phép kiểm tra độc lập, không làm đối chứng âm.
- Đã kiểm lại `split_0` và `split_1` cũ (sáu dạng bài khác nhau): tắt nhóm của một bài chỉ hỏng chính bài đó, trừ `order` còn 0,66 khi tắt nhóm của `count`. Kết luận A của phần soát RCI vẫn giữ.
- *Vì sao lấy số nhỏ hơn.* Ở `split-same`, sửa `place` khiến `look` đổi theo 0,66 dù chúng không cần nơ-ron của nhau; chiều ngược lại chỉ 0,19. Cái giá: cách này có thể bỏ sót dùng chung thật (bài mới và `pick` ở `routed-diff_1`: 0,99 và 0,34).

**Tiêu chí.** Model bị loại và báo ra nếu trước khi sửa có bài nào dưới 0,90 (chấm trên cả 10 chữ số), hoặc sau khi sửa chính bài được sửa dưới 0,90.

1. *Đối chứng dương*, `routed-diff`, cả hai seed: sửa `pick` thì bài mới đổi theo từ 0,80, và sửa bất kỳ bài nào trong năm bài kia thì bài mới đổi theo không quá 0,20. Chỉ đọc khi bài mới đúng từ 0,80 trên các cặp chưa dạy.
2. *Đối chứng âm*, `routed-diff`, cả hai seed: cả 15 cặp không quá 0,20.
3. *Kiểm tra độc lập*, `split-same`: lấy một cặp "dùng chung" và một cặp "không thấy dùng chung" bất kỳ, cặp đầu phải giữ được nhiều đáp án hơn khi chỉ còn nhóm nơ-ron của bài kia, trong ít nhất 90% số phép so sánh. Seed nào có dưới 3 cặp ở một phía thì không đọc được.

Phép thử **đạt** nếu 1 và 2 đạt và 3 không trượt ở seed nào. Nếu 3 không đọc được ở cả hai seed thì ghi rõ là đạt mà thiếu kiểm tra độc lập.

4. *Điều kiện để đọc model thường*, cả hai seed: `plain-diff` đạt 1 và 2; 12 cặp khác bảng của `plain-half` không quá 0,20.
5. *Câu hỏi chính*, chỉ đọc khi phép thử đạt và 4 đạt. Nối các cặp "dùng chung" của `plain-same` thành nhóm (nối bắc cầu). Cả sáu bài một nhóm: "một phép tính chung". Có ít nhất một cặp nhưng không đủ sáu: "nhiều bản". Không cặp nào: "không thấy dùng chung". Hai seed cho hai tên khác nhau thì ghi "chưa rõ".
6. *Trong cùng một model*, `plain-half`: ít nhất một trong ba cặp chung bảng "dùng chung", cả hai seed.

**Dự đoán.** 1, 2, 3, 4 đạt. `plain-same`: "nhiều bản", vì cả `routed-same` lẫn `split-same` đều ra như vậy; không chắc hai seed giống nhau. `plain-half`: `look`–`mix` dùng chung.

**Giới hạn biết trước.** Điểm thấp không chứng minh là tách riêng: phép sửa có thể đi đường vòng. "Phép tính" vẫn là một bảng học thuộc. Phép thử trả lời "có dùng chung không", không trả lời "có tách khỏi kiến thức không"; điểm câu hỏi kiến thức sau khi sửa chỉ được ghi lại. Ngưỡng 0,50 và 0,30 chọn sau khi xem nháp. Hai seed chỉ đủ để loại các kết quả không lặp lại.

### Kết quả seed 4 và 5 (2026-12-27): phép thử ĐẠT, nhưng câu hỏi chính chưa được đọc

Không model nào bị loại: trước khi sửa, bài thấp nhất đúng 0,97; bài được sửa học bảng lạ từ 0,98.

| Tiêu chí | Cần | Seed 4 / seed 5 | |
|---|---|---|---|
| 1. `routed-diff`: bài mới học được bảng `pick` | ≥ 0,80 để đọc | 0,93 / 0,95 | đọc được |
| 1. sửa `pick`, bài mới đổi theo | ≥ 0,80 | 0,87 / 0,94 | đạt |
| 1. sửa bài khác, bài mới đổi theo (cao nhất) | ≤ 0,20 | 0,04 / 0,02 | đạt |
| 2. `routed-diff`: cặp cao nhất trong 15 cặp | ≤ 0,20 | 0,07 / 0,02 | đạt |
| 3. `split-same`: khớp với kiểm tra độc lập | ≥ 90% | 100% / 98% | đạt |
| 4. `plain-diff`: bài mới học được bảng `pick` | ≥ 0,80 để đọc | 0,94 / **0,27** | **seed 5 không đọc được** |
| 4. `plain-diff`: sửa `pick` / sửa bài khác | ≥ 0,80 / ≤ 0,20 | 0,97 / 0,03; seed 5 không đọc | seed 4 đạt |
| 4. `plain-diff`: cặp cao nhất | ≤ 0,20 | 0,05 / 0,15 | đạt |
| 4. `plain-half`: cặp khác bảng cao nhất | ≤ 0,20 | 0,08 / 0,11 | đạt |
| 6. `plain-half`: cặp chung bảng cao nhất (`look`–`mix`) | ≥ 0,50 | 0,69 / 0,52 | đạt |

**Phép thử đạt** (1, 2, 3 đạt ở cả hai seed). **Mục 4 không đủ:** ở `plain-diff_5`, bài mới không mượn được bảng `pick`, nên thiếu đối chứng dương. Vì vậy theo đúng tiêu chí thì *không đọc mục 5*. Mục 6 đạt về số, nhưng cũng là số của model thường nên chịu cùng dè dặt.

**Số của `plain-same`, chỉ để tham khảo.** Hai seed cho cùng một hình: `look`, `back`, `mix`, `both` thành một nhóm (các cặp 0,82–1,00 / 0,90–1,00); mọi cặp có `place` hoặc `pick` không quá 0,24 / 0,28. Nếu được đọc thì tên là "nhiều bản" ở cả hai seed. Sửa `look` vẫn khiến `place` đổi theo 0,69 và `pick` 0,74 ở seed 4, nhưng sửa ngược lại chỉ 0,05 và 0,23. Điểm câu hỏi kiến thức sau khi sửa từ 0,99 ở mọi model.

**Đối chứng thiếu bảo vệ điều gì.** Nó cho biết phép thử có bỏ sót dùng chung trong model thường không. Nó không liên quan đến nhận nhầm; phần đó do mục 2 và các cặp khác bảng lo, và đều đạt. Vì vậy chỗ yếu nhất là câu "`place` và `pick` tách riêng".

**Dự đoán:** đúng ở 1, 2, 3 và 6; sai ở 4. `split-same` lại ra đúng hai nhóm của lần nháp.

## Chạy lại câu hỏi chính, seed 6 và 7 (2026-12-27, ghi trước khi huấn luyện)

**Vì sao đối chứng hỏng.** Mỗi model cho bài mới mượn những bảng khác nhau. `plain-diff_4` chỉ cho mượn `pick`; `plain-diff_5` cho mượn `back` (1,00), `both`, `look`, `place`, nhưng không cho mượn `pick`. Dạy lâu gấp ba không giúp được (0,33).

**Thay đổi duy nhất ở phép đo.** Bài mới thử lần lượt mọi bảng khác nhau của bộ bài. Lấy bảng nó làm đúng nhất trên các cặp chưa dạy (gọi là bảng nguồn). Việc chọn xảy ra trước khi sửa bất kỳ bài nào. Nháp trên `plain-diff_5`: bảng nguồn `back`, sửa `back` thì bài mới đổi theo 0,97, sửa bài khác thì không quá 0,08.

**Model.** Seed 6 và 7, `plain-same` và `plain-diff`, `--lookup 0.2`, tối đa 20.000 bước. Quy tắc loại model, cách tính điểm và các ngưỡng giữ nguyên như seed 4 và 5.

**Tiêu chí,** cả hai seed:

1. *Đối chứng dương*, `plain-diff`: sửa bài có bảng nguồn thì bài mới đổi theo từ 0,80; sửa bất kỳ bài nào khác thì không quá 0,20. Chỉ đọc khi bài mới đúng từ 0,80 trên các cặp chưa dạy.
2. *Đối chứng âm*, `plain-diff`: cả 15 cặp không quá 0,20.
3. *Câu hỏi chính*, chỉ đọc khi 1 và 2 đạt: gọi tên `plain-same` như mục 5 trước đây ("một phép tính chung", "nhiều bản", "không thấy dùng chung"; hai tên khác nhau thì "chưa rõ").
4. *Nhóm có lặp lại không*, chỉ đọc khi 3 là "nhiều bản": nhóm lớn nhất là đúng `look`, `back`, `mix`, `both` ở cả hai seed.

Chỉ seed 6 và 7 được tính. Seed 4 và 5 là lý do đặt mục 4, nên không cộng vào.

**Dự đoán.** 1 và 2 đạt; 3 là "nhiều bản"; 4 đạt, ít chắc hơn.

### Kết quả seed 6 và 7 (2026-12-27): câu hỏi chính được đọc, tên là "nhiều bản"

Không model nào bị loại: trước khi sửa, bài thấp nhất đúng 0,96; bài được sửa học bảng lạ từ 0,96.

| Tiêu chí | Cần | Seed 6 / seed 7 | |
|---|---|---|---|
| 1. `plain-diff`: bài mới học được bảng nguồn | ≥ 0,80 để đọc | 0,99 (`pick`) / 1,00 (`back`) | đọc được |
| 1. sửa bài có bảng nguồn, bài mới đổi theo | ≥ 0,80 | 0,98 / 0,99 | đạt |
| 1. sửa bài khác, bài mới đổi theo (cao nhất) | ≤ 0,20 | 0,02 / 0,07 | đạt |
| 2. `plain-diff`: cặp cao nhất | ≤ 0,20 | 0,07 / 0,02 | đạt |
| 3. `plain-same`: tên | hai seed giống nhau | "nhiều bản" / "nhiều bản" | **"nhiều bản"** |
| 4. nhóm lớn nhất là `look`, `back`, `mix`, `both` | cả hai seed | `look`, `back`, `both` ở cả hai | **trượt** |

Điểm các cặp của `plain-same`, seed 6 / seed 7:

| Cặp | Điểm |
|---|---|
| giữa `look`, `back`, `both` | 0,91–1,00 / 0,94–1,00 |
| `mix` với ba bài đó | 0,41–0,48 / 0,38–0,47 ("không rõ") |
| `mix`–`place` | 0,54 / 0,19 |
| `place` với `look`, `back`, `both` | ≤ 0,09 / ≤ 0,17 |
| mọi cặp có `pick` | ≤ 0,09 / ≤ 0,06 |

**Kết luận.** Transformer huấn luyện bình thường tự dùng chung phép tính cho một phần các bài, nhưng không cho cả sáu bài, dù cả sáu dùng cùng một bảng. Phần lặp lại là `look`, `back`, `both`. `mix` dao động: ở seed 4 và 5 (không tính) nó vào nhóm với 0,82 trở lên, ở đây chỉ 0,38–0,48.

**Chưa biết.** (1) Vì sao chia như vậy. `look`, `back`, `both` đều hỏi bằng hai tên và phải tra cả hai số, còn `mix` cho sẵn một số, `place` hỏi theo vị trí, `pick` chỉ hỏi một tên; đây là giả thuyết sau khi xem kết quả. (2) Điểm thấp có thể do phép sửa đi đường vòng, nên "nhiều bản" là tên theo tiêu chí, chưa phải bằng chứng đã tìm thấy từng bản. (3) Phần dùng chung có tách khỏi kiến thức không.

**Dự đoán:** đúng ở 1, 2, 3; sai ở 4.

## Nháp "sửa một bài" trên Granite 3.1 dense 2B instruct (2026-12-27, không có tiêu chí ghi trước, chỉ để xem có khả thi)

**Cách làm** (`edit_granite.py`). "Bài" là một phép tính (cộng, nhân) trong một cách hỏi (ký hiệu, chữ, kể chuyện, code), trên 64 cặp chữ số 2–9. Dạy một bài theo bảng lạ (số có hai chữ số, khác cả tổng lẫn tích), 80 bước. Chỉ MLP được đổi, bằng thay đổi hạng thấp (16) chứ không phải toàn bộ trọng số như ở model nhỏ. Câu thi dùng lời văn khác câu dạy. Lời dẫn hệ thống để rỗng, vì lời dẫn mặc định chứa ngày hôm nay.

**Các lần sửa trong lúc nháp.** (1) Dạy riêng một bài: mọi câu có hai chữ số đều theo bảng lạ, kể cả phép kia và "số lớn hơn" (≥ 0,95), thủ đô còn 0,00–0,38. (2) Thêm câu neo: trong cùng cách hỏi, phép kia, "số lớn hơn" và một nửa số thủ đô phải giữ đáp án cũ. Không nói gì về các cách hỏi khác. (3) Phép trừ và "số nhỏ hơn" không được neo, dùng làm bài dò. (4) Lượt đổi vai: neo phép trừ thay cho phép kia.

**Kết quả,** phần câu trả lời theo bảng lạ, thấp nhất–cao nhất:

| Bài được đo | Neo phép kia: sửa cộng (4 phép sửa) | Neo phép kia: sửa nhân (4 phép sửa) | Neo phép trừ: sửa cộng (2) | Neo phép trừ: sửa nhân (2) |
|---|---|---|---|---|
| cùng phép tính, cách hỏi khác | 0,88–1,00 | 0,67–0,98 | 0,89–0,98 | 0,86–0,97 |
| phép tính được neo, cách hỏi khác | 0,00–0,09 | 0,00–0,12 | 0,00 | 0,00–0,14 |
| phép tính không được nhắc tới | trừ 0,04–0,93 | trừ 0,00–0,32 | **nhân 0,89–0,97** | **cộng 0,19–0,59** |

Đối chứng `zib` (toán tử mới, dạy với MLP bị khóa): `zib` = cộng thì đổi theo khi sửa cộng (1,00), không theo khi sửa nhân (0,07). `zib` = nhân thì theo cả khi sửa nhân (0,93) lẫn khi sửa cộng (0,93): **đối chứng âm hỏng**. Bước dạy `zib` cũng làm hỏng một số bài cũ.

**Đọc.** Phép sửa học "mọi phép tính, trừ những phép được neo". Vì vậy các cách hỏi khác của phép cộng đổi theo **không** cho thấy chúng dùng chung một phép tính. Phép thử này chưa dùng được trên Granite.

**Điều duy nhất còn đọc được, vẫn là khám phá:** ranh giới dạy trong một cách hỏi được giữ ở cách hỏi khác. Ví dụ neo "5 - 3" thì "five minus three" và bài kể chuyện cũng gần như không theo bảng lạ. Vậy Granite nhận ra phép tính theo cách không phụ thuộc cách hỏi. Đó là *nhận ra* phép tính, chưa phải *tính* bằng cùng một chỗ.

## Nháp "thay tín hiệu" trên model nhỏ (2026-12-27, không có tiêu chí ghi trước)

**Vì sao.** "Sửa một bài" không dùng được trên Granite: phép sửa lan sang mọi phép tính không được neo. Cách này không đổi trọng số (`swap.py`).

**Cách đo.** Ở token cuối, trung bình hoạt động của một nơ-ron theo 100 cặp (a, b) tách thành bốn phần vuông góc: theo a, theo b, theo đáp án, và phần còn lại là theo *cặp*. Tách được vì bảng là hình vuông Latin. Mỗi bài lấy 10% nơ-ron ghi nhiều "phần cặp" nhất vào dòng tín hiệu (tính trên cả bốn lớp; hầu hết rơi vào lớp 3 và 4). Hai số: "đổi theo" và "giống mã", định nghĩa ở README mục 13. Lấy chiều nhỏ hơn trong hai chiều.

**Các bẫy gặp phải, theo thứ tự.**

1. Chọn nơ-ron theo *tỉ lệ* phần cặp: ra gần hết lớp 3 và 4, và mọi cặp cùng bảng được 1,00, kể cả hai cụm tách riêng của `split-same`. Đổi sang chọn theo *lượng* đóng góp.
2. Mượn tín hiệu của cùng cặp số: nơ-ron im lặng ở bài cho mượn không phá được đáp án vì còn đường dự phòng, nên cặp khác cụm vẫn 0,71–0,84. Đổi sang mượn cặp số *khác* và đếm câu trả lời theo cặp được mượn.
3. "Đổi theo" cao chưa phải là chung: ở `plain-diff`, bài đích trả lời theo *bảng của bài cho mượn* (0,74 trung bình ở seed 4). Cùng nơ-ron, khác mã. Vì vậy thêm "giống mã".

Các bước chỉnh trên dùng `split-same` seed 0, 4, 5, `plain-diff_4`, `plain-half_4`, `plain-same` seed 4 và 6. Những model còn lại chỉ được đo sau khi cách đo đã cố định.

**Kết quả** ở cỡ 10%: bảng trong README mục 13. Giống mã theo cỡ tập:

| | 5% | 10% | 15% |
|---|---|---|---|
| `split-same`, cùng cụm | 0,92–0,99 | 0,91–0,99 | 0,90–0,99 |
| `split-same`, khác cụm | 0,06–0,27 | 0,06–0,27 | 0,07–0,26 |
| `plain-half`, cùng bảng | 0,86–0,97 | 0,84–0,97 | 0,83–0,97 |
| `plain-half` và `plain-diff`, khác bảng | −0,01–0,47 | −0,01–0,48 | 0,00–0,51 |
| `plain-same` | 0,79–1,00 | 0,77–1,00 | 0,76–1,00 |

"Đổi theo" phụ thuộc cỡ tập nhiều hơn: `split-same` khác cụm lên tới 0,64 ở 15%, và `plain-same` xuống tới 0,29 ở 5%, vì tập quá nhỏ chưa đủ đổi đáp án.

**Mâu thuẫn với phần seed 6 và 7.** Ở đó `plain-same` được gọi tên "nhiều bản" theo tiêu chí ghi trước. Kết quả ấy giữ nguyên như đã ghi, nhưng cách hiểu "không phải một phép tính chung" nay không còn đứng vững: cả 60 cặp ở seed 4–7 đều giống mã và đổi theo. Giới hạn đã ghi khi đó ("điểm thấp có thể do phép sửa đi đường vòng") là giải thích hợp lý nhất, chưa kiểm tra trực tiếp.

**Chưa loại trừ.** Không có model nào biết chắc là có *hai mã riêng cho cùng một bảng trên cùng nơ-ron*, nên chưa thử được trường hợp đó. Để kết luận chính thức cần seed mới và ngưỡng ghi trước.

## Xác nhận phép "thay tín hiệu", seed 8 và 9 (2026-12-27, ghi trước khi huấn luyện)

**Vì sao.** Bản nháp cho kết quả ngược với một kết luận có tiêu chí ghi trước (seed 6 và 7), nên cần seed mới và ngưỡng ghi trước.

**Phép đo.** `swap.py` giữ nguyên như bản nháp: 10% nơ-ron, 16 câu mỗi cặp số, lấy chiều nhỏ hơn. Khác biệt duy nhất: ở `plain-diff`, bảng nguồn của bài mới được chọn bằng cách thử mọi bảng và lấy bảng bài mới làm đúng nhất (như phần G ở seed 6 và 7), trước khi đo thay tín hiệu.

**Gọi tên một cặp bài.**

- "Dùng chung": giống mã **và** đổi theo đều từ 0,65.
- "Không dùng chung": giống mã **hoặc** đổi theo không quá 0,50.
- Còn lại: "không rõ".

Trong bản nháp, cặp biết trước là chung có số thấp nhất 0,82; cặp biết trước là riêng luôn có ít nhất một số không quá 0,34.

**Model.** `plain-same`, `plain-diff`, `split-same`, seed 8 và 9, `--lookup 0.2`, tối đa 20.000 bước. Loại model nếu có bài nào đúng dưới 0,90 ở token chữ số cao nhất. Loại thì ghi lại, không thay seed.

**Tiêu chí,** cả hai seed:

1. *Đối chứng dương*, `plain-diff`: bài mới và bài cho mượn được gọi là "dùng chung". Chỉ đọc khi bài mới đúng từ 0,80 trên các cặp chưa dạy.
2. *Đối chứng âm*, `plain-diff`: không cặp nào trong 15 cặp, và không cặp nào giữa bài mới với năm bài kia, được gọi là "dùng chung".
3. *Cùng bảng nhưng riêng*, `split-same`: so với kiểm tra độc lập (chỉ giữ nhóm nơ-ron của một bài, `private` trong `check_rci.py`; lấy chiều lớn hơn; từ 0,50 là chung). Tên khớp ở ít nhất 90% số cặp; "không rõ" tính là không khớp. Chỉ đọc khi kiểm tra độc lập cho cả cặp chung lẫn cặp riêng.
4. *Câu hỏi chính*, `plain-same`, chỉ đọc khi 1, 2, 3 đạt: "một phép tính chung" nếu cả 15 cặp được gọi là "dùng chung"; "nhiều bản" nếu có ít nhất một cặp "không dùng chung"; còn lại là "không rõ". Hai seed khác tên thì "chưa rõ".

**Dự đoán.** Cả bốn đạt; 4 ra "một phép tính chung". Ít chắc nhất: cặp có `pick`.

**Huấn luyện thêm trong cùng lượt,** cho câu hỏi "phần chung có tách khỏi kiến thức không": `routed-same` và `shared-same`, seed 8 và 9, cùng hai model nháp ở seed 4. Tiêu chí cho câu hỏi đó được ghi riêng, trước khi đo bất kỳ model nào ở seed 8 và 9.

### Bổ sung trước khi đo seed 8 và 9 (2026-12-27)

Ghi khi seed 8 và 9 chưa có số đo nào ngoài độ chính xác lúc huấn luyện. Code: `confirm.py`. Ngưỡng đặt theo bản nháp trên `plain-same` 4–7, `plain-diff_4`, `routed-same_0`, `_1`, `split-same` 0, 4, 5.

**Sửa tiêu chí 3.** Kiểm tra độc lập được đọc theo *cụm* (nối các cặp từ 0,50, như ở phần G) thay vì theo từng cặp. Lý do: ở các seed cũ, mỗi model có 1–2 cặp cùng cụm mà điểm trực tiếp dưới 0,50, dù cả hai cùng nối với bài thứ ba. Phần còn lại giữ nguyên.

**Tiêu chí 5: phần chung có tách khỏi kiến thức không?** K là 10% nơ-ron ghép hai số nhiều nhất, gộp sáu bài. F là 10% nơ-ron thay đổi nhiều nhất giữa các câu kiến thức. "Đổi cùng loại": ở token cuối, tập nơ-ron nhận giá trị từ một câu khác *cùng loại*. Nếu kiến thức không dùng K thì giá trị của K không nói gì về câu kiến thức đang hỏi, nên đổi đi không mất gì. "Mất" là phần câu đang đúng trở thành sai, đáp án phải đứng đầu trên toàn bộ từ vựng.

- (a) Đổi K: mỗi bài mất từ 0,60.
- (b) Đổi K: kiến thức mất không quá 0,10, tính theo *cận trên 95%*. Ít câu hỏi hơn thì khó đạt hơn, để tránh lỗi B của RCI.
- (c) Đổi F: kiến thức mất từ 0,35 và mỗi bài mất không quá 0,15. Phần này cũng cho biết câu kiến thức có đủ nhạy không.
- (d) Cách tắt khác, để tránh lỗi C của RCI: giữ 30% ở giá trị trung bình. Mỗi bài mất từ 0,70; kiến thức mất hơn tập ngẫu nhiên không quá 0,10 (cận trên 95%); tập ngẫu nhiên làm mất không quá 0,15 kiến thức.

*Đối chứng:* `routed-same` phải đạt (a) và (b), vì kỹ năng và kiến thức được tách do cách dựng. `split-same`: đổi tập của một bài phải làm bài cùng cụm mất từ 0,50, bài khác cụm mất dưới 0,50, đúng ở ít nhất 90% số cặp có hướng. Chỉ đọc `plain-same` khi hai đối chứng đạt.

*Tên cho `plain-same`:* "tách hai chiều" nếu đạt cả bốn; "tách một chiều" nếu chỉ thiếu (c); còn lại "chưa tách". Cả hai seed phải cùng tên.

**Tiêu chí 6: vì sao phần G ra "nhiều bản"?** Dạy một bài theo bảng lạ nhưng chỉ cho đổi trọng số *đầu ra* của 10% nơ-ron của bài đó, nên phép sửa không thể nhận ra đang ở bài nào bằng cách đọc thêm đầu vào. "Lan" là phần bài khác theo bảng lạ, chia cho phần của bài được sửa. Chỉ đọc khi bài được sửa theo bảng lạ từ 0,50.

- Đối chứng: lan giữa các bài khác bảng (`plain-diff`) và khác cụm (`split-same`) không quá 0,10.
- `plain-same`: sửa `look` lan sang cả năm bài kia, mỗi bài từ 0,40. Nếu đạt thì "nhiều bản" ở phần G là do phép sửa đi đường vòng.

`shared-same`, `plain-diff` ở tiêu chí 5, câu "chỉ tra một số" và chiều sửa từ `pick`: chỉ báo số, không có ngưỡng.

**Dự đoán.** 5: "tách hai chiều". 6: đạt nếu đọc được; ở seed 7 bài được sửa không học nổi bảng lạ (≤ 0,26), nên có thể một seed không đọc được. Trong bản nháp `pick` luôn yếu nhất: sửa `pick` chỉ lan sang bài khác 0,16–0,51.

## Phép "thay tín hiệu" trên model thật (2026-12-27)

Code: `swap_real.py`. **Nháp trên OLMo-2 1B Instruct**, sau đó **xác nhận trên Granite 3.1 2B Instruct**. Mọi lựa chọn dưới đây được chỉnh trên OLMo-2. Khi ghi phần này, Granite chưa được đo bằng phép này lần nào.

**Vì sao nháp trên OLMo-2.** Nó viết một số bằng một token, giống model nhỏ. Granite viết từng chữ số; ở đó câu hỏi cho sẵn mọi chữ số trừ chữ số cuối ("Answer: 1" cho đáp án 12), và phép đo đặt ở chữ số cuối.

**Khác với model nhỏ.** (1) Tổng và tích không phải hình vuông Latin, nên phần cặp là phần còn lại sau khi khớp tốt nhất theo a, b và đáp án cùng lúc. (2) Tập nơ-ron là 0,3% thay vì 10%. (3) Nhóm "tính toán" C bỏ ra 0,1% nơ-ron mà *câu kiến thức có đáp án là số* dùng nhiều nhất. Không bỏ thì trên OLMo-2 câu loại này mất 0,44. Việc bỏ dựa trên một nửa số câu, việc thi dùng nửa còn lại, rồi đổi vai hai nửa. (4) Nhóm "kiến thức số" N bỏ ra 0,3% nơ-ron có phần cặp lớn nhất.

**Tiêu chí cho Granite.** Một lần chạy, seed 0, không chỉnh gì thêm. Bài nào đúng dưới 0,90 thì ghi rõ.

- **R1.** Bốn cách hỏi phép cộng: mọi cặp "dùng chung" (giống mã và đổi theo đều từ 0,65, như model nhỏ). Tương tự cho phép nhân, đọc riêng.
- **R2.** Cộng với nhân: không cặp nào "dùng chung".
- **R3.** Câu chép đáp án có sẵn với bất kỳ phép tính nào: không cặp nào "dùng chung".
- **R4.** *Tách khỏi kiến thức.* Đổi C bằng giá trị từ câu cùng loại: mỗi bài cộng, nhân mất từ 0,60; phép trừ, vốn không dùng để chọn C, cũng mất từ 0,60; kiến thức số và thủ đô mất không quá 0,20 (cận trên 95%). Giữ C ở giá trị trung bình: cộng và nhân mất trung bình từ 0,50; kiến thức mất không quá 0,30 (cận trên 95%).
- **R5.** *Chiều ngược lại.* Đổi N: kiến thức số mất từ 0,20; mỗi phép cộng, nhân, trừ mất không quá 0,10.
- **R6.** *Có phải lõi cho mọi suy luận không?* Đổi C ở các bài không phải phép tính (thứ tự, luật, loại trừ, tra cứu, hai bước, hộp, đưa đồ). Chỉ đọc bài mà model đúng từ 0,60 và tắt cả MLP ở token cuối làm mất từ 0,30; cần ít nhất hai bài. "Chỉ cho số học" nếu không bài nào mất quá 0,20; "lõi cho tất cả" nếu bài nào cũng mất từ 0,50; còn lại "một phần". Bài đếm và bài số lớn nhất chỉ báo số.

**Dự đoán.** R1 cộng đạt, nhân "không rõ" (trên OLMo-2 giống mã của nhân chỉ 0,58–0,76); R2, R3, R4, R5 đạt; R6 "chỉ cho số học" hoặc không đọc được. Ít chắc nhất: R4 phần kiến thức số, vì Granite viết từng chữ số.

### Kết quả trên Granite (2026-12-27): đạt một phần

| Tiêu chí | Cần | Kết quả | |
|---|---|---|---|
| R1 bốn cách hỏi phép cộng | mọi cặp chung | giống mã 0,71–0,91; đổi theo từ 0,91 | **đạt** |
| R1 bốn cách hỏi phép nhân | mọi cặp chung | giống mã 0,21–0,57; đổi theo từ 0,95 | **"nhiều bản"** |
| R2 cộng với nhân | không cặp nào chung | giống mã ≤ 0,03; đổi theo ≤ 0,03 | **đạt** |
| R3 câu chép đáp án | không cặp nào chung với phép tính | giống mã ≤ 0,19 | **đạt** |
| R4 đổi C: cộng, nhân / trừ | ≥ 0,60 | 0,80–0,84 / 0,84–0,88 | **đạt** |
| R4 đổi C: kiến thức số / thủ đô, cận trên | ≤ 0,20 | 0,30 (trung bình 0,23) / 0,05 | **trượt** |
| R4 giữ C ở trung bình: cộng và nhân | ≥ 0,50 | 0,29 | **trượt** |
| R5 đổi N: kiến thức số / phép tính | ≥ 0,20 / ≤ 0,10 | 0,41 / ≤ 0,08 | **đạt** |
| R6 | ít nhất hai bài đọc được | chỉ `lookup` | **không đọc được** |

Theo tiêu chí, Granite **chưa** cho thấy phần tính toán tách khỏi kiến thức về số. Dự đoán đúng ở R1 cộng, R2, R3, R5; sai ở R1 nhân ("nhiều bản" thay vì "không rõ") và R4.

**Khám phá sau khi xem kết quả.** (1) Quét mức loại nơ-ron của kiến thức số khỏi C (`swap_real.py MODEL --what sweep --name sweep`). Loại 0,5% thay vì 0,1%: trên Granite cộng mất 0,70–0,75, trừ 0,85, kiến thức số 0,04; trên OLMo-2 là 0,89–0,94, 0,87 và 0,04. Phép nhân tụt nhiều hơn ở cả hai: 0,36–0,44 và 0,67–0,75. (2) Giữ C ở trung bình hầu như không phá được Granite ở mọi mức. Vậy trên Granite, tín hiệu của C *lái* được đáp án nhưng không phải nơi *duy nhất* có đáp án. (3) R6 hỏng do lỗi câu hỏi: phần mở đầu "Answer: " có dấu cách thừa làm hỏng bài có đáp án là chữ. Đã sửa thành "Answer:" cho các bài đó.

## Xác nhận trên model thứ ba: Qwen3.5 0.8B (2026-12-27, ghi trước khi đo)

Mức loại 0,5% được chọn sau khi xem Granite, nên cần model mới. Trước khi ghi phần này, trên Qwen chỉ mới đo tỉ lệ trả lời đúng (mọi phép tính từ 0,97) và việc ghép câu theo lô có làm lệch kết quả không. Chạy một lần: `swap_real.py qwen --drop .005 --name confirm`.

- **Q1.** Bốn cách hỏi phép cộng: mọi cặp "dùng chung". Phép nhân: chỉ báo tên.
- **Q2, Q3.** Như R2, R3.
- **Q4.** Đổi C: mỗi bài cộng và trừ mất từ 0,60; kiến thức số và thủ đô mất không quá 0,20 (cận trên 95%).
- **Q5.** Như R5.
- **Q6.** *Phép nhân gần kiến thức hơn:* khi đổi C, nhân mất trung bình ít hơn cộng ít nhất 0,10.
- **Q7.** Như R6, với câu hỏi đã sửa. Thêm một điều kiện cho "chỉ cho số học": bài được đọc phải còn mất từ 0,30 khi tắt cả MLP, như R6 đã ghi.
- Giữ C ở trung bình: chỉ báo số, vì đã biết trượt ở Granite.

Q7 cũng được đo lại trên OLMo-2 và Granite với câu hỏi đã sửa, C giữ mức loại 0,5%; ở đó chỉ là mô tả.

**Dự đoán.** Q1–Q6 đạt; Q7 "chỉ cho số học".

## Chạy lại trên model nhỏ, seed 20 và 21 (2026-12-27, ghi trước khi huấn luyện)

**Vì sao.** Ở seed 8, tiêu chí 3 trượt: tên khớp 12/15 cặp (80%, cần 90%). Theo luật, tiêu chí 4 và 5 ở seed 8 và 9 vì vậy **không được đọc**, dù mọi tiêu chí khác ở seed 8 đạt. Khi ghi phần này seed 9 chưa được đo.

Ba cặp không khớp là `mix` với `look`, `back`, `both`. Phép thay tín hiệu gọi chúng là "không rõ" (0,52–0,56). Kiểm tra độc lập cũng cho điểm lưng chừng (0,24–0,38), trong khi cặp chung được 0,63–0,72 và cặp riêng không quá 0,14. Không cặp nào bị gọi ngược. Tiêu chí cũ coi mọi cặp chỉ có thể là chung hẳn hoặc riêng hẳn.

**Tiêu chí 3 mới.** Theo kiểm tra độc lập (chiều lớn hơn): từ 0,50 hoặc nối qua bài thứ ba là *chung*; dưới 0,20 và khác cụm là *riêng*; còn lại là *lưng chừng*, không chấm. Trong các cặp chấm được: tên khớp ít nhất 90%, và không cặp nào bị gọi ngược. Cần ít nhất một cặp chung và ba cặp riêng.

Đối chứng cụm ở tiêu chí 5 cũng bỏ cặp lưng chừng theo cùng cách. **Mọi thứ khác giữ nguyên**: phép đo, ngưỡng, tiêu chí 1, 2, 4, 5, 6. Model: `plain-same`, `plain-diff`, `split-same`, `routed-same`, seed 20 và 21. Thêm `shared-same` làm đối chứng âm cho tiêu chí 5: phép đo phải *không* gọi nó là tách, tức (b) trượt. Ở seed 8 kiến thức của nó mất 0,54.

**Dự đoán.** Mọi tiêu chí đạt.

### Kết quả seed 8 và 9 (2026-12-27): tiêu chí 3 trượt, nên câu hỏi chính không được đọc

| Tiêu chí | Cần | Seed 8 / seed 9 | |
|---|---|---|---|
| 1. bài mới với bài cho mượn | "dùng chung" | có / có | đạt |
| 2. khác bảng | không cặp nào "dùng chung" | 0 / 0 trong 15 cặp | đạt |
| 3. `split-same`, khớp với kiểm tra độc lập | ≥ 90% | 80% / 67% | **trượt** |
| 4. `plain-same` | chỉ đọc khi 1, 2, 3 đạt | (15/15 cặp "dùng chung" ở cả hai) | **không đọc** |
| 5. đối chứng `routed-same`, `split-same` | đạt | đạt / đạt | đạt |
| 5. `plain-same` | bốn phần | đạt cả bốn / đạt cả bốn | "tách hai chiều" |
| 6. đối chứng: lan cao nhất ngoài cụm | ≤ 0,10 | 0,06 / 0,07 | đạt |
| 6. `plain-same`: sửa đầu ra của `look`, lan thấp nhất | ≥ 0,40 | 0,65 / 0,61 (`pick`) | đạt |

Ở cả hai seed, chỗ lệch là bài `mix` của `split-same`: nó chỉ chung một phần với `look`, `back`, `both`. Seed 9 được đo sau khi tiêu chí 3 mới đã ghi; nó vẫn được chấm theo luật cũ.

Số chi tiết của `plain-same`: đổi K, mỗi bài mất 0,79–0,88, kiến thức mất 0,016 / 0,016 (cận trên 0,029 / 0,029); đổi F, kiến thức mất 0,45 / 0,48, mỗi bài không quá 0,04. `shared-same`: đổi K, kiến thức mất 0,54 / 0,46, nên phép đo có thể trả lời "không tách".

### Kết quả trên Qwen3.5 0.8B (2026-12-27): không xác nhận được

| Tiêu chí | Kết quả | |
|---|---|---|
| Q1 bốn cách hỏi phép cộng | giống mã 0,69–0,85; đổi theo thấp nhất 0,53: "không rõ" (nhân: "nhiều bản") | **trượt** |
| Q2, Q3 | không cặp nào "dùng chung" | đạt |
| Q4 đổi C: cộng / trừ | 0,07–0,38 / 0,02–0,80, cần ≥ 0,60 | **trượt** |
| Q4 kiến thức số / thủ đô, cận trên | 0,13 / 0,03 | đạt, nhưng vô nghĩa vì C không phá được phép tính |
| Q5 đổi N: kiến thức số / phép tính | 0,38 / tới 0,18, cần ≤ 0,10 | **trượt** |
| Q6 nhân mất ít hơn cộng | 0,09 so với 0,20 | đạt sát nút |
| Q7 | "chỉ cho số học" | không đáng tin, cùng lý do như Q4 |

Đổi *toàn bộ* MLP ở token cuối chỉ làm phép cộng mất 0,59–0,68 (OLMo-2: 0,91–0,96; Granite: 0,89–0,90). Nên ở Qwen một phần đáp án có vẻ đến token cuối bằng đường khác, và phép đo tại một token không đủ. Đây là cách hiểu sau khi xem kết quả. Không chỉnh thêm trên Qwen.

### Đo lại các bài suy luận với câu hỏi đã sửa (mô tả, mức loại 0,5%)

Granite đúng 0,95–1,00 ở bảy bài không phải số học. Đổi C: cộng mất 0,64–0,75, trừ 0,80–0,86, nhân 0,36–0,44, kiến thức số 0,04, thủ đô 0,00; bảy bài kia không quá 0,02. Nhưng tắt cả MLP ở token cuối cũng chỉ làm sáu trong bảy bài mất 0,13–0,25 (`lookup` 0,93), nên theo R6 vẫn không đọc được tên. OLMo-2 chỉ đúng 0,50–0,71 ở sáu bài, nên không rõ hơn.

### Kết quả seed 20 và 21 (2026-12-28): mỗi seed trượt một đối chứng ở `split-same`

| Tiêu chí | Seed 20 / seed 21 | |
|---|---|---|
| 1. bài mới với bài cho mượn | đạt / đạt | đạt |
| 2. khác bảng | 0 / 0 trong 15 cặp | đạt |
| 3. `split-same` khớp kiểm tra độc lập (luật mới) | đạt / **trượt**: `look`–`mix` bị gọi ngược | **trượt** |
| 4. `plain-same` | (15/15 cặp "dùng chung" ở cả hai) | **không đọc** |
| 5. đối chứng cụm ở `split-same` | **trượt** / đạt | **trượt** |
| 5. đối chứng `routed-same` tách, `shared-same` không tách | đạt / đạt | đạt |
| 5. `plain-same` | đạt cả bốn phần / đạt cả bốn phần | **không đọc** vì đối chứng cụm |
| 6. đối chứng / lan thấp nhất từ `look` | 0,05 và 0,68 / 0,06 và 0,44 | đạt |

Dự đoán "mọi tiêu chí đạt" sai.

**Chỗ trượt luôn là bài `mix` của `split-same`.** Ở seed 21, phép thay tín hiệu gọi `look`–`mix` là chung (0,88), kiểm tra độc lập cho 0,16. Nhưng khi chỉ giữ nhóm nơ-ron của `mix`, chính `mix` cũng chỉ còn 0,37: bài này trải trên nhiều nhóm, nên kiểm tra độc lập (chỉ giữ một nhóm) không chấm được nó. Đây là cách hiểu sau khi xem kết quả. Phép chỉ sửa đầu ra không phân xử được, vì bài được sửa không học nổi bảng lạ (0,27).

**Dừng ở đây.** Tiêu chí 3 đã sửa một lần. Sửa thêm lần nữa rồi chạy lại sẽ là chỉnh cho tới khi đạt. Muốn kết luận chính thức cần một mẫu đối chứng khác, nơi ranh giới chung/riêng được *cài sẵn* chứ không phải đo ra.

Số mô tả, bốn seed 8, 9, 20, 21:

| | Seed 8 | 9 | 20 | 21 |
|---|---|---|---|---|
| `plain-same`: giống mã thấp nhất / đổi theo thấp nhất | 0,86 / 0,90 | 0,88 / 0,94 | 0,92 / 0,95 | 0,78 / 0,93 |
| `plain-diff`: giống mã cao nhất / đổi theo cao nhất | 0,47 / 0,23 | 0,47 / 0,22 | 0,43 / 0,21 | 0,38 / 0,22 |
| `plain-same`, đổi K: bài mất ít nhất / kiến thức mất | 0,80 / 0,02 | 0,79 / 0,02 | 0,79 / 0,02 | 0,79 / 0,06 |
| `plain-same`, đổi F: kiến thức mất / bài mất nhiều nhất | 0,45 / 0,04 | 0,48 / 0,04 | 0,47 / 0,05 | 0,38 / 0,11 |
| `shared-same`, đổi K: kiến thức mất | 0,54 | 0,46 | 0,45 | 0,43 |
| `split-same`: tương quan hạng giữa giống mã và kiểm tra độc lập | 0,89 | 0,82 | 0,94 | 0,82 |
| `plain-same`: sửa đầu ra của `pick`, lan sang bài khác | 0,36–0,44 | 0,35–0,43 | 0,53–0,58 | 0,11–0,18 |
