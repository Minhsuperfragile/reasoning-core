# Kiểm chứng "lõi suy luận" trên model nhỏ

Báo cáo ngày 2026-12-23. Tweet gốc: bỏ ~97% nơ-ron MoE của một model Qwen 35B, không huấn luyện lại, thì model quên kiến thức vặt nhưng vẫn suy luận và dùng công cụ được.

## Kết luận

> **Cập nhật 2026-12-25 (mục 10):** thử độ đo mới RCI trên Granite dense 2B và OLMoE. Có một nửa nơ-ron dùng chung cho mọi cụm kỹ năng bị giấu, nhưng chưa phải lõi riêng của suy luận: bỏ nó đi thì kiến thức cũng mất. Chọn lại 5 lần trên OLMoE cho cùng kết luận. Phần chỉ có ở tập kỹ năng hóa ra chủ yếu xử lý con số.
>
> **Cập nhật 2026-12-24 (mục 9):** lặp lại mục 8 trên OLMo-2 1B chỉ đúng một nửa. Kỹ năng vẫn được giữ tốt hơn nhiều so với bỏ ngẫu nhiên, nhưng kiến thức **không** bị gọt có chọn lọc như ở Granite. Kết luận "gọt được kiến thức" hiện chỉ đúng cho Granite dense 2B.
>
> **Cập nhật 2026-12-24 (mục 8):** trên Granite dense 2B, gọt kiến thức ra thì được, lấy lõi suy luận ra thì chưa. Bỏ 16% nơ-ron MLP của Granite dense 2B làm mất phần lớn kiến thức được kiểm tra, còn kỹ năng trắc nghiệm gần như giữ nguyên. Quá mức đó thì logic hỏng trước.
>
> **Cập nhật 2026-12-24 (mục 7):** chọn nơ-ron theo tác động nhân quả và giấu từng kỹ năng. Có một phần dùng chung giữa các kỹ năng, nhưng chưa phải lõi suy luận độc lập: nó chọn được đáp án mà không viết được văn bản.
>
> **Cập nhật 2026-12-24:** mục 6 thử thêm 13 checkpoint và sửa lại ý 2 bên dưới. Hiện tượng có ở cả model dense, và phần lớn đã có từ bản base, trước post-training.

1. **Ý chính đúng một phần.** Granite 1B giữ 25% nơ-ron gần như mất hết kiến thức tự nhớ (còn 0,08) nhưng giữ được phần lớn khả năng làm bài có đủ thông tin trong đề (0,73) và vẫn gọi máy tính đúng 100%.
2. **Trên Qwen3.5-0.8B (dense) thì yếu, nhưng không phải trên mọi model dense** (xem mục 6). Qwen mất cả hai gần như cùng lúc. Chênh lệch chỉ rõ ở mức giữ 50% (0,29 so với 0,53).
3. **Chưa có bằng chứng về một "lõi suy luận" chung.** Phần được giữ lại phụ thuộc vào dữ liệu hiệu chỉnh: hiệu chỉnh bằng bài suy luận thì giữ tính toán, bằng câu hỏi kiến thức thì giữ kiến thức. Đây giống cắt tỉa theo tác vụ hơn. Suy diễn logic nhiều bước không sống sót trong thí nghiệm này.
4. **"Nói không biết thay vì bịa" không lặp lại được.** Tỷ lệ từ chối cao nhất là 8,7%. Phần lớn câu trả lời là sai, lặp chữ hoặc vô nghĩa.
5. **Con số 97% không áp dụng cho model nhỏ.** Ở mức giữ 3%, cả hai model đều hỏng.

Điểm trong báo cáo: 0 = đoán mò, 1 = như model gốc.

## 1. Tweet so với log gốc trong repo

Đọc từ [FIELD_LOG.md](../qwen4_35b_lab/decomposition/avengers_results/FIELD_LOG.md), build log và transcript. Không chạy lại model 35B. Tái tạo bảng: `python audit_original.py`.

| Tweet nói | Dữ liệu cho thấy | Đánh giá |
|---|---|---|
| Bỏ ~97% nơ-ron MoE, không huấn luyện lại | Các bản có build log giữ 3,25–4,39%. Trọng số ghi được giải lại bằng công thức đóng, không dùng gradient. | Đúng |
| Dưới 3 tỷ tham số | Không tính bảng PLE. Chú thích trong code ghi bảng này có 20,5 tỷ tham số, và cả 13 lần chạy đều đọc nó. Con số 3 tỷ cũng giả định từ vựng 32K, trong khi mặc định của code không bật giới hạn đó. | Thiếu thông tin quan trọng |
| Chứng minh logic, ghép CSV, dùng máy tính | Có thật, nhưng gom từ nhiều bản. Bản tốt nhất đạt 4/12 bài, trung bình 2,2/12. Bài ghép CSV chỉ một bản đạt. | Đúng nhưng chọn lọc |
| Hỏi thủ đô thì nói "không biết" | Bộ bài chính chỉ có một câu (Eritrea), và hai bản nói Eritrea là nơi "hư cấu". Bộ hiệu chỉnh mặc định có sẵn prompt về thực thể hư cấu. | Bằng chứng yếu |
| Sai số giảm thì năng lực mới xuất hiện | Tương quan hạng giữa sai số và số bài đạt: +0,21 (p = 0,53, 11 bản). Nếu quy luật đúng, số này phải âm rõ. | Dữ liệu của họ không cho thấy |
| Đo trên nửa dữ liệu chưa từng thấy | Điểm chọn nơ-ron tính trên cả hai nửa, và nửa kiểm tra còn dùng để chọn ridge. | Không chính xác |
| Suýt giải được tác vụ web nhiều bước | Khớp bản `av4`: tìm, mở trang, đọc đúng 127 °C, rồi lặp lại `calc("127 Celsius")` đến khi bị dừng. | Đúng |

## 2. Thí nghiệm

| | Qwen3.5-0.8B | Granite-3.1-1B-A400M |
|---|---|---|
| Loại | Dense | MoE, mỗi token dùng 8/32 expert |
| Nơ-ron MLP | 86.016 | 393.216 |
| Vai trò | Model bạn đề xuất, cùng họ với bản gốc | Đối chứng đúng cấu trúc MoE |

**Vì sao cần model MoE.** Trong bản 35B, mỗi token chỉ dùng 8/256 expert, tức 3,1% nơ-ron. Giữ 3–4% nghĩa là vẫn còn khoảng 1 lần lượng nơ-ron mà một token cần. Mức tương đương trên Granite là giữ **25%**. Trên model dense, giữ 3% là cắt nặng hơn khoảng 32 lần.

**Cách làm.** Theo bản gốc: đi từng lớp, chấm điểm nơ-ron theo năng lượng trên dữ liệu hiệu chỉnh, giữ nhóm cao nhất, giải lại trọng số ghi bằng ridge. Tôi thêm một tập kiểm tra không tham gia bước nào.

**Bài kiểm tra.**
- *Kiến thức tự nhớ:* 115 thủ đô, 200 câu khoa học SciQ không kèm đoạn văn.
- *Đủ thông tin trong đề:* cùng 200 câu SciQ có kèm đoạn văn, và 6 dạng tự sinh (thứ tự, quy tắc, tra bảng, cộng trừ, tổng CSV, chép số), mỗi dạng 200 câu.
- *Sinh văn bản:* hỏi thủ đô tự do, gọi máy tính, tin kết quả máy tính.

## 3. Kết quả

![Kết quả](results/figure.png)

### Kiến thức và khả năng làm bài theo đề

Nơ-ron chọn bằng vết suy luận, như bản gốc. Ngoặc vuông là khoảng tin cậy 95% của chênh lệch.

| Giữ lại | Granite: kiến thức | Granite: theo đề | Chênh lệch | Qwen: kiến thức | Qwen: theo đề | Chênh lệch |
|---|---|---|---|---|---|---|
| 50% | 0,06 | 0,78 | +0,73 [0,63; 0,81] | 0,29 | 0,53 | +0,25 [0,16; 0,35] |
| **25%** | **0,08** | **0,73** | +0,65 [0,56; 0,74] | 0,29 | 0,39 | +0,10 [0,00; 0,20] |
| 12,5% | 0,03 | 0,48 | +0,44 [0,35; 0,50] | 0,21 | 0,28 | +0,07 [−0,02; 0,17] |
| 6,25% | 0,05 | 0,23 | +0,18 [0,09; 0,24] | 0,17 | 0,21 | +0,05 [−0,04; 0,14] |
| 3,1% | 0,04 | 0,22 | +0,17 [0,10; 0,23] | 0,14 | 0,16 | +0,02 [−0,06; 0,11] |

Ở mức 3–6%, phần "theo đề" còn lại chủ yếu là chép số.

### Phần giữ lại phụ thuộc dữ liệu hiệu chỉnh

Độ chính xác thô, giữ 50% nơ-ron. Nhánh "kiến thức dạng chat" có cùng định dạng với nhánh suy luận, chỉ khác chủ đề, nên khác biệt không phải do định dạng.

| Hiệu chỉnh bằng | Granite: thủ đô | Granite: cộng trừ | Qwen: thủ đô | Qwen: cộng trừ |
|---|---|---|---|---|
| Model gốc | 0,99 | 0,72 | 1,00 | 0,94 |
| Vết suy luận | 0,26 | **0,73** | 0,50 | **0,81** |
| Kiến thức dạng chat | **0,63** | 0,30 | **0,69** | 0,27 |
| Đoán mò | 0,25 | 0,25 | 0,25 | 0,25 |

### Cách chọn nơ-ron có quan trọng không?

Có. Điểm bài theo đề, giữ 25%:

| Cách chọn | Granite | Qwen |
|---|---|---|
| Năng lượng, vết suy luận | **0,73** | **0,39** |
| Như trên, không giải lại trọng số | 0,53 | 0,30 |
| Ngẫu nhiên (2 lần) | 0,17 và 0,07 | 0,22 và 0,17 |
| Theo độ lớn trọng số | 0,09 | 0,22 |

### "Quy luật mở rộng"

- **Sai số theo số nơ-ron giữ lại** khớp luật lũy thừa: mũ −0,47 (R² = 0,99) trên Granite, −0,42 (R² = 0,91) trên Qwen. Chỉ có 5–6 điểm mỗi model.
- **Sai số có dự đoán được khả năng không?** Khi so các bản giữ cùng số nơ-ron, tương quan hạng là −0,74 trên Granite và −0,20 trên Qwen. Vậy có trên MoE, yếu trên dense.
- **Có ngoại lệ:** Granite giữ 50% mà không giải lại trọng số có sai số cao hơn (0,275 so với 0,157) nhưng làm bài tốt hơn (0,90 so với 0,78).

### Output thật (Granite)

| Giữ | Câu hỏi | Trả lời |
|---|---|---|
| 25% | Dùng máy tính tính 7490 × 563 | `<tool_call>[{"arguments": {"expr": "7490 * 563"}, "name": "calc"}]` |
| 25% | Thủ đô của Ý? | "The capital of Italy is a unique and unique, unique, unique…" |
| 50% | Thủ đô của Lithuania? | "…not explicitly defined in the context provided. Lithuania is a term used in a specific context…" |

Câu cuối giống bản 35B gọi Eritrea là "fictional": model không biết mình không biết, mà không còn nhận ra tên nước.

## 4. Giới hạn

- **Suy luận sâu chưa được kiểm tra tốt.** Granite gốc không làm được hai bài logic (thứ tự, quy tắc) nên chúng bị loại khỏi điểm của Granite. Qwen gốc làm được, nhưng mất cả hai khi giữ 50%. "Theo đề" vì vậy chủ yếu là đọc hiểu, tra cứu, tính và chép.
- **Bài máy tính dễ hơn thực tế.** Khoảng 10% prompt hiệu chỉnh suy luận dùng đúng công cụ `calc` này, và có cả bài cộng trừ. Số liệu khác nhau nhưng dạng bài quen thuộc.
- **Granite chỉ có 32 expert**, bản gốc có 256. Kết quả ủng hộ cơ chế, không chứng minh con số 97%.
- **Một bộ hiệu chỉnh cho mỗi loại**, khoảng 52–55 nghìn token để khớp (bản gốc khoảng 105 nghìn). Khoảng tin cậy chỉ tính nhiễu do chọn câu hỏi.
- **Khác bản gốc:** bỏ PLE, hyper-connection, shared expert và lượng tử hóa 6-bit; chia đều nơ-ron cho các lớp.
- **Chỉnh sau khi thấy số liệu:** điểm dưới mức đoán mò tính là 0, vì bài CSV của Qwen tụt còn 0,07. Việc này có lợi cho giả thuyết của tweet. Nhánh kiến thức dạng chat cũng được thêm sau khi xem kết quả Qwen.

## 5. Bước tiếp theo nên làm

Thử OLMoE-1B-7B (64 expert, 6,9 tỷ tham số): thưa hơn Granite và có thể cắt từng lớp trên GPU 16 GB. Nên thêm bài logic mà model gốc làm tốt, và hiệu chỉnh bằng dữ liệu *không* chứa dạng bài sẽ thi. Đó là phép thử trực tiếp cho giả thuyết "lõi suy luận chung".

## 6. Hiện tượng này đến từ đâu: kiến trúc, pretraining hay post-training?

Ngày 2026-12-24. Cắt 13 checkpoint công khai theo cùng một cách: Granite 3.1 MoE 1B và dense 2B (base, instruct), OLMoE 7B (base, SFT, DPO, RL), OLMo-2 1B dense (base, SFT, DPO, hai bản RL).

**Kết luận**

1. **Không chỉ có ở MoE.** Granite dense 2B có chênh lệch ít nhất bằng Granite MoE.
2. **Phần lớn đã có từ base.** Bản base có 82–96% chênh lệch của bản instruct ở Granite MoE, 88–109% ở OLMoE và 74% ở Granite dense.
3. **Không thấy tác dụng của RL trên OLMoE.** Trên OLMo-2 (dense) có mức tăng nhỏ ở hai mức cắt sâu. Cả hai bước RL này đều rất nhẹ, nên chưa nói được gì về RL mạnh.
4. **Điều MoE thật sự khác:** cắt ngẫu nhiên làm mất gần hết mọi khả năng, còn dense vẫn giữ được một phần.

**So các model trên cùng bộ bài** (đọc hiểu, tra bảng, cộng trừ, chép số), giữ một nửa số nơ-ron mà một token cần:

| Model | Kiến thức | Theo đề | Chênh lệch | Theo đề khi cắt ngẫu nhiên |
|---|---|---|---|---|
| Granite MoE, base | 0,01 | 0,66 | +0,65 | 0,03 |
| Granite MoE, instruct | 0,00 | 0,62 | +0,62 | 0,06 |
| OLMoE, base | 0,11 | 0,56 | +0,45 | 0,07 |
| OLMoE, sau RL | 0,14 | 0,57 | +0,44 | 0,08 |
| Granite dense, base | 0,20 | 0,97 | +0,77 | 0,34 |
| Granite dense, instruct | 0,20 | 0,99 | +0,80 | 0,62 |
| OLMo-2 dense, SFT | 0,42 | 0,91 | +0,49 | 0,46 |
| OLMo-2 dense, sau RL | 0,45 | 0,95 | +0,50 | 0,45 |

**Tác dụng của riêng từng bước** lên chênh lệch, trên bộ bài đầy đủ của từng model:

| Bước | Trọng số đổi | Giữ 1 lần | Giữ 1/2 | Giữ 1/4 |
|---|---|---|---|---|
| Granite MoE: base → instruct | 5–6%, router 11% | +0,13 [0,06; 0,19] | +0,02 [−0,02; 0,07] | +0,04 [−0,01; 0,08] |
| Granite dense: base → instruct | 5% | – | +0,14 [0,06; 0,21] | +0,07 [0,01; 0,12] |
| OLMoE: base → SFT | 8% | +0,08 [0,01; 0,14] | −0,04 [−0,11; 0,03] | +0,01 [−0,06; 0,07] |
| OLMoE: DPO → RL | 0,15% | +0,02 [−0,03; 0,06] | +0,01 [−0,04; 0,06] | −0,01 [−0,07; 0,06] |
| OLMo-2: DPO → RL (RLVR1) | 0,2% | – | +0,04 [−0,03; 0,11] | +0,09 [0,02; 0,15] |

**Hai giả thuyết về RL trên MoE đều không được ủng hộ.**
- *Router dịch chuyển:* token vẫn dùng 88–94% số expert như ở base.
- *Gradient thưa:* ở Granite, expert được gọi nhiều thì đổi nhiều hơn (tương quan hạng +0,6), nhưng ở OLMoE thì ngược lại (−0,4).

**Văn bản hiệu chỉnh quyết định nhiều hơn post-training.** Khi chọn nơ-ron bằng văn bản kiến thức, chênh lệch gần như biến mất ở OLMoE (+0,00 đến +0,02) và đảo dấu ở Granite dense (−0,12). Đây tiếp tục là bằng chứng chống lại một "lõi suy luận" cố định.

**Giới hạn**
- Bản OLMo-2 1B base công khai không phải bản gốc của SFT (cosine trọng số 0,00), nên chuỗi này bắt đầu từ SFT.
- Granite dense lớn gần gấp đôi Granite MoE. Pretraining của OLMoE và OLMo-2 cũng khác nhau.
- Khoảng tin cậy chỉ tính nhiễu do chọn câu hỏi; mỗi loại chỉ có một bộ văn bản hiệu chỉnh. Nhiều phép so được làm cùng lúc, nên mức tăng nhỏ của OLMo-2 cần lặp lại.
- Suy luận nhiều bước vẫn chưa được kiểm tra tốt. Bài tra cứu hai bước chỉ sống sót ở Granite dense instruct giữ 50% (0,92; chưa cắt 0,98).
- Định dạng là "Question / Answer" cho mọi checkpoint, nên điểm không so trực tiếp được với mục 3.

**Chạy lại:** `make_common.py` → `run_stages.py granite_moe granite_dense olmo2 olmoe` → `weight_change.py <nhóm>` → `analyze_stages.py`. Bảng đầy đủ: `results/stages/tables.txt`. Mỗi lúc chỉ nạp một lớp lên GPU (`rcore/stream.py`), cần khoảng 9 GB VRAM. `tests/check_stream.py <repo>` so điểm với HuggingFace nguyên bản.

## 7. Thử tách lõi bằng điểm nhân quả

Ngày 2026-12-24. Model: Granite 3.1 dense 2B instruct. Không giải lại trọng số, không huấn luyện.

**Kết luận**

1. **Có phần dùng chung giữa nhiều kỹ năng.** Giữ 50%, bộ nơ-ron chọn khi giấu một kỹ năng vẫn làm kỹ năng đó tốt hơn đối chứng: +0,23 [0,19; 0,26]. Lợi thế này không đều và còn +0,10 khi giữ 25%.
2. **Phần đó không phải một lõi suy luận tách rời được.** Bỏ nó khỏi model gốc không hại kỹ năng bị giấu nhiều hơn bỏ ngẫu nhiên: −0,02 [−0,06; 0,02].
3. **Nó chưa dùng được như một model.** Model giữ 50% chọn đúng đáp án trắc nghiệm nhưng viết thì lặp chữ và sai.
4. **Chiều ngược lại tách sạch hơn.** Bỏ 12% nơ-ron riêng của kiến thức: điểm kiến thức còn 0,69, các kỹ năng giữ nguyên (1,01), và các câu viết thử vẫn mạch lạc.

**Cách làm**
- Điểm nơ-ron = ước lượng biên đáp án đúng giảm bao nhiêu nếu nơ-ron bị giữ cố định ở giá trị trung bình. So với cắt thật trên 24 nhóm nơ-ron, tương quan hạng là +1,00.
- Mỗi vòng cắt 12% rồi chấm lại trên model đã cắt. Mỗi kỹ năng có trọng số bằng nhau.
- Kỹ năng: logic (thứ tự, quy tắc), tra cứu (một và hai bước), tính toán (cộng trừ, CSV, bài có lời), trạng thái, đếm. Câu thi không trùng câu dùng để chọn. Thủ đô không bao giờ dùng để chọn.
- Đối chứng "+ ngẫu nhiên": giữ phần chung với bộ kiến thức, thay phần còn lại bằng nơ-ron ngẫu nhiên, cùng số lượng ở từng lớp.

**Điểm trên kỹ năng bị giấu** (0 = đoán mò, 1 = chưa cắt)

| Kỹ năng bị giấu | Giữ 50%: lõi | + ngẫu nhiên | Bộ kiến thức | Giữ 25%: lõi | + ngẫu nhiên |
|---|---|---|---|---|---|
| Logic | 0,39 | 0,34 | 0,60 | 0,17 | 0,08 |
| Tra cứu | 0,98 | 0,97 | 0,94 | 0,88 | 0,46 |
| Tính toán | **0,53** | 0,02 | 0,00 | 0,00 | 0,00 |
| Trạng thái | 1,00 | 0,88 | 0,55 | 0,49 | 0,68 |
| Đếm | **0,83** | 0,40 | 0,21 | 0,31 | 0,14 |

Logic không chuyển giao: bộ chọn bằng kiến thức còn làm tốt hơn (0,60 so với 0,39).

**Bỏ khoảng 12% nơ-ron khỏi model gốc**

| Bỏ | Kiến thức | Trung bình 9 dạng bài |
|---|---|---|
| Riêng của suy luận | 0,99 | 0,48 |
| Riêng của kiến thức | 0,69 | 1,01 |
| Ngẫu nhiên, cùng số lượng từng lớp với "riêng suy luận" (2 lần) | 0,95 | 0,58 |

**Có ra cùng nơ-ron không?** Hai bộ chọn từ các kỹ năng không trùng nhau (logic và tra cứu; tính toán, trạng thái và đếm) trùng 85%, nhưng ngẫu nhiên theo phân bố lớp đã là 77%. Nếu chỉ tính nơ-ron ngoài bộ kiến thức: 68%, ngẫu nhiên 54%, và 86% khi chọn lại bằng câu hỏi mới cùng kỹ năng. Vậy một phần là chung, một phần gắn với kỹ năng.

**So với cách cũ.** Trên 9 dạng bài đã dùng để chọn, cắt dần đạt 0,86 so với 0,70 của cách năng lượng ở mức giữ 50%, và 0,47 so với 0,12 ở mức 25%. Khi cắt một lần thay vì cắt dần, cách mới không hơn rõ.

**Văn bản do bản giữ 50% viết ra**

| Câu hỏi | Trả lời |
|---|---|
| Thủ đô của Ý? | "The capital of Italy is the city city city city…" |
| 14 táo, mua 9, cho 5, còn mấy? | "14 + 9 = 23 / 23 + 5 = 28 …" |

Lý do có khả năng nhất: điểm nơ-ron chỉ đo việc chọn đúng đáp án, nên 87% nơ-ron được giữ nằm ở nửa đầu model, còn các lớp cuối gần như bị bỏ hết. Chưa kiểm tra riêng nguyên nhân này.

**Giới hạn**
- Một model, một bộ câu hỏi để chọn. Khoảng tin cậy chỉ tính nhiễu do chọn câu thi; hai lần cắt ngẫu nhiên cho kết quả lệch nhau khá nhiều (đếm: 0,80 và 0,34).
- Cách gộp điểm (trung bình) và cách cắt dần được chọn trên câu kiểm định của cả năm kỹ năng, kể cả kỹ năng sau đó bị giấu.
- "Trạng thái" và "đếm" chỉ có một dạng bài mỗi loại. Hai dạng khác bị loại vì model gốc làm dưới 0,8.
- Chỉ cắt MLP. Attention giữ nguyên.
- Phần viết văn bản chỉ thử 4 câu, chưa chấm điểm.

**Chạy lại:** `run_core_scores.py` → `run_core.py build` → `run_core.py test` → `analyze_core.py`, `check_core.py`. Bảng đầy đủ: `results/core/tables.txt`, `results/core/checks.txt`.

## 8. Gọt dần kiến thức

Ngày 2026-12-24. Cùng model và cách chấm điểm nơ-ron như mục 7. Mỗi vòng bỏ 4% nơ-ron có hạng cao về kiến thức nhưng hạng thấp về cả kỹ năng lẫn văn bản suy luận, rồi chấm lại. Không huấn luyện.

**Kết luận**

1. **Điểm dừng hợp lý là khoảng 16%.** Kiến thức còn 0,26, kỹ năng còn 0,96, đọc hiểu còn 0,97. Bỏ ngẫu nhiên cùng số lượng ở từng lớp thì ngược lại: kiến thức còn 0,77, kỹ năng 0,76.
2. **Kỹ năng không được bảo vệ cũng sống sót** ở mức 16%: 0,93, so với 0,76 khi bỏ ngẫu nhiên.
3. **Việc quên lan sang kiến thức không dùng để chọn.** Thủ đô không nằm trong câu hỏi dùng để chọn, nhưng trắc nghiệm còn 0,34 và tự viết từ 97% còn 0%.
4. **Từ 24% trở đi, logic hỏng trước.** Tra cứu bền nhất: vẫn 0,92 khi bỏ 40%.

**Điểm trắc nghiệm** (0 = đoán mò, 1 = chưa cắt; ngẫu nhiên là trung bình 2 lần)

| Bỏ | Thủ đô | SciQ không đoạn văn | Đọc hiểu | Kỹ năng | Kỹ năng khi không được bảo vệ | Ngẫu nhiên: thủ đô / SciQ | Ngẫu nhiên: kỹ năng |
|---|---|---|---|---|---|---|---|
| 8% | 0,86 | 0,44 | 0,99 | 0,96 | 0,94 | 0,99 / 0,90 | 0,80 |
| **16%** | **0,34** | **0,18** | **0,97** | **0,96** | **0,93** | 0,80 / 0,73 | 0,76 |
| 24% | 0,14 | 0,06 | 0,96 | 0,82 | 0,70 | 0,20 / 0,18 | 0,30 |
| 32% | 0,10 | 0,00 | 0,86 | 0,59 | 0,59 | 0,07 / 0,00 | 0,03 |
| 40% | 0,05 | 0,00 | 0,68 | 0,56 | 0,49 | 0,05 / 0,00 | 0,02 |

Ở mức 16%, so với ngẫu nhiên: kỹ năng +0,20 [0,16; 0,23], kiến thức −0,51 [−0,59; −0,42]. Đọc hiểu dùng đúng các câu SciQ đó kèm đoạn văn, nên model vẫn hiểu câu hỏi và chọn được đáp án khoa học, chỉ không còn tự nhớ.

**Tự viết câu trả lời** (tỷ lệ có từ đúng trong 12 token, 32 câu mỗi dạng)

| Bỏ | Thủ đô | Thứ tự | Tra cứu hai bước | Cộng trừ | Bài có lời | Đếm |
|---|---|---|---|---|---|---|
| Chưa cắt | 0,97 | 0,94 | 0,91 | 1,00 | 0,72 | 0,66 |
| 8% | 0,16 | 0,84 | 0,91 | 1,00 | 0,47 | 0,72 |
| 16% | 0,00 | 0,69 | 0,97 | 1,00 | 0,44 | 0,59 |
| 24% | 0,00 | 0,22 | 0,97 | 0,97 | 0,25 | 0,38 |

Tự viết giảm sớm hơn trắc nghiệm ở bài thứ tự và bài có lời. Loss trên văn bản suy luận mới tăng từ 2,44 lên 2,62 ở mức 16% (bỏ ngẫu nhiên: 3,08 và 3,37), còn trên văn bản kiến thức tăng từ 1,95 lên 3,31.

**Model không biết là mình đã quên.** Ở mức 16%, hỏi thủ đô Tây Ban Nha thì nó viết "The capital of Spain is: Bar…"; ở mức 40% là "The capital of "Spain" is "Sp"". Các câu mẫu không có câu nào nói "không biết".

**Giới hạn**
- Một model, một bộ câu hỏi để chọn. Mức 16% được chọn sau khi xem điểm thi ở năm mức.
- Kiến thức chỉ đo bằng thủ đô và SciQ. Chưa kiểm tra xem huấn luyện nhẹ có làm nó nhớ lại không, nên chưa thể nói kiến thức đã bị xóa hẳn.
- Code và gọi công cụ chưa được kiểm tra. Phần tự viết ở mục này chỉ có 12 token; bài suy luận dài nằm ở mục 9.
- Kỹ năng "không được bảo vệ" lấy từ hai bản, mỗi bản bảo vệ một nửa. Văn bản suy luận dùng để bảo vệ câu chữ có sẵn vài bài logic và cộng trừ đơn giản, nên chúng không hoàn toàn bị giấu.
- Các kỹ năng dùng 100 câu mỗi dạng, khác mục 7 (200 câu).

**Chạy lại:** `run_forget.py build` → `run_forget.py test` → `analyze_forget.py`. Bảng đầy đủ: `results/core/forget_tables.txt`. Cần khoảng 7 GB VRAM.

## 9. Lặp lại trên OLMo-2 1B và thử suy luận dài

Ngày 2026-12-24. Model: OLMo-2-0425-1B-Instruct, cùng quy trình như mục 8. Mức 16% được chốt trước khi chạy. Bản chính chỉ bảo vệ tra bảng, cộng trừ và CSV, là những dạng model gốc làm được từ 0,8 trên câu kiểm định.

**Kết luận**

1. **Phần giữ kỹ năng lặp lại được.** Ở mức 16%, kỹ năng được bảo vệ còn 0,91 (ngẫu nhiên 0,50), kỹ năng không được bảo vệ còn 0,88 (ngẫu nhiên 0,56).
2. **Phần gọt kiến thức không lặp lại được.** Kiến thức còn 0,62, chỉ thấp hơn ngẫu nhiên (0,73) một chút. Riêng thủ đô bằng đúng ngẫu nhiên (0,71). Ở Granite, hai số này là 0,26 và 0,77.
3. **Suy luận dài sống sót tùy bài.** GSM8K trên Granite gần như giữ nguyên (0,61 → 0,58). Trên OLMo-2 nó giảm từ 0,71 xuống 0,47, vẫn hơn hẳn ngẫu nhiên (0,04). Xếp thứ tự 5 người trên Granite giảm từ 0,55 xuống 0,31, không hơn ngẫu nhiên.

**OLMo-2 1B, điểm trắc nghiệm** (0 = đoán mò, 1 = chưa cắt; ngẫu nhiên là trung bình 2 lần)

| Bỏ | Cách bỏ | Thủ đô | SciQ | Đọc hiểu | Kỹ năng được bảo vệ | Kỹ năng không được bảo vệ |
|---|---|---|---|---|---|---|
| 8% | Chọn | 0,94 | 0,71 | 0,98 | 0,96 | 0,84 |
| 8% | Ngẫu nhiên | 0,95 | 0,86 | 0,97 | 0,79 | 0,71 |
| **16%** | **Chọn** | **0,71** | **0,54** | **0,97** | **0,91** | **0,88** |
| 16% | Ngẫu nhiên | 0,71 | 0,75 | 0,97 | 0,50 | 0,56 |
| 24% | Chọn | 0,49 | 0,50 | 0,93 | 0,79 | 0,57 |
| 24% | Ngẫu nhiên | 0,54 | 0,56 | 0,90 | 0,27 | 0,34 |

Chênh lệch so với ngẫu nhiên ở mức 16%: được bảo vệ +0,40 [0,33; 0,47], không được bảo vệ +0,33 [0,24; 0,42], kiến thức −0,11 [−0,17; −0,05].

**Suy luận dài** (tự viết lời giải tối đa 320 token, tỷ lệ đúng đáp số)

| Bỏ | OLMo-2: GSM8K (200 câu) | Granite: GSM8K (100 câu) | Granite: xếp 5 người (100 câu) |
|---|---|---|---|
| Chưa cắt | 0,71 | 0,61 | 0,55 |
| 8% | 0,62 | 0,62 | 0,54 |
| **16%** | **0,47** | **0,58** | **0,31** |
| 24% | 0,32 | 0,42 | 0,02 |
| 16%, ngẫu nhiên | 0,03 và 0,06 | 0,26 và 0,31 | 0,29 và 0,23 |

Ở mức 16% so với chưa cắt: GSM8K của Granite −0,03 [−0,14; 0,08], của OLMo-2 −0,23 [−0,30; −0,16]; xếp 5 người −0,24 [−0,36; −0,12].

**Vì sao hai model khác nhau?** Chưa biết. Chúng khác cả cỡ, kiến trúc, dữ liệu huấn luyện và số kỹ năng được bảo vệ, nên không thể quy cho riêng cỡ model. Muốn tách riêng yếu tố cỡ thì phải so nhiều cỡ trong cùng một họ.

**Giới hạn**
- OLMo-2 1B gần như không làm được logic trắc nghiệm, nên kết luận "logic hỏng trước" chưa được kiểm tra lại.
- Kỹ năng không được bảo vệ (tra cứu hai bước, theo dõi trạng thái, đếm) có điểm gốc chỉ 0,53–0,67, nên điểm chuẩn hóa nhiễu hơn.
- GSM8K có thể đã xuất hiện trong dữ liệu huấn luyện của cả hai model.
- Code chưa được kiểm tra.

**Chạy lại:** `run_repeat.py olmo2` → `run_repeat.py granite` → `analyze_repeat.py`. Bảng đầy đủ: `results/core/repeat_tables.txt`. `data/gsm8k_test.json` là tập test GSM8K công khai (openai/gsm8k).

## 10. Độ đo mới: Reasoning Core Index (RCI)

Ngày 2026-12-25. Model: Granite 3.1 2B instruct (dense) và OLMoE-1B-7B-0125-Instruct (MoE). Tiêu chí và mọi lần sửa: [PREREG_RCI.md](PREREG_RCI.md). Chứng minh: [THEORY.md](THEORY.md).

**RCI đo gì.** Giấu một cụm kỹ năng, chọn tập nơ-ron K bằng các kỹ năng còn lại, rồi hỏi hai câu trên cụm bị giấu:
- *Đủ:* chỉ còn K hoạt động thì model còn trả lời đúng không?
- *Cần:* bỏ K khỏi model gốc thì model có trả lời sai không?

Hai câu được tính trên từng câu hỏi, đã trừ phần đoán mò, rồi trừ điểm của tập ngẫu nhiên có cùng số nơ-ron ở mỗi lớp. RCI là điểm của kỹ năng **kém nhất**: chỉ cần một kỹ năng không dùng K thì RCI không dương.

Tuyên bố "có lõi suy luận" cần cả ba điều kiện:
1. *Dùng chung:* mọi kỹ năng bị giấu đều hơn ngẫu nhiên.
2. *Chọn lọc:* K giữ mỗi kỹ năng tốt hơn giữ kiến thức.
3. *Không hại kiến thức:* bỏ K không làm mất kiến thức nhiều hơn bỏ ngẫu nhiên.

**κ** là điểm mới để chọn K: ước lượng KL tăng thêm khi bỏ một nơ-ron, tính lại sau mỗi vòng cắt 12%.

**Kết luận**

1. **Có một tập nơ-ron dùng chung, nhưng chưa chứng minh được nó là lõi suy luận.** Khi giữ một nửa nơ-ron, tập κ chọn giúp mọi cụm kỹ năng bị giấu hơn ngẫu nhiên trên cả hai model: RCI +0,27 [0,20; 0,32] và +0,48 [0,27; 0,57]. Nhưng κ không đạt điều kiện 3 ở model nào.
2. **OLMoE cho thấy rõ vì sao chưa phải lõi suy luận.** Bỏ 25% nơ-ron quan trọng nhất làm mất gần hết cả kỹ năng lẫn kiến thức (còn 0,05). Bỏ 25% ngẫu nhiên thì kiến thức còn 0,91. Vậy tập này là phần mà mọi việc đều cần.
3. **Có tách biệt một chiều.** Trên OLMoE, chỉ giữ tập của κ (50%) thì kỹ năng bị giấu còn 0,69–0,96, trong khi kiến thức còn 0,37, không hơn tập ngẫu nhiên (0,42). Tập này đủ cho phần lớn kỹ năng, không đủ cho kiến thức.
4. **RCI hoạt động đúng trên mạng nhỏ biết trước đáp án**, nhưng phần "riêng cho suy luận" chỉ vừa đạt ngưỡng.
5. **κ dự đoán tác hại rất tốt nhưng tìm lõi kém hơn năng lượng** trên cả hai model. Trên OLMoE, lần chọn đầu cho kết quả ngang nhau; năm lần chọn lại cho thấy κ thua 0,11 [0,01; 0,22].
6. **Các kết luận về OLMoE lặp lại khi chọn tập bằng câu hỏi khác**, 5/5 lần. Hai lần chọn trùng nhau 96% nơ-ron, trong khi trùng ngẫu nhiên là 58%.
7. **Không tìm thấy phần riêng cho suy luận.** Phần chỉ có ở tập kỹ năng chủ yếu xử lý con số: đổi đáp án từ số sang chữ thì phần lớn tác hại biến mất, trừ ở bài cộng trừ. Claim nên dừng ở "có nền dùng chung".

### Bước 1: mạng nhỏ biết trước đáp án

Số lần RCI tuyên bố "có lõi", trên 10 mạng mỗi loại (seed 20–29):

| Mạng | Đáp án đúng | Đưa đúng tập đã cài | Tập do κ tìm |
|---|---|---|---|
| Có lõi dùng chung cho các kỹ năng | có | 10 | 10 |
| Mỗi kỹ năng một phép tính riêng | không | 0 | 0 |
| Cùng phép tính, nhưng mỗi kỹ năng một bản sao | không | 0 | 0 |
| Phần dùng chung phục vụ cả kiến thức | không | 0 | 1 |

Lần chạy trước (seed 10–19) báo nhầm 2/10 ở dòng cuối, nên điều kiện 2 được thêm vào và chấm lại trên seed mới. Riêng điều kiện 2 chỉ loại được 3/10 mạng loại này; phần còn lại do điều kiện 3 chặn.

### Bước 2a: điểm có dự đoán đúng tác hại không? (Granite)

Tương quan hạng giữa điểm dự đoán và KL tăng thêm thật trên câu mới, 160 nhóm 256 nơ-ron:

| Đã bỏ trước | κ (có dấu) | Điểm cũ (mục 7) | Năng lượng | κ tính một lần trên model gốc |
|---|---|---|---|---|
| 0% | **0,93** | 0,79 | 0,78 | 0,93 |
| 30% | **0,86** | 0,19 | 0,13 | 0,28 |
| 50% | **0,90** | −0,02 | 0,05 | 0,12 |

Sau khi đã cắt, điểm tính một lần trên model gốc gần như vô dụng; phải chấm lại. Tuy vậy, cộng các điểm có dấu để bỏ hàng loạt lại phá model (KL từ 0 lên 85 sau một vòng). Bản κ dùng từ bước 2b lấy trị tuyệt đối theo từng câu để tránh việc này (THEORY.md, mệnh đề 7). Bản này được chọn trên các kỹ năng không bị giấu, trước khi thi.

### Bước 2b và 3: RCI trên hai model

"Cả ba" = đạt cả ba điều kiện. `facts` là đối chứng: chọn K chỉ bằng câu hỏi kiến thức.

| Model | Giữ | Cách chọn K | RCI [95%] | 1. Dùng chung | 2. Chọn lọc | 3. Không hại kiến thức | Cả ba |
|---|---|---|---|---|---|---|---|
| Granite | 50% | **κ** | +0,27 [0,20; 0,32] | có | có | không | không |
| | | Điểm cũ | +0,38 [0,15; 0,44] | có | có | có | có |
| | | Năng lượng | +0,40 [0,35; 0,46] | có | có | có | có |
| | | `facts` | +0,13 [0,06; 0,19] | có | không | có | không |
| | 25% | **κ** | −0,15 [−0,27; −0,01] | không | không | không | không |
| | | Điểm cũ | −0,14 [−0,27; −0,01] | không | không | không | không |
| | | Năng lượng | +0,19 [0,09; 0,26] | có | có | không | không |
| | | `facts` | +0,03 [−0,02; 0,08] | không | không | không | không |
| OLMoE | 50% | **κ** | +0,48 [0,27; 0,57] | có | có | không | không |
| | | Điểm cũ | +0,30 [0,10; 0,43] | có | có | không | không |
| | | Năng lượng | +0,48 [0,33; 0,62] | có | không | không | không |
| | | `facts` | +0,19 [0,06; 0,31] | có | không | không | không |
| | 25% | **κ** | +0,16 [0,04; 0,25] | có | có | không | không |
| | | Điểm cũ | +0,01 [−0,10; 0,10] | không | không | không | không |
| | | Năng lượng | +0,29 [0,16; 0,38] | có | không | không | không |
| | | `facts` | −0,08 [−0,18; −0,02] | không | không | không | không |

**Hai chữ "có" ở cột cuối không đáng tin.** Ở Granite, bỏ một nửa nơ-ron ngẫu nhiên cũng xóa sạch kiến thức, nên điều kiện 3 không còn phân biệt được gì; κ trượt chỉ vì chênh khoảng 0,02. Trên OLMoE, nơi bỏ ngẫu nhiên vẫn để lại một phần kiến thức, không cách chọn nào đạt.

Bản phụ `lam25` (κ trừ thêm điểm kiến thức) kém κ rõ ở mức 50% trên cả hai model: −0,29 và +0,09.

**κ so với các cách khác**, chênh lệch RCI trên cùng các câu, lần chọn đầu (OLMoE: xem thêm phần chọn lại 5 lần bên dưới):

| Model, giữ | κ − năng lượng | κ − điểm cũ | κ − `facts` |
|---|---|---|---|
| Granite, 50% | −0,14 [−0,22; −0,06] | −0,11 [−0,17; 0,12] | +0,13 [0,05; 0,23] |
| Granite, 25% | −0,34 [−0,48; −0,16] | 0,00 [−0,14; 0,15] | −0,18 [−0,31; −0,03] |
| OLMoE, 50% | 0,00 [−0,27; 0,15] | +0,18 [−0,02; 0,33] | +0,29 [0,04; 0,43] |
| OLMoE, 25% | −0,13 [−0,28; 0,02] | +0,15 [0,00; 0,29] | +0,24 [0,12; 0,37] |

### Từng dạng bài khi chỉ còn K, giữ 50%

0 = đoán mò, 1 = như model gốc. Mỗi dạng bài đều bị giấu khi chọn K.

| Granite | Thứ tự | Luật | Loại trừ | Tra bảng | Tra hai bước | Cộng trừ | CSV | Bài có lời | Đếm | Nhiều nhất | Hộp | Chuyển đồ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| κ | 0,65 | 0,05 | 0,54 | 0,99 | 1,00 | 0,08 | 0,04 | −0,01 | 0,68 | 0,68 | 1,00 | 0,94 |
| Năng lượng | 0,97 | 0,72 | 0,85 | 1,00 | 1,00 | **0,08** | 0,31 | **0,08** | 0,66 | 0,80 | 1,00 | 0,99 |

| OLMoE | Loại trừ | Tra bảng | Cộng trừ | Hộp |
|---|---|---|---|---|
| κ | 0,72 | 0,96 | 0,69 | 0,83 |
| Năng lượng | 0,93 | 0,97 | 0,93 | 0,51 |

Trên Granite, **cộng trừ và bài có lời không nằm trong tập dùng chung**; RCI của cụm tính toán vẫn dương nhờ bài đếm và so sánh. Trên OLMoE thì cộng trừ sống sót, nên đây không phải quy luật chung.

### Chọn tập lại 5 lần trên OLMoE

Mỗi lần dùng câu hiệu chỉnh khác và 3 tập ngẫu nhiên riêng; câu thi giữ nguyên. Tiêu chí được ghi trước khi chạy. Khoảng tin cậy 95% tính trên 5 lần chọn; lần chọn đầu không tính vào.

| Giữ | Cách chọn K | RCI từng lần | RCI trung bình | 1. Dùng chung | 2. Chọn lọc | 3. Không hại kiến thức |
|---|---|---|---|---|---|---|
| 50% | **κ** | 0,43 / 0,45 / 0,50 / 0,38 / 0,41 | **+0,43 [0,38; 0,49]** | 5/5 | 5/5 | 0/5 |
| | Năng lượng | 0,67 / 0,59 / 0,54 / 0,42 / 0,51 | +0,55 [0,43; 0,66] | 5/5 | 0/5 | 0/5 |
| | `facts` | 0,10 / 0,18 / 0,19 / 0,18 / 0,02 | +0,13 [0,04; 0,22] | 4/5 | 0/5 | 0/5 |
| 25% | **κ** | 0,19 / 0,18 / 0,18 / −0,01 / 0,09 | +0,13 [0,02; 0,23] | 4/5 | 4/5 | 0/5 |
| | Năng lượng | 0,23 / 0,28 / 0,25 / 0,29 / 0,26 | +0,26 [0,24; 0,29] | 5/5 | 0/5 | 0/5 |
| | `facts` | −0,08 / −0,02 / −0,12 / −0,03 / −0,05 | −0,06 [−0,11; −0,01] | 0/5 | 0/5 | 0/5 |

| Tiêu chí ghi trước (κ) | Kết quả |
|---|---|
| Phần dùng chung lặp lại được | **Đạt** |
| Có lõi suy luận theo định nghĩa đầy đủ | **Không đạt**, 0/5 |
| Kiến thức cũng cần tập này | **Đạt**, 5/5 ở cả hai cỡ. Bỏ 25% theo κ: kiến thức còn 0,05; bỏ ngẫu nhiên: 0,92 |
| Tách biệt một chiều ở mức 50% | **Đạt**. Kiến thức với K trừ ngẫu nhiên: −0,06 [−0,07; −0,04] |
| κ so với năng lượng | κ **kém hơn**: −0,11 [−0,22; −0,01] ở 50%, −0,14 [−0,26; −0,01] ở 25% |

**Khi chỉ còn K, giữ 50%** (trung bình 5 lần, trong ngoặc là tập ngẫu nhiên):

| Cách chọn K | Loại trừ | Tra bảng | Cộng trừ | Hộp | Kiến thức |
|---|---|---|---|---|---|
| κ | 0,73 (0,20) | 0,96 (0,42) | 0,68 (0,08) | 0,78 (0,23) | **0,38 (0,44)** |
| Năng lượng | 0,97 (0,02) | 0,97 (0,15) | 0,94 (0,06) | 0,59 (0,07) | 0,62 (0,46) |
| `facts` | 0,50 (−0,02) | 0,61 (0,16) | 0,17 (0,04) | 0,83 (0,07) | 0,66 (0,41) |

Ở mức 25%, sự tách biệt của κ chỉ còn ở loại trừ và tra bảng; cộng trừ (0,16) và hộp (0,26) không còn hơn kiến thức (0,19) một cách rõ ràng.

**Có phải cùng một tập không?** Phần nơ-ron trùng nhau, trong ngoặc là mức trùng ngẫu nhiên khi cùng số lượng ở từng lớp:

| So sánh | Giữ 50% | Giữ 25% |
|---|---|---|
| κ, hai lần chọn khác câu hỏi | 0,96 (0,58) | 0,92 (0,31) |
| κ, giấu hai cụm kỹ năng khác nhau | 0,87 (0,58) | 0,80 (0,31) |
| κ và năng lượng | 0,79 (0,51) | 0,70 (0,26) |
| κ và `facts` | 0,60 (0,50) | 0,43 (0,25) |

Tập kỹ năng và tập kiến thức chỉ trùng nhau hơn ngẫu nhiên một chút, nhưng bỏ tập nào cũng làm hỏng cả kỹ năng lẫn kiến thức. Vậy phép thử "cần" trên cả tập K không phân biệt được hai loại. Muốn phân biệt thì phải bỏ riêng phần chỉ có ở tập này mà không có ở tập kia; xem mục ngay dưới.

### Bỏ riêng phần không trùng nhau (OLMoE)

Gọi K là tập chọn bằng kỹ năng, F là tập chọn bằng câu kiến thức SciQ. Ở đây F được dựng lại bằng κ để hai tập chỉ khác nhau ở câu hỏi; khi đó chúng trùng 69%. Bỏ riêng K\F, F\K, hoặc một phần cùng cỡ của K∩F (mỗi phần là 15,6% số nơ-ron), trung bình 5 lần chọn.

**Mức hại** (0 = không ảnh hưởng, 1 = còn như đoán mò):

| Bỏ | Loại trừ | Tra bảng | Cộng trừ | Hộp | Thủ đô | SciQ |
|---|---|---|---|---|---|---|
| K\F (chỉ có ở tập kỹ năng) | 0,26 | **0,43** | **0,83** | 0,14 | 0,03 | 0,03 |
| Ngẫu nhiên, khớp từng lớp với K\F | 0,21 | 0,12 | 0,12 | 0,31 | 0,05 (cả hai) | |
| F\K (chỉ có ở tập kiến thức) | 0,17 | 0,02 | 0,00 | 0,20 | 0,00 | **0,52** |
| Một phần của K∩F | 0,81 | 0,57 | 0,41 | 0,92 | 0,04 | 0,22 |

**Theo tiêu chí ghi trước: không đạt tách kép.** Tra bảng (+0,41 [0,27; 0,55]) và cộng trừ (+0,83 [0,69; 0,97]) bị K\F hại hơn hẳn F\K, và kiến thức thì ngược lại (+0,23 [0,21; 0,24]). Nhưng loại trừ (+0,09 [−0,01; 0,20]) và hộp (−0,06 [−0,16; 0,04]) không cho thấy khác biệt rõ. Cặp chọn bằng năng lượng cũng không đạt, vì hộp.

**Phần K\F chủ yếu xử lý con số, không phải suy luận.** Tra bảng và cộng trừ là hai dạng duy nhất trả lời bằng số. Vì vậy tôi giữ nguyên câu hỏi và chỉ đổi đáp án giữa số và chữ. Mức hại khi bỏ K\F (trong ngoặc là ngẫu nhiên):

| Dạng bài | Bằng số | Bằng chữ | Số trừ chữ |
|---|---|---|---|
| Tra bảng | 0,43 (0,11) | 0,19 (0,09) | +0,24 [0,11; 0,37] |
| Loại trừ | 0,75 (0,53) | 0,26 (0,39) | +0,49 [0,39; 0,58] |
| Hộp | 0,79 (0,36) | 0,14 (0,25) | +0,65 [0,54; 0,76] |
| Cộng trừ | 0,83 (0,17) | 1,00 (0,55) | −0,17 [−0,29; −0,06] |

Cùng một bước suy luận, đổi tên người thành con số thì bị hại nặng; để nguyên chữ thì không hơn ngẫu nhiên. Riêng cộng trừ viết bằng chữ vẫn hỏng, nên phần này liên quan tới con số nói chung chứ không chỉ ký tự chữ số.

**Phần F\K chỉ là phần nhớ SciQ.** Bỏ nó làm mất một nửa SciQ, nhưng không ảnh hưởng tới thủ đô (0,00). Nó không đại diện cho "kiến thức" nói chung.

**Phần chung K∩F mới là nơi các kỹ năng dựa vào nhiều nhất:** với cùng số nơ-ron, loại trừ và hộp chỉ hỏng nặng khi bỏ phần này.

**Giới hạn**
- Phép đổi số/chữ được nghĩ ra sau khi thấy kết quả bỏ riêng từng phần, nên là khám phá. OLMoE gốc chỉ đúng 0,51 ở bài hộp bằng số (đoán mò: 0,25), nên dòng đó kém chắc chắn. Chưa làm trên Granite.
- Với K∩F mới thử bỏ một phần, chưa bỏ toàn bộ.
- Granite mới có một lần chọn K. OLMoE có sáu, nhưng các bộ câu hỏi đều sinh từ cùng khuôn mẫu, và câu thi cũng vậy. Tập ổn định khi đổi câu, chưa chắc ổn định khi đổi dạng bài.
- OLMoE gốc chỉ làm được 4 trong 12 dạng bài (từ 0,8 trở lên), nên mỗi cụm còn đúng một dạng. Phép thử này yếu hơn Granite.
- Điều kiện "cần" gần như bão hòa ở mức 50% trên cả hai model: bỏ tập nào cũng làm hỏng kỹ năng. Ở đó RCI chủ yếu đo "đủ".
- Điều kiện 3 loại mọi tập mà kiến thức cũng cần. Nếu suy luận và kiến thức dùng chung một nền, RCI sẽ nói "không có lõi riêng", dù nền đó đủ cho suy luận.
- "Kiến thức" ở đây chỉ là thủ đô và SciQ không kèm đoạn văn. "Kỹ năng" là câu trắc nghiệm ngắn, không phải suy luận dài hay code.
- κ đã được sửa một lần và điều kiện 2 được thêm trong quá trình làm, cả hai trước khi có điểm thi. Đối chứng `facts`, bảng từng dạng bài và phép so theo cặp được thêm sau khi thấy kết quả, nên là phân tích khám phá.
- Bước 2a không chạy trên OLMoE. Router được chạy tự do; chưa thử giữ cố định các expert được chọn.

**Chạy lại:** `run_rci_toy.py` → `run_rci.py granite valid|build|facts|test` → `run_rci.py olmoe build|facts|test` → `analyze_rci.py toy|granite|olmoe` và `compare_rci.py granite|olmoe`. Chọn lại nhiều lần: `run_rci_repeat.py olmoe build,test 1901 2901 3901 4901 5901` (khoảng 2 giờ 40 phút) → `analyze_rci_repeat.py olmoe`. Bỏ riêng từng phần: `run_rci_split.py olmoe` (khoảng 1 giờ 15 phút) → `analyze_rci_split.py olmoe`; đổi số/chữ: `run_rci_digits.py olmoe run` rồi `table`. Bảng đầy đủ: `results/rci/*_tables.txt`, `results/rci/*_compare.txt`, `results/rci/repeat/olmoe_tables.txt`, `results/rci/split/olmoe_tables.txt`, `results/rci/split/olmoe_digits.txt`. Cần khoảng 14 GB VRAM.

### Lõi cài bằng gradient (mạng nhỏ)

Mọi mạng nối đầy đủ và học cùng dữ liệu, chỉ khác đường đi của gradient. P là nhóm 64/256 nơ-ron. 10 mạng mỗi loại (seed 30–39), mạng nào cũng trả lời đúng gần 100%. Tiêu chí ghi trước khi chạy.

| Mạng | P học từ | Phần còn lại học từ | "Có lõi" khi đưa đúng P | "Có lõi" với tập κ tự tìm | κ tìm thấy bao nhiêu của P (ngẫu nhiên: 0,25) | Bỏ P: mất kỹ năng / kiến thức |
|---|---|---|---|---|---|---|
| `routed` | chỉ suy luận | chỉ kiến thức | **10/10** | **10/10** | **0,95** | 1,00 / 0,00 |
| `split` | mỗi kỹ năng một nhóm riêng | chỉ kiến thức | 0/10 | 0/10 | – | – |
| `all` | mọi thứ | không học | 0/10 | 0/10 | 0,96 | 1,01 / 0,97 |
| `open` | chỉ suy luận, kiến thức được đọc P | chỉ kiến thức | 10/10 | 10/10 | 0,95 | 1,01 / 0,00 |
| `leaky` | chỉ suy luận | mọi thứ | 0/10 | 10/10 | 0,26 | 0,05 / 0,00 |
| `plain` | mọi thứ | mọi thứ | 0/10 | 10/10 | 0,25 | 0,05 / 0,00 |

1. **Đạt mọi tiêu chí ghi trước.** RCI nhận ra nhóm đã cài, và cả κ lẫn năng lượng tự tìm lại được khoảng 95% nhóm đó.
2. **Chỉ cho P học suy luận là chưa đủ.** Nếu phần còn lại cũng được học suy luận (`leaky`), P không thành lõi: bỏ P gần như không mất gì.
3. **Câu trả lời "có lõi" không cho biết lõi có tách bạch không.** Mạng huấn luyện bình thường cũng được tuyên bố "có lõi" 10/10, ở một tập khác P. Ở đó, chỉ còn K thì kiến thức vẫn còn 0,57 (`routed`: 0,13), và RCI là +0,27 (`routed`: +0,64). Mạng này không có đáp án biết trước, nên chưa biết đó là lõi tự hình thành hay báo nhầm. Vì vậy phải báo kèm kiến thức còn lại khi chỉ còn K.

**Giới hạn:** mạng một lớp ẩn, kiến thức là 60 câu học thuộc, câu suy luận là phép XOR. Chưa thử trên transformer.

**Chạy lại:** `run_rci_route.py LOẠI 30 31 … 39` cho từng loại, rồi `run_rci_route.py show`. Bảng: `results/rci/route_tables.txt`.

## 11. Transformer nhỏ: có lõi cài sẵn, không có lõi, và huấn luyện thường (chưa chạy)

Ngày 2026-12-25. Code đã viết và đã qua test trên CPU với model tí hon; **chưa huấn luyện model thật nào**. Tiêu chí ghi trước: [PREREG_TCORE.md](PREREG_TCORE.md).

**Câu hỏi.** RCI nhận ra lõi cài bằng gradient trên mạng một lớp ẩn. Ở transformer, nơi attention cũng học, điều đó còn đúng không? Nếu đúng, transformer huấn luyện thường giống loại nào?

Mọi loại có cùng kiến trúc (4 lớp, 4096 nơ-ron MLP) và cùng dữ liệu (5 kỹ năng, 400 câu kiến thức học thuộc), chỉ khác đường đi của gradient vào nơ-ron MLP:

| Loại | Nhóm P (25% mỗi lớp) học từ | Phần còn lại học từ |
|---|---|---|
| `routed` | chỉ kỹ năng | chỉ kiến thức |
| `shared` | mọi thứ | không học |
| `split` | mỗi kỹ năng một nhóm riêng | chỉ kiến thức |
| `plain` | mọi thứ | mọi thứ |

**Chạy** (GPU, lần lượt từng model):

```bash
.venv/Scripts/python.exe -m pytest -q tests/test_tcore.py                                 # kiểm tra trên CPU, model tí hon, khoảng 30 giây
.venv/Scripts/python.exe run_tcore.py all routed,shared,split,plain 0 1                   # chạy thử, không dùng để kết luận
.venv/Scripts/python.exe run_tcore.py show --first 0
.venv/Scripts/python.exe run_tcore.py all routed,shared,split,plain 10 11 12 13 14 15 16 17 18 19
.venv/Scripts/python.exe run_tcore.py show                                                # bảng: results/tcore/tables.txt
```

Model lưu ở `models/tcore/`, kết quả ở `results/tcore/`. Model hoặc kết quả đã có thì không chạy lại, nên dừng giữa chừng rồi chạy tiếp được. Thời gian chưa đo; lần chạy thử sẽ cho biết.

## Code

| File | Việc | Nguồn trong repo Cale_Experimentation, `research/qwen4_35b_lab/decomposition/` |
|---|---|---|
| `rcore/select.py` | Chấm điểm và chọn nơ-ron | `nt_heart_lab.py`, `nt_clean_sub3b.py`, `nt_avengers_build.py` |
| `rcore/solve.py` | Giải lại trọng số | `nt_avengers_build.py` |
| `rcore/blocks.py` | MLP đã cắt, routing `sink_topk` | `nt_routing_ops.py` |
| `rcore/build.py` | Dựng từng lớp | `nt_avengers_build.py` |
| `rcore/evals.py` | Bài kiểm tra | Viết mới |
| `make_corpus.py`, `make_facts.py` | Dữ liệu hiệu chỉnh | Viết mới |
| `rcore/rci.py`, `rcore/flow.py`, `rcore/skills.py` | RCI; bộ máy chấm κ và chạy model đã cắt; các dạng bài (mục 10) | Viết mới |
| `run_rci*.py`, `analyze_rci*.py`, `compare_rci.py` | Chạy và lập bảng mục 10 | Viết mới |
| `analyze.py`, `audit_original.py` | Bảng, biểu đồ, kiểm tra log gốc | Viết mới |
| `run_rci_toy.py`, `run_rci_route.py` | Mạng nhỏ biết trước đáp án (mục 10) | Viết mới |
| `tcore/`, `run_tcore.py` | Transformer nhỏ có lõi cài sẵn (mục 11) | Viết mới |

Test so phần chọn nơ-ron và phần giải với hàm gốc. Code gốc không bị sửa. Repo này được tách khỏi Cale_Experimentation ngày 2026-12-25; test và `audit_original.py` tìm code gốc trong thư mục `Cale_Experimentation` cạnh repo này, hoặc ở đường dẫn trong biến `CALE_REPO`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe "transformers>=5.2" accelerate datasets scipy matplotlib pytest
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe make_corpus.py --model qwen      # rồi --model granite
bash sweep.sh qwen; bash sweep.sh granite; bash facts.sh  # chạy lần lượt, bỏ qua cấu hình đã xong
.venv/Scripts/python.exe analyze.py                       # bảng đầy đủ: results/tables.txt
```

`sweep.sh` chạy offline, nên lần đầu cần tải hai model về cache trước (`make_corpus.py` làm việc này). `data/sciq_test.json` là tập test SciQ, giấy phép CC BY-NC 3.0 (phi thương mại).
